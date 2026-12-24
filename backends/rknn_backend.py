"""Rockchip RKNNLite backend for Edge Face & DMS (RK3576 / RK3588 / RV1126B).

Host supplies `librknnrt.so` at runtime via bind-mount (never baked into image).
All RKNN models have preprocessing (mean/std) baked into the compiled graph,
so every `infer_*` method accepts raw uint8 RGB NHWC tensors directly.
"""
from __future__ import annotations

import atexit
import os
import threading
from typing import Dict, List, Optional

import numpy as np

from backends.base import FaceBackend, FaceBackendError

# The compose files mount the SoC name here. rknnlite looks for it below
# /proc/device-tree, which Docker's AppArmor profile blocks.
SOC_FILE = "/run/soc-compatible"


class RknnFaceBackend(FaceBackend):
    def __init__(self) -> None:
        self._runners: Dict[str, object] = {}
        self._lock = threading.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return "rknn"

    def _load_one(self, path: str, core_mask: int):
        from rknnlite.api import RKNNLite  # deferred vendor import

        if not os.path.isfile(path):
            raise FileNotFoundError(f"RKNN model not found: {path}")
        runner = RKNNLite(verbose=False)
        ret = runner.load_rknn(path)
        if ret != 0:
            raise FaceBackendError(f"load_rknn failed (ret={ret}): {path}")
        ret = runner.init_runtime(core_mask=core_mask)
        if ret != 0:
            runner.release()
            raise FaceBackendError(f"init_runtime failed (ret={ret}): {path}")
        return runner

    def load(self, mode: str, model_paths: Dict[str, str]) -> None:
        from rknnlite.api import RKNNLite, rknn_runtime

        if os.path.isfile(SOC_FILE):
            rknn_runtime.DEVICE_COMPATIBLE_NODE = SOC_FILE
        core_mask = RKNNLite.NPU_CORE_AUTO
        required = ["yunet", "fairface"] if mode == "attributes" else ["yunet", "facemesh"]
        optional = [] if mode == "attributes" else ["headpose"]
        try:
            for key in required:
                if key not in model_paths or not model_paths[key]:
                    raise ValueError(f"Missing required model path '{key}' for mode='{mode}'")
                self._runners[key] = self._load_one(model_paths[key], core_mask)
            for key in optional:
                if model_paths.get(key):
                    self._runners[key] = self._load_one(model_paths[key], core_mask)
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _run(self, key: str, rgb_hwc: np.ndarray) -> List[np.ndarray]:
        runner = self._runners.get(key)
        if runner is None:
            raise FaceBackendError(f"RKNN runner '{key}' is not loaded")
        inp = np.ascontiguousarray(np.expand_dims(rgb_hwc, 0))
        with self._lock:
            outs = runner.inference(inputs=[inp], data_format="nhwc")
        if not outs:
            raise FaceBackendError(f"RKNN '{key}' inference returned None")
        return [np.asarray(o, dtype=np.float32) for o in outs]

    def infer_yunet(self, rgb_640: np.ndarray) -> List[np.ndarray]:
        return self._run("yunet", rgb_640)

    def infer_fairface(self, rgb_224: np.ndarray) -> np.ndarray:
        return self._run("fairface", rgb_224)[0].reshape(-1)

    def infer_facemesh(self, rgb_192: np.ndarray) -> List[np.ndarray]:
        return self._run("facemesh", rgb_192)

    def infer_headpose(self, rgb_224: np.ndarray) -> np.ndarray:
        return self._run("headpose", rgb_224)[0].reshape(-1)

    def has_headpose(self) -> bool:
        return "headpose" in self._runners

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for key, runner in list(self._runners.items()):
            try:
                runner.release()
            except Exception:
                pass
            self._runners.pop(key, None)
