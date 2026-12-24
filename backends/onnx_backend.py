"""CPU ONNX Runtime backend for local smoke testing and reference verification."""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np

from backends.base import FaceBackend, FaceBackendError

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(3, 1, 1)


class OnnxFaceBackend(FaceBackend):
    def __init__(self) -> None:
        self._sessions: Dict[str, object] = {}

    @property
    def name(self) -> str:
        return "onnx"

    def load(self, mode: str, model_paths: Dict[str, str]) -> None:
        import onnxruntime as ort

        required = ["yunet", "fairface"] if mode == "attributes" else ["yunet", "facemesh"]
        optional = [] if mode == "attributes" else ["headpose"]
        for key in required + optional:
            path = model_paths.get(key)
            if not path:
                if key in required:
                    raise ValueError(f"Missing required model path '{key}' for mode='{mode}'")
                continue
            if not os.path.isfile(path):
                raise FileNotFoundError(f"ONNX model not found: {path}")
            self._sessions[key] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def _run(self, key: str, nchw: np.ndarray) -> List[np.ndarray]:
        sess = self._sessions.get(key)
        if sess is None:
            raise FaceBackendError(f"ONNX session '{key}' is not loaded")
        inp_name = sess.get_inputs()[0].name
        outs = sess.run(None, {inp_name: np.ascontiguousarray(nchw, dtype=np.float32)})
        return [np.asarray(o, dtype=np.float32) for o in outs]

    def infer_yunet(self, rgb_640: np.ndarray) -> List[np.ndarray]:
        chw = rgb_640.transpose(2, 0, 1).astype(np.float32)
        return self._run("yunet", np.expand_dims(chw, 0))

    def infer_fairface(self, rgb_224: np.ndarray) -> np.ndarray:
        chw = (rgb_224.transpose(2, 0, 1).astype(np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD
        return self._run("fairface", np.expand_dims(chw, 0))[0].reshape(-1)

    def infer_facemesh(self, rgb_192: np.ndarray) -> List[np.ndarray]:
        chw = rgb_192.transpose(2, 0, 1).astype(np.float32) / 255.0
        return self._run("facemesh", np.expand_dims(chw, 0))

    def infer_headpose(self, rgb_224: np.ndarray) -> np.ndarray:
        chw = (rgb_224.transpose(2, 0, 1).astype(np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD
        return self._run("headpose", np.expand_dims(chw, 0))[0].reshape(-1)

    def has_headpose(self) -> bool:
        return "headpose" in self._sessions

    def close(self) -> None:
        self._sessions.clear()
