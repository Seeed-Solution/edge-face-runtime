"""Backend registry for Edge Face & DMS runtime."""
from __future__ import annotations

from backends.base import FaceBackend


def create_backend(accelerator: str) -> FaceBackend:
    acc = (accelerator or "").strip().lower()
    if acc == "rknn":
        from backends.rknn_backend import RknnFaceBackend
        return RknnFaceBackend()
    if acc in ("tensorrt", "trt"):
        from backends.trt_backend import TensorRtFaceBackend
        return TensorRtFaceBackend()
    if acc in ("onnx", "cpu"):
        from backends.onnx_backend import OnnxFaceBackend
        return OnnxFaceBackend()
    raise ValueError(f"Unsupported accelerator: {accelerator!r} (expected rknn|tensorrt|onnx)")
