"""Abstract hardware inference backend for Edge Face & DMS runtime."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np


class FaceBackendError(RuntimeError):
    """Raised on unrecoverable accelerator backend failure."""


class FaceBackend(ABC):
    """Hardware-abstract face inference backend (RKNN / TensorRT / ONNX)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier: 'rknn' | 'tensorrt' | 'onnx'."""

    @abstractmethod
    def load(self, mode: str, model_paths: Dict[str, str]) -> None:
        """Load compiled models required for `mode` ('attributes' or 'drowsiness')."""

    @abstractmethod
    def infer_yunet(self, rgb_640: np.ndarray) -> List[np.ndarray]:
        """Run YuNet-640 on a uint8 RGB (640, 640, 3) image; return 12 raw tensors."""

    @abstractmethod
    def infer_fairface(self, rgb_224: np.ndarray) -> np.ndarray:
        """Run FairFace-R34 on a uint8 RGB (224, 224, 3) crop; return (18,) float32 logits."""

    @abstractmethod
    def infer_facemesh(self, rgb_192: np.ndarray) -> List[np.ndarray]:
        """Run MediaPipe FaceMesh-468 on a uint8 RGB (192, 192, 3) crop; return [lm(1404), pres(1)]."""

    @abstractmethod
    def infer_headpose(self, rgb_224: np.ndarray) -> np.ndarray:
        """Run 6DRepNet on a uint8 RGB (224, 224, 3) crop; return (6,) float32 ortho6d vector."""

    def has_headpose(self) -> bool:
        return False

    def close(self) -> None:
        """Release accelerator resources. Idempotent."""
        return None
