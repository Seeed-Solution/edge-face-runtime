"""6DRepNet (MIT) 6D ortho -> rotation matrix -> Euler (yaw, pitch, roll) decoder."""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

HEADPOSE_INPUT_SIZE = 224


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def ortho6d_to_rotation_matrix(ortho6d: Sequence[float]) -> np.ndarray:
    """Convert 6D representation [x0,x1,x2,y0,y1,y2] to 3x3 SO(3) matrix (Zhou et al. / 6DRepNet)."""
    v = np.asarray(ortho6d, dtype=np.float64).reshape(-1)
    if v.size == 9:
        return v.reshape(3, 3)
    if v.size != 6:
        raise ValueError(f"6DRepNet expects 6 (ortho6d) or 9 (rotmat) floats, got {v.size}")
    x_raw = v[0:3]
    y_raw = v[3:6]
    x = _normalize(x_raw)
    z = _normalize(np.cross(x, y_raw))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)  # (3, 3)


def rotation_matrix_to_euler_deg(R: np.ndarray) -> Dict[str, float]:
    """Extract (pitch, yaw, roll) in degrees matching thohemp/6DRepNet utils.py."""
    sy = math.sqrt(float(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(float(R[2, 1]), float(R[2, 2]))
        y = math.atan2(float(-R[2, 0]), sy)
        z = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        x = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        y = math.atan2(float(-R[2, 0]), sy)
        z = 0.0
    pitch = math.degrees(x)
    yaw = math.degrees(y)
    roll = math.degrees(z)
    return {
        "pitch": round(pitch, 2),
        "yaw": round(yaw, 2),
        "roll": round(roll, 2),
    }


def decode_headpose(raw: Sequence[float]) -> Dict[str, float]:
    """Decode 6DRepNet raw output (6 floats ortho6d or 9 floats R) to {yaw, pitch, roll} deg."""
    R = ortho6d_to_rotation_matrix(raw)
    return rotation_matrix_to_euler_deg(R)
