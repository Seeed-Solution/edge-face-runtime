"""Image preprocessing, padded square ROI cropping, and Gaussian privacy blur."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxMeta:
    orig_w: int
    orig_h: int
    input_w: int
    input_h: int
    scale: float
    pad_left: int
    pad_top: int


def letterbox_rgb(bgr: np.ndarray, input_w: int = 640, input_h: int = 640) -> Tuple[np.ndarray, LetterboxMeta]:
    """Convert BGR frame to RGB letterboxed to (input_h, input_w) with 114 padding."""
    orig_h, orig_w = bgr.shape[:2]
    scale = min(input_w / max(orig_w, 1), input_h / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pad_left = (input_w - new_w) // 2
    pad_top = (input_h - new_h) // 2
    canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = rgb
    return canvas, LetterboxMeta(orig_w, orig_h, input_w, input_h, scale, pad_left, pad_top)


def crop_square_roi_rgb(
    bgr: np.ndarray,
    box_xyxy: Sequence[float],
    out_size: int,
    pad: float = 0.0,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Crop a padded square ROI around `box_xyxy` and return (rgb_uint8, (ox, oy, sx, sy))."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    side = max(bw, bh) * (1.0 + 2.0 * float(pad))
    side = max(4.0, side)
    half = side * 0.5
    ox = cx - half
    oy = cy - half

    ix1 = int(np.floor(ox))
    iy1 = int(np.floor(oy))
    ix2 = int(np.ceil(ox + side))
    iy2 = int(np.ceil(oy + side))

    # Clamp and pad out-of-frame borders with edge replication
    pad_l = max(0, -ix1)
    pad_t = max(0, -iy1)
    pad_r = max(0, ix2 - w)
    pad_b = max(0, iy2 - h)
    cx1, cy1 = max(0, ix1), max(0, iy1)
    cx2, cy2 = min(w, ix2), min(h, iy2)
    patch = bgr[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        patch = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    elif pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

    roi_bgr = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    actual_w = max(1.0, float(ix2 - ix1))
    actual_h = max(1.0, float(iy2 - iy1))
    roi_map = (float(ix1), float(iy1), actual_w / float(out_size), actual_h / float(out_size))
    return roi_rgb, roi_map


def gaussian_blur_faces(bgr: np.ndarray, boxes_xyxy: Iterable[Sequence[float]]) -> np.ndarray:
    """Apply in-place-safe Gaussian privacy blur over all detected face boxes."""
    out = bgr.copy()
    h, w = out.shape[:2]
    for box in boxes_xyxy:
        x1 = max(0, min(w - 1, int(round(box[0]))))
        y1 = max(0, min(h - 1, int(round(box[1]))))
        x2 = max(x1 + 1, min(w, int(round(box[2]))))
        y2 = max(y1 + 1, min(h, int(round(box[3]))))
        roi = out[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        k = max(15, (min(x2 - x1, y2 - y1) // 3) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out
