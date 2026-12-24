"""OpenCV Zoo YuNet-640 (MIT) 12-tensor decoder and NMS. Pure numpy."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.geometry import LetterboxMeta

YUNET_INPUT_SIZE = 640
_STRIDES: Tuple[int, int, int] = (8, 16, 32)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> List[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = order[1:][iou <= iou_thres]
    return keep


def decode_yunet(
    outputs: Sequence[np.ndarray],
    meta: LetterboxMeta,
    conf_thres: float = 0.5,
    iou_thres: float = 0.45,
    input_size: int = YUNET_INPUT_SIZE,
) -> List[Dict]:
    """Decode 12 YuNet tensors into sorted original-frame face dicts."""
    arrs = [np.asarray(o, dtype=np.float32) for o in outputs]
    if len(arrs) != 12:
        raise ValueError(f"YuNet expects 12 outputs, got {len(arrs)}")

    all_boxes = []
    all_scores = []
    all_kps = []
    for idx, stride in enumerate(_STRIDES):
        gw = input_size // stride
        n = gw * gw
        cls = arrs[idx].reshape(n)
        obj = arrs[idx + 3].reshape(n)
        bbox = arrs[idx + 6].reshape(n, 4)
        kps = arrs[idx + 9].reshape(n, 10)

        sc = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        mask = sc >= conf_thres
        if not np.any(mask):
            continue
        idxs = np.nonzero(mask)[0]
        rows = (idxs // gw).astype(np.float32)
        cols = (idxs % gw).astype(np.float32)
        b = bbox[idxs]
        cx = (cols + b[:, 0]) * stride
        cy = (rows + b[:, 1]) * stride
        bw = np.exp(np.clip(b[:, 2], -10.0, 10.0)) * stride
        bh = np.exp(np.clip(b[:, 3], -10.0, 10.0)) * stride
        xyxy = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

        k = kps[idxs].reshape(-1, 5, 2)
        k_xy = np.empty_like(k)
        k_xy[:, :, 0] = (cols[:, None] + k[:, :, 0]) * stride
        k_xy[:, :, 1] = (rows[:, None] + k[:, :, 1]) * stride

        all_boxes.append(xyxy)
        all_scores.append(sc[idxs])
        all_kps.append(k_xy)

    if not all_boxes:
        return []

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    kps_all = np.concatenate(all_kps, axis=0)
    keep = nms_xyxy(boxes, scores, iou_thres)

    faces: List[Dict] = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        x1 = float(np.clip((x1 - meta.pad_left) / meta.scale, 0.0, meta.orig_w))
        y1 = float(np.clip((y1 - meta.pad_top) / meta.scale, 0.0, meta.orig_h))
        x2 = float(np.clip((x2 - meta.pad_left) / meta.scale, 0.0, meta.orig_w))
        y2 = float(np.clip((y2 - meta.pad_top) / meta.scale, 0.0, meta.orig_h))
        pts = []
        for kx, ky in kps_all[i]:
            px = float(np.clip((kx - meta.pad_left) / meta.scale, 0.0, meta.orig_w))
            py = float(np.clip((ky - meta.pad_top) / meta.scale, 0.0, meta.orig_h))
            pts.append([round(px, 1), round(py, 1)])
        faces.append({
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "score": round(float(scores[i]), 4),
            "kps5": pts,
        })
    faces.sort(key=lambda d: d["score"], reverse=True)
    return faces
