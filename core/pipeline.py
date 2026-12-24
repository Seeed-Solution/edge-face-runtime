"""Shared vision pipelines for `--mode attributes` and `--mode drowsiness`."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from backends.base import FaceBackend
from core.facemesh import DrowsinessTracker, FACEMESH_INPUT_SIZE, decode_facemesh
from core.fairface import FAIRFACE_INPUT_SIZE, decode_fairface
from core.geometry import crop_square_roi_rgb, letterbox_rgb
from core.headpose import HEADPOSE_INPUT_SIZE, decode_headpose
from core.yunet import YUNET_INPUT_SIZE, decode_yunet


class EdgeFaceAttributesPipeline:
    """YuNet-640 (MIT) + FairFace-R34 (MIT/CC BY 4.0) + optional Gaussian privacy blur."""

    def __init__(
        self,
        backend: FaceBackend,
        *,
        device: str = "edge-face",
        stream_id: str = "cam1",
        conf_thres: float = 0.5,
        iou_thres: float = 0.45,
        max_faces: int = 5,
        min_face_px: int = 48,
        crop_pad: float = -0.05,
        privacy_blur: bool = True,
    ) -> None:
        self.backend = backend
        self.device = device
        self.stream_id = stream_id
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_faces = max(1, int(max_faces))
        self.min_face_px = max(0, int(min_face_px))
        self.crop_pad = float(crop_pad)
        self.privacy_blur = bool(privacy_blur)

    def process_frame(self, bgr: np.ndarray, now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.time() if now is None else float(now)
        t0 = time.monotonic()
        rgb640, meta = letterbox_rgb(bgr, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE)
        det_outs = self.backend.infer_yunet(rgb640)
        detections = decode_yunet(det_outs, meta, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
        t1 = time.monotonic()

        faces_out: List[Dict[str, Any]] = []
        for det in detections[: self.max_faces]:
            x1, y1, x2, y2 = det["box"]
            short_side = min(x2 - x1, y2 - y1)
            entry: Dict[str, Any] = {
                "box": det["box"],
                "score": det["score"],
                "blur": self.privacy_blur,
                "gated": short_side < self.min_face_px,
            }
            if not entry["gated"]:
                roi, _ = crop_square_roi_rgb(bgr, det["box"], FAIRFACE_INPUT_SIZE, pad=self.crop_pad)
                logits = self.backend.infer_fairface(roi)
                entry.update(decode_fairface(logits))
            faces_out.append(entry)

        # Include remaining faces (beyond max_faces) as gated/blurred for privacy safety
        for det in detections[self.max_faces :]:
            faces_out.append({
                "box": det["box"],
                "score": det["score"],
                "blur": self.privacy_blur,
                "gated": True,
            })

        t2 = time.monotonic()
        return {
            "timestamp": round(ts, 3),
            "device": self.device,
            "stream_id": self.stream_id,
            "mode": "attributes",
            "privacy_blur": self.privacy_blur,
            "faces_count": len(faces_out),
            "faces": faces_out,
            "inference_time_ms": {
                "detection": round((t1 - t0) * 1000.0, 2),
                "attributes": round((t2 - t1) * 1000.0, 2),
                "total": round((t2 - t0) * 1000.0, 2),
            },
        }


class EdgeDrowsinessPipeline:
    """YuNet-640 (MIT) + MediaPipe FaceMesh-468 (Apache-2.0) + 6DRepNet (MIT)."""

    def __init__(
        self,
        backend: FaceBackend,
        *,
        device: str = "edge-face",
        stream_id: str = "cam1",
        conf_thres: float = 0.5,
        iou_thres: float = 0.45,
        crop_pad: float = 0.25,
        headpose_pad: float = 0.15,
        presence_threshold: float = 0.5,
        tracker_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.stream_id = stream_id
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.crop_pad = float(crop_pad)
        self.headpose_pad = float(headpose_pad)
        self.presence_threshold = float(presence_threshold)
        self.tracker = DrowsinessTracker(**(tracker_kwargs or {}))

    def process_frame(self, bgr: np.ndarray, now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.time() if now is None else float(now)
        t0 = time.monotonic()
        rgb640, meta = letterbox_rgb(bgr, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE)
        det_outs = self.backend.infer_yunet(rgb640)
        detections = decode_yunet(det_outs, meta, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
        t1 = time.monotonic()

        primary = detections[0] if detections else None
        landmarks = None
        presence = 0.0
        head_pose = None
        if primary is not None:
            roi_lm, roi_map = crop_square_roi_rgb(bgr, primary["box"], FACEMESH_INPUT_SIZE, pad=self.crop_pad)
            lm_outs = self.backend.infer_facemesh(roi_lm)
            pts, presence = decode_facemesh(lm_outs, roi_map, FACEMESH_INPUT_SIZE)
            if presence >= self.presence_threshold:
                landmarks = pts
            if self.backend.has_headpose():
                roi_hp, _ = crop_square_roi_rgb(bgr, primary["box"], HEADPOSE_INPUT_SIZE, pad=self.headpose_pad)
                hp_raw = self.backend.infer_headpose(roi_hp)
                head_pose = decode_headpose(hp_raw)

        t2 = time.monotonic()
        drowsy = self.tracker.update(landmarks, ts, head_pose=head_pose)

        return {
            "timestamp": round(ts, 3),
            "device": self.device,
            "stream_id": self.stream_id,
            "mode": "drowsiness",
            "faces_count": len(detections),
            "primary_box": primary["box"] if primary is not None else None,
            "primary_score": primary["score"] if primary is not None else 0.0,
            "landmark_presence": round(presence, 3),
            "drowsiness": drowsy,
            "inference_time_ms": {
                "detection": round((t1 - t0) * 1000.0, 2),
                "stage2": round((t2 - t1) * 1000.0, 2),
                "total": round((t2 - t0) * 1000.0, 2),
            },
        }
