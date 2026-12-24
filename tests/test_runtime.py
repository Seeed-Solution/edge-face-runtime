"""Unit and synthetic-video smoke tests for edge-face-runtime."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from backends.base import FaceBackend
from contracts.validator import validate_payload
from core.facemesh import DrowsinessTracker, LEFT_EYE_IDX, RIGHT_EYE_IDX
from core.geometry import gaussian_blur_faces, letterbox_rgb
from core.headpose import decode_headpose, ortho6d_to_rotation_matrix
from core.pipeline import EdgeDrowsinessPipeline, EdgeFaceAttributesPipeline


class _MockFaceBackend(FaceBackend):
    def __init__(self, *, with_headpose: bool = True, closed_eyes: bool = False, nod: bool = False) -> None:
        self._with_headpose = with_headpose
        self.closed_eyes = closed_eyes
        self.nod = nod

    @property
    def name(self) -> str:
        return "mock"

    def load(self, mode: str, model_paths: Dict[str, str]) -> None:
        return None

    def infer_yunet(self, rgb_640: np.ndarray) -> List[np.ndarray]:
        strides = (8, 16, 32)
        cls_l = [np.zeros((1, (640 // s) ** 2, 1), dtype=np.float32) for s in strides]
        obj_l = [np.zeros((1, (640 // s) ** 2, 1), dtype=np.float32) for s in strides]
        box_l = [np.zeros((1, (640 // s) ** 2, 4), dtype=np.float32) for s in strides]
        kps_l = [np.zeros((1, (640 // s) ** 2, 10), dtype=np.float32) for s in strides]
        # Place one confident face at center (320, 320), 160x160 on stride 16
        cell = 20 * 40 + 20
        cls_l[1][0, cell, 0] = 0.92
        obj_l[1][0, cell, 0] = 0.95
        box_l[1][0, cell, :] = [0.0, 0.0, math.log(10.0), math.log(10.0)]
        return cls_l + obj_l + box_l + kps_l

    def infer_fairface(self, rgb_224: np.ndarray) -> np.ndarray:
        logits = np.zeros(18, dtype=np.float32)
        logits[3] = 5.0    # East Asian
        logits[8] = 5.0    # Female
        logits[12] = 5.0   # 20-29
        return logits

    def infer_facemesh(self, rgb_192: np.ndarray) -> List[np.ndarray]:
        pts = np.full((468, 3), 96.0, dtype=np.float32)
        eye_v = 1.0 if self.closed_eyes else 10.0
        for idx, cx in ((LEFT_EYE_IDX, 60.0), (RIGHT_EYE_IDX, 130.0)):
            pts[idx[0]] = [cx - 15.0, 80.0, 0.0]
            pts[idx[3]] = [cx + 15.0, 80.0, 0.0]
            pts[idx[1]] = [cx - 5.0, 80.0 - eye_v, 0.0]
            pts[idx[2]] = [cx + 5.0, 80.0 - eye_v, 0.0]
            pts[idx[5]] = [cx - 5.0, 80.0 + eye_v, 0.0]
            pts[idx[4]] = [cx + 5.0, 80.0 + eye_v, 0.0]
        pts[78] = [70.0, 140.0, 0.0]
        pts[308] = [120.0, 140.0, 0.0]
        pts[13] = [95.0, 138.0, 0.0]
        pts[14] = [95.0, 142.0, 0.0]
        return [pts.reshape(1, 1, 1, 1404), np.array([[[[8.0]]]], dtype=np.float32)]

    def infer_headpose(self, rgb_224: np.ndarray) -> np.ndarray:
        # Rotate pitch by -30 deg around X if nodding, else identity
        rad = math.radians(-30.0 if self.nod else 0.0)
        c, s = math.cos(rad), math.sin(rad)
        # First two columns of Rx(rad): col0=[1,0,0], col1=[0,c,s]
        return np.array([1.0, 0.0, 0.0, 0.0, c, s], dtype=np.float32)

    def has_headpose(self) -> bool:
        return self._with_headpose


class TestEdgeFaceRuntime(unittest.TestCase):
    def test_headpose_ortho6d_identity_and_pitch(self):
        hp0 = decode_headpose([1, 0, 0, 0, 1, 0])
        self.assertAlmostEqual(hp0["pitch"], 0.0, places=2)
        self.assertAlmostEqual(hp0["yaw"], 0.0, places=2)
        self.assertAlmostEqual(hp0["roll"], 0.0, places=2)

        rad = math.radians(-25.0)
        hp_nod = decode_headpose([1, 0, 0, 0, math.cos(rad), math.sin(rad)])
        self.assertAlmostEqual(hp_nod["pitch"], -25.0, places=1)

    def test_attributes_pipeline_and_privacy_blur(self):
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        frame[200:500, 400:800] = (10, 200, 240)
        pipe = EdgeFaceAttributesPipeline(_MockFaceBackend(), privacy_blur=True)
        payload = pipe.process_frame(frame, now=1000.0)
        self.assertEqual(validate_payload("attributes", payload), [])
        self.assertEqual(payload["faces_count"], 1)
        f = payload["faces"][0]
        self.assertEqual(f["gender"], "Female")
        self.assertEqual(f["age"], "20-29")
        self.assertEqual(f["race"], "East Asian")
        self.assertTrue(f["blur"])
        blurred = gaussian_blur_faces(frame, [f["box"]])
        self.assertEqual(blurred.shape, frame.shape)

    def test_drowsiness_pipeline_ear_and_head_nod(self):
        frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
        backend = _MockFaceBackend(with_headpose=True, closed_eyes=True, nod=True)
        pipe = EdgeDrowsinessPipeline(backend)
        p1 = pipe.process_frame(frame, now=10.0)
        self.assertEqual(validate_payload("drowsiness", p1), [])
        self.assertTrue(p1["drowsiness"]["eyes_closed"])
        self.assertFalse(p1["drowsiness"]["alert_active"])
        p2 = pipe.process_frame(frame, now=12.5)
        self.assertTrue(p2["drowsiness"]["drowsy_by_ear"])
        self.assertTrue(p2["drowsiness"]["head_nodding"])
        self.assertEqual(p2["drowsiness"]["state"], "danger")
        self.assertTrue(p2["drowsiness"]["alert_active"])


if __name__ == "__main__":
    unittest.main()
