"""Run the standard samples in contracts/samples through the shared pipelines."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from backends.base import FaceBackend
from contracts.validator import validate_payload
from core.facemesh import N_LANDMARKS
from core.pipeline import EdgeDrowsinessPipeline, EdgeFaceAttributesPipeline

SAMPLES = sorted((Path(__file__).resolve().parents[1] / "contracts" / "samples").glob("*.json"))
STRIDES = (8, 16, 32)


class SampleBackend(FaceBackend):
    """Returns the model outputs described by a sample."""

    name = "sample"

    def __init__(self, sample):
        self.sample = sample
        self.attribute_logits = list(sample.get("attribute_logits", []))
        self.current = None

    def load(self, mode, model_paths):
        pass

    def infer_yunet(self, rgb_640):
        def tensors(channels):
            return [np.zeros(((640 // s) ** 2, channels), dtype=np.float32) for s in STRIDES]

        cls, obj, bbox, kps = tensors(1), tensors(1), tensors(4), tensors(10)
        level, stride = 1, STRIDES[1]
        for face in self.sample["faces"]:
            left, top, right, bottom = face["box"]
            cx, cy = (left + right) / 2 / stride, (top + bottom) / 2 / stride
            cell = int(cy) * (640 // stride) + int(cx)
            cls[level][cell] = obj[level][cell] = face["score"]
            bbox[level][cell] = [
                cx - int(cx),
                cy - int(cy),
                math.log((right - left) / stride),
                math.log((bottom - top) / stride),
            ]
        return cls + obj + bbox + kps

    def infer_fairface(self, rgb_224):
        return np.array(self.attribute_logits.pop(0), dtype=np.float32)

    def infer_facemesh(self, rgb_192):
        points = np.full((N_LANDMARKS, 3), 96.0, dtype=np.float32)
        for index, xy in self.sample["landmarks"][self.current["landmarks"]].items():
            points[int(index), :2] = xy
        return [points, np.array([1.0], dtype=np.float32)]

    def infer_headpose(self, rgb_224):
        return np.array(self.current["ortho6d"], dtype=np.float32)

    def has_headpose(self):
        return self.sample["head_pose_model"]


def check(got, want, tolerance):
    for key, value in want.items():
        if key == "box":
            np.testing.assert_allclose(got[key], value, atol=1.0)
        elif isinstance(value, float):
            assert got[key] == pytest.approx(value, abs=tolerance), key
        else:
            assert got[key] == value, key


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_sample(path):
    sample = json.loads(path.read_text(encoding="utf-8"))
    backend = SampleBackend(sample)
    image = np.zeros((sample["frame"]["height"], sample["frame"]["width"], 3), dtype=np.uint8)

    if sample["mode"] == "attributes":
        payload = EdgeFaceAttributesPipeline(backend).process_frame(image, now=0.0)
        assert validate_payload("attributes", payload) == []
        results = payload["faces"]
        assert not backend.attribute_logits, "an attribute result was not used"
    else:
        pipeline = EdgeDrowsinessPipeline(backend)
        results = []
        for backend.current in sample["frames"]:
            payload = pipeline.process_frame(image, now=float(backend.current["time"]))
            assert validate_payload("drowsiness", payload) == []
            results.append(payload["drowsiness"])

    assert len(results) == len(sample["expected"])
    for got, want in zip(results, sample["expected"]):
        check(got, want, sample["tolerance"])
