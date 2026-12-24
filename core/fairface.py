"""FairFace ResNet-34 attribute decoder. Model and data terms: see NOTICE."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

FAIRFACE_INPUT_SIZE = 224
RACE_LABELS = [
    "White", "Black", "Latino_Hispanic", "East Asian",
    "Southeast Asian", "Indian", "Middle Eastern",
]
GENDER_LABELS = ["Male", "Female"]
AGE_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def _softmax(x: np.ndarray) -> np.ndarray:
    a = x.astype(np.float32) - float(np.max(x))
    e = np.exp(a)
    s = float(np.sum(e))
    return e / s if s > 0 else np.full_like(e, 1.0 / max(1, e.size))


def decode_fairface(logits: Sequence[float]) -> Dict[str, object]:
    vec = np.asarray(logits, dtype=np.float32).reshape(-1)
    if vec.size < 18:
        raise ValueError(f"FairFace expects 18 logits, got {vec.size}")
    p_race = _softmax(vec[0:7])
    p_gender = _softmax(vec[7:9])
    p_age = _softmax(vec[9:18])
    i_race = int(np.argmax(p_race))
    i_gender = int(np.argmax(p_gender))
    i_age = int(np.argmax(p_age))
    return {
        "race": RACE_LABELS[i_race],
        "race_conf": round(float(p_race[i_race]), 4),
        "gender": GENDER_LABELS[i_gender],
        "gender_conf": round(float(p_gender[i_gender]), 4),
        "age": AGE_LABELS[i_age],
        "age_conf": round(float(p_age[i_age]), 4),
    }
