"""MQTT payload contract validators for Edge Face Attributes and Drowsiness modes."""
from __future__ import annotations

from typing import Any, Dict, List


def validate_payload(mode: str, payload: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a dict"]
    for key in ("timestamp", "device", "stream_id", "mode", "faces_count", "inference_time_ms"):
        if key not in payload:
            errs.append(f"missing required field: {key}")
    if payload.get("mode") != mode:
        errs.append(f"mode mismatch: expected {mode!r}, got {payload.get('mode')!r}")
    if mode == "attributes":
        if not isinstance(payload.get("faces"), list):
            errs.append("attributes payload must include 'faces' list")
    elif mode == "drowsiness":
        if not isinstance(payload.get("drowsiness"), dict):
            errs.append("drowsiness payload must include 'drowsiness' dict")
        else:
            for k in ("state", "alert_active", "perclos_pct", "avg_ear", "mar"):
                if k not in payload["drowsiness"]:
                    errs.append(f"drowsiness missing field: {k}")
    else:
        errs.append(f"unknown mode: {mode!r}")
    return errs
