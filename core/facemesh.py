"""MediaPipe FaceMesh 468-point (Apache-2.0) decoder and EAR/MAR/PERCLOS drowsiness logic."""
from __future__ import annotations

import collections
from typing import Deque, Dict, Optional, Sequence, Tuple

import numpy as np

FACEMESH_INPUT_SIZE = 192
N_LANDMARKS = 468

# Canonical MediaPipe FaceMesh eye & mouth landmark indices
LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
MOUTH_VERT_IDX = (13, 14)
MOUTH_HORIZ_IDX = (78, 308)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def compute_ear(landmarks: np.ndarray, idx: Tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idx]
    denom = 2.0 * _dist(p1, p4)
    if denom < 1e-6:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / denom


def compute_mar(landmarks: np.ndarray) -> float:
    denom = _dist(landmarks[MOUTH_HORIZ_IDX[0]], landmarks[MOUTH_HORIZ_IDX[1]])
    if denom < 1e-6:
        return 0.0
    return _dist(landmarks[MOUTH_VERT_IDX[0]], landmarks[MOUTH_VERT_IDX[1]]) / denom


def decode_facemesh(
    outputs: Sequence[np.ndarray],
    roi_map: Tuple[float, float, float, float],
    input_size: int = FACEMESH_INPUT_SIZE,
) -> Tuple[np.ndarray, float]:
    """Decode FaceMesh tensors into (468x3 original-frame px, presence in [0,1])."""
    lm = None
    presence = None
    for o in outputs:
        flat = np.asarray(o, dtype=np.float32).reshape(-1)
        if flat.size == N_LANDMARKS * 3:
            lm = flat
        elif flat.size == 1:
            presence = float(flat[0])
    if lm is None:
        raise ValueError("FaceMesh outputs missing 1404-element landmark tensor")
    pts = lm.reshape(N_LANDMARKS, 3).copy()
    finite = pts[:, :2][np.isfinite(pts[:, :2])]
    if finite.size and float(np.abs(finite).max()) <= 4.0:
        pts[:, :2] *= float(input_size)
    ox, oy, sx, sy = roi_map
    pts[:, 0] = ox + pts[:, 0] * sx
    pts[:, 1] = oy + pts[:, 1] * sy
    pts[:, 2] = pts[:, 2] * ((sx + sy) * 0.5)

    if presence is None:
        pres = 1.0
    elif presence < 0.0 or presence > 1.0:
        pres = float(1.0 / (1.0 + np.exp(-np.clip(presence, -40.0, 40.0))))
    else:
        pres = float(presence)
    return pts, pres


class DrowsinessTracker:
    """Temporal EAR / MAR / PERCLOS / yawn + head-pose drowsiness state machine."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.65,
        ear_continuous_sec: float = 2.0,
        perclos_window_sec: float = 60.0,
        perclos_critical_pct: float = 20.0,
        yawn_consecutive_frames: int = 5,
        yawn_count_threshold: int = 3,
        nod_pitch_deg: float = -20.0,
        nod_continuous_sec: float = 1.5,
        distract_yaw_deg: float = 30.0,
        distract_continuous_sec: float = 2.0,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.ear_continuous_sec = ear_continuous_sec
        self.perclos_window_sec = perclos_window_sec
        self.perclos_critical_pct = perclos_critical_pct
        self.yawn_consecutive_frames = yawn_consecutive_frames
        self.yawn_count_threshold = yawn_count_threshold
        self.nod_pitch_deg = nod_pitch_deg
        self.nod_continuous_sec = nod_continuous_sec
        self.distract_yaw_deg = distract_yaw_deg
        self.distract_continuous_sec = distract_continuous_sec

        self._perclos_hist: Deque[Tuple[float, bool]] = collections.deque()
        self._yawn_times: Deque[float] = collections.deque()
        self._closed_since: Optional[float] = None
        self._mouth_open_streak = 0
        self._in_yawn = False
        self._nod_since: Optional[float] = None
        self._distract_since: Optional[float] = None

    def update(
        self,
        landmarks: Optional[np.ndarray],
        now: float,
        head_pose: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        face_valid = landmarks is not None and len(landmarks) >= N_LANDMARKS
        if face_valid:
            left_ear = compute_ear(landmarks, LEFT_EYE_IDX)
            right_ear = compute_ear(landmarks, RIGHT_EYE_IDX)
            avg_ear = 0.5 * (left_ear + right_ear)
            mar = compute_mar(landmarks)
            eyes_closed = avg_ear < self.ear_threshold
            mouth_open = mar > self.mar_threshold
        else:
            left_ear = right_ear = avg_ear = mar = 0.0
            eyes_closed = False
            mouth_open = False

        # PERCLOS rolling window
        if face_valid:
            self._perclos_hist.append((now, eyes_closed))
        cutoff = now - self.perclos_window_sec
        while self._perclos_hist and self._perclos_hist[0][0] < cutoff:
            self._perclos_hist.popleft()
        perclos_pct = (
            100.0 * sum(1 for _, c in self._perclos_hist if c) / len(self._perclos_hist)
            if self._perclos_hist else 0.0
        )

        # Continuous eye closure
        if eyes_closed:
            if self._closed_since is None:
                self._closed_since = now
            closure_sec = now - self._closed_since
        else:
            self._closed_since = None
            closure_sec = 0.0

        # Yawn detection (5-min rolling window)
        yawn_onset = False
        if mouth_open:
            self._mouth_open_streak += 1
            if self._mouth_open_streak >= self.yawn_consecutive_frames and not self._in_yawn:
                self._in_yawn = True
                yawn_onset = True
                self._yawn_times.append(now)
        else:
            self._mouth_open_streak = 0
            self._in_yawn = False
        yawn_cutoff = now - 300.0
        while self._yawn_times and self._yawn_times[0] < yawn_cutoff:
            self._yawn_times.popleft()
        yawn_count_5min = len(self._yawn_times)

        # Head-pose nodding & distraction alerts (6DRepNet)
        head_nodding = False
        distracted = False
        if head_pose is not None:
            pitch = float(head_pose["pitch"])
            yaw = float(head_pose["yaw"])
            if pitch <= self.nod_pitch_deg:
                if self._nod_since is None:
                    self._nod_since = now
                head_nodding = (now - self._nod_since) >= self.nod_continuous_sec
            else:
                self._nod_since = None

            if abs(yaw) >= self.distract_yaw_deg:
                if self._distract_since is None:
                    self._distract_since = now
                distracted = (now - self._distract_since) >= self.distract_continuous_sec
            else:
                self._distract_since = None
        else:
            self._nod_since = None
            self._distract_since = None

        drowsy_by_ear = closure_sec >= self.ear_continuous_sec
        drowsy_by_perclos = perclos_pct >= self.perclos_critical_pct and len(self._perclos_hist) >= 5
        drowsy_by_yawn = yawn_count_5min >= self.yawn_count_threshold

        alert_active = bool(drowsy_by_ear or drowsy_by_perclos or drowsy_by_yawn or head_nodding or distracted)
        if drowsy_by_ear or head_nodding:
            state = "danger"
        elif drowsy_by_perclos or drowsy_by_yawn:
            state = "drowsy"
        elif distracted:
            state = "distracted"
        else:
            state = "alert"

        return {
            "face_valid": face_valid,
            "left_ear": round(left_ear, 4),
            "right_ear": round(right_ear, 4),
            "avg_ear": round(avg_ear, 4),
            "mar": round(mar, 4),
            "eyes_closed": eyes_closed,
            "mouth_open": mouth_open,
            "continuous_closure_sec": round(closure_sec, 2),
            "perclos_pct": round(perclos_pct, 1),
            "is_yawning": self._in_yawn,
            "yawn_onset": yawn_onset,
            "yawn_count_5min": yawn_count_5min,
            "head_pose": head_pose,
            "head_nodding": head_nodding,
            "distracted": distracted,
            "drowsy_by_ear": drowsy_by_ear,
            "drowsy_by_perclos": drowsy_by_perclos,
            "drowsy_by_yawn": drowsy_by_yawn,
            "state": state,
            "alert_active": alert_active,
        }
