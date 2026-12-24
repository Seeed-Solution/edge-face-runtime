"""Unified Edge Face & DMS runtime entrypoint (`--mode attributes` | `--mode drowsiness`)."""
from __future__ import annotations

import argparse
import collections
import json
import logging
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np
import paho.mqtt.client as mqtt

from backends import create_backend
from contracts.validator import validate_payload
from core.geometry import gaussian_blur_faces
from core.pipeline import EdgeDrowsinessPipeline, EdgeFaceAttributesPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("edge-face")


class SingleThreadFrameGrabber:
    """Owns cv2.VideoCapture exclusively on one thread (FFmpeg read() is not thread-safe)."""

    def __init__(self, uri: str, loop_file: bool = False) -> None:
        self.uri = uri
        self.loop_file = loop_file
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.uri)
            if not cap.isOpened():
                LOG.warning("Failed to open video source %s; retrying in %.1fs", self.uri, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2.0, 15.0)
                continue
            backoff = 1.0
            try:
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.loop_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        LOG.warning("Video stream ended/stalled; reconnecting")
                        break
                    with self._lock:
                        self._frame = frame
                        self._frame_ts = time.monotonic()
            finally:
                cap.release()


class RuntimeState:
    def __init__(self, backend_name: str, mode: str, topic: str) -> None:
        self.lock = threading.Lock()
        self.backend_name = backend_name
        self.mode = mode
        self.topic = topic
        self.frames_processed = 0
        self.mqtt_published = 0
        self.mqtt_rejected = 0
        self.last_timings: Dict[str, float] = {"detection": 0.0, "total": 0.0}
        self.events: Deque[Dict[str, Any]] = collections.deque(maxlen=50)
        self.latest_jpeg: Optional[bytes] = None
        self.started_at = time.time()


def _annotate_jpeg(bgr: np.ndarray, mode: str, payload: Dict[str, Any]) -> bytes:
    vis = bgr.copy()
    if mode == "attributes":
        faces = payload.get("faces", [])
        if payload.get("privacy_blur"):
            vis = gaussian_blur_faces(vis, [f["box"] for f in faces])
        for f in faces:
            x1, y1, x2, y2 = [int(round(v)) for v in f["box"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            if not f.get("gated") and f.get("gender"):
                label = f"{f['gender']} {f.get('age', '')}"
                cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    else:
        box = payload.get("primary_box")
        d = payload.get("drowsiness", {})
        color = (0, 0, 255) if d.get("alert_active") else (0, 220, 0)
        if box:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        hp = d.get("head_pose") or {}
        txt = f"state={d.get('state')} EAR={d.get('avg_ear')} MAR={d.get('mar')} PERCLOS={d.get('perclos_pct')}%"
        if hp:
            txt += f" Y={hp.get('yaw')} P={hp.get('pitch')} R={hp.get('roll')}"
        cv2.putText(vis, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return enc.tobytes() if ok else b""


def _start_http_server(state: RuntimeState, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                with state.lock:
                    body = json.dumps({
                        "status": "ok",
                        "backend": state.backend_name,
                        "mode": state.mode,
                        "topic": state.topic,
                        "frames_processed": state.frames_processed,
                        "inference_time_ms": state.last_timings,
                        "mqtt": {"published": state.mqtt_published, "rejected": state.mqtt_rejected},
                        "uptime_sec": round(time.time() - state.started_at, 1),
                    }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/events":
                with state.lock:
                    body = json.dumps(list(state.events), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/snapshot.jpg":
                with state.lock:
                    jpg = state.latest_jpeg
                if not jpg:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path == "/preview.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with state.lock:
                            jpg = state.latest_jpeg
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii") + b"\r\n\r\n" + jpg + b"\r\n"
                            )
                        time.sleep(0.2)
                except (BrokenPipeError, ConnectionResetError):
                    return

            html = (
                f"<!doctype html><html><head><meta charset='utf-8'><title>Edge Face ({state.mode})</title></head>"
                "<body style='font-family:sans-serif;background:#111;color:#eee;padding:16px'>"
                f"<h2>Edge Face & DMS Runtime ({state.mode})</h2>"
                "<p><a style='color:#6cf' href='/healthz'>/healthz</a> | "
                "<a style='color:#6cf' href='/events'>/events</a> | "
                "<a style='color:#6cf' href='/snapshot.jpg'>/snapshot.jpg</a></p>"
                "<img src='/preview.mjpg' style='max-width:100%;border:1px solid #333'/>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Edge Face & DMS shared runtime")
    parser.add_argument("--mode", choices=("attributes", "drowsiness"), required=True)
    parser.add_argument("--config", required=True, help="Path to config.json")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional exit after N frames (smoke testing)")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    source_cfg = cfg["source"]
    mqtt_cfg = cfg.get("mqtt") or {}
    http_port = int(cfg.get("http", {}).get("port", 8080))
    device_name = str(cfg.get("device_name", f"edge-face-{args.mode}"))
    stream_id = str(source_cfg.get("stream_id", "cam1"))
    fps = max(0.5, float(source_cfg.get("fps", 5.0)))

    backend = create_backend(model_cfg["accelerator"])
    backend.load(args.mode, {
        "yunet": model_cfg.get("yunet_path", ""),
        "fairface": model_cfg.get("fairface_path", ""),
        "facemesh": model_cfg.get("facemesh_path", ""),
        "headpose": model_cfg.get("headpose_path", ""),
    })

    if args.mode == "attributes":
        pipeline = EdgeFaceAttributesPipeline(
            backend,
            device=device_name,
            stream_id=stream_id,
            conf_thres=float(model_cfg.get("conf_thres", 0.5)),
            iou_thres=float(model_cfg.get("iou_thres", 0.45)),
            max_faces=int(model_cfg.get("max_faces", 5)),
            min_face_px=int(model_cfg.get("min_face_px", 48)),
            crop_pad=float(model_cfg.get("crop_pad", -0.05)),
            privacy_blur=bool(model_cfg.get("privacy_blur", True)),
        )
    else:
        pipeline = EdgeDrowsinessPipeline(
            backend,
            device=device_name,
            stream_id=stream_id,
            conf_thres=float(model_cfg.get("conf_thres", 0.5)),
            iou_thres=float(model_cfg.get("iou_thres", 0.45)),
            crop_pad=float(model_cfg.get("crop_pad", 0.25)),
            headpose_pad=float(model_cfg.get("headpose_pad", 0.15)),
            presence_threshold=float(model_cfg.get("presence_threshold", 0.5)),
            tracker_kwargs=model_cfg.get("drowsiness_thresholds"),
        )

    topic = str(mqtt_cfg.get("topic") or f"{device_name}/{args.mode}/{stream_id}/results")
    state = RuntimeState(backend.name, args.mode, topic)
    http_server = _start_http_server(state, http_port)

    client = None
    if mqtt_cfg.get("enabled", True) and mqtt_cfg.get("host"):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{device_name}-{stream_id}")
        if mqtt_cfg.get("username"):
            client.username_pw_set(mqtt_cfg["username"], mqtt_cfg.get("password") or None)
        client.connect_async(mqtt_cfg["host"], int(mqtt_cfg.get("port", 1883)), keepalive=60)
        client.loop_start()

    grabber = SingleThreadFrameGrabber(source_cfg["uri"], loop_file=bool(source_cfg.get("loop_file", False)))
    grabber.start()

    stop_ev = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())

    LOG.info("Edge Face ready: backend=%s mode=%s topic=%s http=%d", backend.name, args.mode, topic, http_port)
    period = 1.0 / fps
    try:
        while not stop_ev.is_set():
            loop_t0 = time.monotonic()
            frame = grabber.latest()
            if frame is not None:
                payload = pipeline.process_frame(frame)
                errs = validate_payload(args.mode, payload)
                jpg = _annotate_jpeg(frame, args.mode, payload)
                with state.lock:
                    state.frames_processed += 1
                    state.last_timings = payload["inference_time_ms"]
                    state.latest_jpeg = jpg
                    state.events.appendleft(payload)
                    if errs:
                        state.mqtt_rejected += 1
                    elif client is not None:
                        client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=0, retain=False)
                        state.mqtt_published += 1
                if args.max_frames > 0 and state.frames_processed >= args.max_frames:
                    break
            elapsed = time.monotonic() - loop_t0
            if elapsed < period:
                stop_ev.wait(period - elapsed)
    finally:
        grabber.stop()
        if client is not None:
            client.loop_stop()
            client.disconnect()
        http_server.shutdown()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
