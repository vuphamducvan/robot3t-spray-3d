"""Robot3T Web Control Server (HTTP REST API + Real-Time UDP Bridge to Unity).

Replaces standalone PyQt5 windows with a fast Client-Server architecture:
- Keeps YOLO-Pose AI (GPU), PantsLandmarks3D, and Zivid 2 M70 bridge warm in memory.
- Serves the modern interactive Web Studio at http://127.0.0.1:8080 (and LAN Wi-Fi IP).
- Sends real-time trajectory & control commands to Unity over UDP (port 9090).
- Receives live robot joint/TCP/tilt telemetry from Unity over UDP (port 9091).
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import socket
import sys
import threading
import urllib.parse
import webbrowser

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LANDMARKS_DIR = PROJECT_ROOT / "landmarks_3d"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(LANDMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(LANDMARKS_DIR))

from landmarks_3d.extractor import PantsLandmarks3D
from landmarks_3d.size_classifier import RelativeSizeClassifier
from landmarks_3d.spray_planner import (
    apply_camera_standoff_to_path,
    apply_method_to_garment,
    build_drawn_spray_path,
    export_drawn_plan,
    load_drawn_template,
    path_bundle_to_2d_strokes,
    save_drawn_template,
)
from landmarks_3d.spray_unity_export import export_unity_trace
from robot_pipeline.zivid_capture_bridge import (
    capture_from_dataset_demo,
    capture_from_real_zivid,
)
from web_server.udp_protocol import (
    DEFAULT_HTTP_HOST,
    DEFAULT_HTTP_PORT,
    SERVER_TELEMETRY_PORT,
    UNITY_CMD_HOST,
    UNITY_CMD_PORT,
    UnityTelemetryReceiver,
    send_udp_json,
)


def _sample_sort_key(path: Path):
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else 10**9


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _rasterize_forbidden_circles(shape, circles):
    """Build a uint8 forbidden mask from web canvas brush strokes/circles [{u, v, r}]."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if not circles:
        return mask
    for item in circles:
        if isinstance(item, dict) and "points" in item:
            pts = item.get("points", [])
            r = max(2, int(round(float(item.get("r", 24)))))
            for i in range(len(pts)):
                u = int(np.clip(round(float(pts[i][0])), 0, w - 1))
                v = int(np.clip(round(float(pts[i][1])), 0, h - 1))
                cv2.circle(mask, (u, v), r, 255, -1)
                if i > 0:
                    u0 = int(np.clip(round(float(pts[i - 1][0])), 0, w - 1))
                    v0 = int(np.clip(round(float(pts[i - 1][1])), 0, h - 1))
                    cv2.line(mask, (u0, v0), (u, v), 255, r * 2)
        elif isinstance(item, dict) and "u" in item and "v" in item:
            u = int(np.clip(round(float(item["u"])), 0, w - 1))
            v = int(np.clip(round(float(item["v"])), 0, h - 1))
            r = max(2, int(round(float(item.get("r", 24)))))
            cv2.circle(mask, (u, v), r, 255, -1)
    return mask


class Robot3TBackend:
    """Thread-safe core state holding loaded garment cloud, cached YOLO model, and UDP bridge."""

    def __init__(
        self,
        dataset_dir: Path = Path(r"D:\INTERN\Robot3T\dataset\_3D"),
        unity_host: str = UNITY_CMD_HOST,
        unity_cmd_port: int = UNITY_CMD_PORT,
        telemetry_port: int = SERVER_TELEMETRY_PORT,
    ):
        self.project_root = PROJECT_ROOT
        self.dataset_dir = Path(dataset_dir)
        self.zivid_live_dir = self.project_root / "output_spray_plans/zivid_live"
        self.gui_labels_dir = self.project_root / "output_landmarks/gui_labels"
        self.output_plans_dir = self.project_root / "output_spray_plans"
        self.template_file = self.output_plans_dir / "saved_drawn_template.json"
        self.yolo_weights = (
            self.project_root / "landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/weights/best.pt"
        )
        self.unity_host = unity_host
        self.unity_cmd_port = int(unity_cmd_port)

        self.lock = threading.RLock()
        self.extractor = PantsLandmarks3D()
        self.size_model = RelativeSizeClassifier.fit(self.gui_labels_dir.rglob("*_landmarks_3d.json"))
        self._yolo_model = None
        self._yolo_device = None
        self._yolo_status = "standby"

        # Active loaded sample state
        self.current_ply: Path | None = None
        self.sample_id: str = ""
        self.xyz: np.ndarray | None = None
        self.bgr: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.height_map: np.ndarray | None = None
        self.plane: dict | None = None
        self.landmarks: dict = {}
        self.annotation_source: str = ""
        self.size_result: dict | None = None
        self.contour_uv: list = []
        self.cached_jpg: bytes = b""
        self.image_version: int = 0

        self.telemetry = UnityTelemetryReceiver(port=telemetry_port)
        self.telemetry.start()

    def shutdown(self):
        self.telemetry.stop()

    def preload_yolo_async(self):
        def _load():
            with self.lock:
                self._ensure_yolo_loaded()
        threading.Thread(target=_load, name="PreloadYOLO", daemon=True).start()

    def _ensure_yolo_loaded(self):
        if self._yolo_model is not None:
            return True
        if not self.yolo_weights.is_file():
            self._yolo_status = "missing_weights"
            return False
        try:
            import torch
            from ultralytics import YOLO

            self._yolo_device = "0" if torch.cuda.is_available() else "cpu"
            self._yolo_model = YOLO(str(self.yolo_weights))
            self._yolo_status = f"ready ({self._yolo_device})"
            return True
        except Exception as exc:
            self._yolo_status = f"error: {exc}"
            return False

    def _predict_yolo_landmarks(self, xyz, bgr, mask, plane):
        if not self._ensure_yolo_loaded():
            return None, None
        try:
            from landmarks_3d.predict_pose_3d import predict_landmarks
            return predict_landmarks(
                self._yolo_model,
                self.extractor,
                xyz, bgr, mask, plane,
                conf=0.05,
                device=self._yolo_device,
                refine_contour=True,
            )
        except Exception:
            return None, None

    def list_samples(self) -> list[dict]:
        items = []
        if self.zivid_live_dir.is_dir():
            live_files = sorted(
                self.zivid_live_dir.glob("*.ply"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in live_files:
                items.append({
                    "sample_id": p.stem,
                    "group": "Zivid Live",
                    "ply_path": str(p.resolve()),
                })
        if self.dataset_dir.is_dir():
            for p in sorted(self.dataset_dir.glob("*.ply"), key=_sample_sort_key):
                items.append({
                    "sample_id": p.stem,
                    "group": "Dataset",
                    "ply_path": str(p.resolve()),
                })
        return items

    def _resolve_ply_path(self, sample_id_or_path: str) -> Path:
        cand = Path(sample_id_or_path)
        if cand.is_file():
            return cand
        for folder in (self.zivid_live_dir, self.dataset_dir):
            p = folder / f"{sample_id_or_path}.ply"
            if p.is_file():
                return p
            p2 = folder / sample_id_or_path
            if p2.is_file():
                return p2
        raise FileNotFoundError(f"Không tìm thấy file PLY: {sample_id_or_path}")

    def _saved_landmark_json(self, sample_id: str) -> Path:
        return self.gui_labels_dir / sample_id / f"{sample_id}_landmarks_3d.json"

    def _compute_contour_uv(self, mask: np.ndarray) -> list:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        eps = 0.0015 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
        return [[int(p[0]), int(p[1])] for p in approx]

    def _encode_current_jpeg(self, bgr: np.ndarray, mask: np.ndarray) -> bytes:
        overlay = bgr.copy()
        tint = np.zeros_like(overlay)
        tint[mask > 0] = (140, 80, 30)
        overlay = cv2.addWeighted(overlay, 0.90, tint, 0.14, 0)
        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return buf.tobytes() if ok else b""

    def load_sample(self, sample_id_or_path: str, force_yolo: bool = False) -> dict:
        with self.lock:
            ply_path = self._resolve_ply_path(sample_id_or_path)
            xyz, bgr, _ = self.extractor.detector.load_ply(str(ply_path))
            plane = self.extractor.detector.fit_dominant_plane(xyz)
            mask, height_map = self.extractor.detector.segment_pants(xyz, bgr, plane)
            if mask is None or int(np.count_nonzero(mask)) < 500:
                raise RuntimeError(f"Không tách được mask quần trên {ply_path.name}")

            saved_path = self._saved_landmark_json(ply_path.stem)
            yolo_meta = None
            if saved_path.is_file() and not force_yolo:
                data = json.loads(saved_path.read_text(encoding="utf-8"))
                landmarks = data["landmarks"]
                source = data.get("annotation_source", "saved_json")
            else:
                ai_lm, yolo_meta = self._predict_yolo_landmarks(xyz, bgr, mask, plane)
                if ai_lm:
                    landmarks = ai_lm
                    conf = float(yolo_meta.get("box_confidence", 0.0)) * 100.0
                    source = f"YOLO-Pose AI ({conf:.1f}%)"
                else:
                    landmarks = self.extractor.extract_landmarks(xyz, bgr, mask, height_map, plane)
                    source = "Hình học 3D tự động"

            if not landmarks:
                raise RuntimeError("Không trích xuất được 12 mốc giải phẫu")

            self.current_ply = ply_path.resolve()
            self.sample_id = ply_path.stem
            self.xyz = xyz
            self.bgr = bgr
            self.mask = mask
            self.height_map = height_map
            self.plane = plane
            self.landmarks = landmarks
            self.annotation_source = source
            self.size_result = self.size_model.classify(landmarks)
            self.contour_uv = self._compute_contour_uv(mask)
            self.cached_jpg = self._encode_current_jpeg(bgr, mask)
            self.image_version += 1
            return self.current_sample_payload()

    def current_sample_payload(self) -> dict:
        with self.lock:
            if self.bgr is None:
                return {"loaded": False}
            h, w = self.bgr.shape[:2]
            return {
                "loaded": True,
                "sample_id": self.sample_id,
                "ply_path": str(self.current_ply),
                "width": int(w),
                "height": int(h),
                "image_version": self.image_version,
                "annotation_source": self.annotation_source,
                "landmark_order": list(self.extractor.LANDMARK_NAMES),
                "skeleton_edges": [list(e) for e in self.extractor.SKELETON_EDGES],
                "landmarks": self.landmarks,
                "size": self.size_result,
                "contour_uv": self.contour_uv,
            }

    def update_landmarks(self, updates: dict, save_to_disk: bool = False) -> dict:
        with self.lock:
            if self.xyz is None or self.bgr is None:
                raise RuntimeError("Chưa nạp mẫu quần nào")
            h, w = self.bgr.shape[:2]
            rgb = self.bgr[:, :, ::-1]
            for name, uv in (updates or {}).items():
                if name not in self.landmarks:
                    continue
                u = int(np.clip(round(float(uv[0])), 0, w - 1))
                v = int(np.clip(round(float(uv[1])), 0, h - 1))
                p3d = np.asarray(self.extractor.get_valid_3d_point(self.xyz, u, v, rgb=rgb), dtype=float)
                if p3d.shape != (3,) or not np.isfinite(p3d).all() or p3d[2] <= 500.0:
                    continue
                nrm = np.asarray(self.extractor.estimate_normal(self.xyz, u, v, rgb=rgb), dtype=float)
                z_table = self.plane["a"] * p3d[0] + self.plane["b"] * p3d[1] + self.plane["c"]
                self.landmarks[name] = {
                    "pixel_u": u,
                    "pixel_v": v,
                    "coord_3d_mm": [round(float(val), 3) for val in p3d],
                    "height_above_table_mm": round(float(z_table - p3d[2]), 2),
                    "normal_vector": [round(float(val), 6) for val in nrm],
                }
            self.size_result = self.size_model.classify(self.landmarks)
            self.annotation_source = "Đã hiệu chỉnh trên Web Studio"

            saved_dir = None
            if save_to_disk:
                sample_dir = self.gui_labels_dir / self.sample_id
                sample_dir.mkdir(parents=True, exist_ok=True)
                payload = {
                    "sample": self.sample_id,
                    "source_ply": str(self.current_ply),
                    "annotation_source": "web_studio_review",
                    "review_status": "human_reviewed",
                    "review_required": False,
                    "reviewed_utc": datetime.now(timezone.utc).isoformat(),
                    "plane_equation": {
                        "a": float(self.plane["a"]),
                        "b": float(self.plane["b"]),
                        "c": float(self.plane["c"]),
                        "normal": [float(v) for v in self.plane["normal"]],
                    },
                    "landmarks_count": len(self.landmarks),
                    "landmark_order": list(self.extractor.LANDMARK_NAMES),
                    "landmarks": self.landmarks,
                    "skeleton_edges": [list(e) for e in self.extractor.SKELETON_EDGES],
                }
                (sample_dir / f"{self.sample_id}_landmarks_3d.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                self.extractor.export_yolo_pose_label(
                    self.landmarks, str(sample_dir / f"{self.sample_id}_yolo_pose.txt"), w, h
                )
                saved_dir = str(sample_dir)

            out = self.current_sample_payload()
            out["saved_dir"] = saved_dir
            return out

    def template_summary(self) -> dict:
        tpl = load_drawn_template(self.template_file)
        if not tpl:
            return {"exists": False}
        sp = tpl.get("source_path", {})
        return {
            "exists": True,
            "source_sample_id": tpl.get("source_sample_id"),
            "point_count": len(sp.get("waypoints", [])),
            "segment_count": int(sp.get("segment_count", 0)),
        }

    def save_template_from_strokes(self, strokes: list, forbidden_circles: list, spacing_mm: float = 3.0) -> dict:
        with self.lock:
            if self.xyz is None or self.mask is None:
                raise RuntimeError("Chưa nạp mẫu quần nào")
            if not strokes:
                raise ValueError("Hãy vẽ ít nhất 1 nét phun màu vàng trước khi lưu Mẫu chuẩn.")
            forbidden = _rasterize_forbidden_circles(self.mask.shape, forbidden_circles)
            fine_spacing = min(3.0, max(2.0, float(spacing_mm)))
            source_path = build_drawn_spray_path(
                strokes, forbidden, self.mask, self.xyz, self.extractor,
                waypoint_spacing_mm=fine_spacing, image_bgr=self.bgr,
            )
            save_drawn_template(
                self.template_file,
                self.sample_id,
                self.current_ply,
                self.landmarks,
                self.extractor.LANDMARK_NAMES,
                source_path,
            )
            return {
                "ok": True,
                "template": self.template_summary(),
                "message": (
                    f"Đã lưu Mẫu chuẩn từ {self.sample_id} "
                    f"({len(source_path['waypoints'])} điểm, {source_path['segment_count']} đoạn)."
                ),
            }

    def _compute_path(self, body: dict):
        method = str(body.get("method", "P3_P4")).upper()
        strokes = body.get("strokes", [])
        forbidden_circles = body.get("forbidden_circles", [])
        p1_spacing_mm = float(body.get("p1_spacing_mm", 25.0))
        waypoint_spacing_mm = float(body.get("waypoint_spacing_mm", 8.0))
        preserve_shape = bool(body.get("preserve_shape", True))

        forbidden = _rasterize_forbidden_circles(self.mask.shape, forbidden_circles)
        if method == "MANUAL":
            if not strokes:
                raise ValueError("Chưa có nét vẽ màu vàng trên quần.")
            path = build_drawn_spray_path(
                strokes, forbidden, self.mask, self.xyz, self.extractor,
                waypoint_spacing_mm=waypoint_spacing_mm, image_bgr=self.bgr,
            )
        else:
            tpl = load_drawn_template(self.template_file) if method != "P1" else None
            path = apply_method_to_garment(
                method,
                self.mask,
                self.xyz,
                self.landmarks,
                self.extractor,
                forbidden_mask=forbidden,
                template_payload=tpl,
                spacing_mm=p1_spacing_mm,
                waypoint_spacing_mm=waypoint_spacing_mm,
                preserve_shape=preserve_shape,
                smooth_curves=preserve_shape,
                image_bgr=self.bgr,
            )
        return method, path, forbidden

    def preview_plan(self, body: dict) -> dict:
        with self.lock:
            if self.xyz is None or self.mask is None:
                raise RuntimeError("Chưa nạp mẫu quần nào")
            method, path, _ = self._compute_path(body)
            strokes_2d = path_bundle_to_2d_strokes(path)
            rec_orient = "fixed_down" if method == "P1" else "normal_clamped"
            return {
                "ok": True,
                "method": method,
                "recommended_orientation": rec_orient,
                "point_count": len(path["waypoints"]),
                "segment_count": int(path["segment_count"]),
                "registration_rmse_mm": float(path.get("registration_rmse_mm", 0.0)),
                "strokes": strokes_2d,
            }

    def export_and_push_unity(self, body: dict) -> dict:
        with self.lock:
            if self.xyz is None or self.mask is None:
                raise RuntimeError("Chưa nạp mẫu quần nào")
            method, path, forbidden = self._compute_path(body)
            standoff_mm = float(body.get("standoff_mm", 0.0))
            orient_req = str(body.get("orientation_mode", "auto"))
            if orient_req == "auto":
                orient_mode = "fixed_down" if method == "P1" else "normal_clamped"
            else:
                orient_mode = orient_req
            use_6dof = orient_mode == "normal_clamped"

            if standoff_mm > 0.0:
                path = apply_camera_standoff_to_path(
                    path, standoff_mm=standoff_mm, along_vertical=not use_6dof
                )

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            prefix = f"web_{method.lower()}"
            run_dir = self.output_plans_dir / self.sample_id / f"{prefix}_{stamp}"
            extra = {
                "sample": self.sample_id,
                "sample_id": self.sample_id,
                "source_ply": str(self.current_ply),
                "relative_size": self.size_result,
                "selected_method": method,
                "standoff_mm": standoff_mm,
                "orientation_mode": orient_mode,
                "source": f"web_studio_{method}",
            }
            files = export_drawn_plan(
                path, self.bgr, self.mask, forbidden,
                run_dir, f"01_{prefix}_camera_path", extra=extra,
            )
            unity_res = export_unity_trace(
                files["csv"], run_dir, self.project_root,
                source_ply=self.current_ply, sample_id=self.sample_id,
                orientation_mode=orient_mode,
            )
            auto_play = bool(body.get("auto_play", True))
            udp_packet = {
                "cmd": "LOAD_TRAJECTORY",
                "sample_id": self.sample_id,
                "ply_path": str(self.current_ply),
                "trajectory_csv": str(Path(unity_res["trace"]).resolve()),
                "method": method,
                "orientation_mode": orient_mode,
                "standoff_mm": standoff_mm,
                "auto_play": auto_play,
            }
            udp_bytes = send_udp_json(udp_packet, self.unity_host, self.unity_cmd_port)
            return {
                "ok": True,
                "method": method,
                "orientation_mode": orient_mode,
                "standoff_mm": standoff_mm,
                "point_count": int(unity_res["point_count"]),
                "segment_count": int(unity_res["segment_count"]),
                "trajectory_csv": udp_packet["trajectory_csv"],
                "run_dir": str(run_dir),
                "udp_sent_bytes": udp_bytes,
                "strokes": path_bundle_to_2d_strokes(path),
                "message": (
                    f"Đã xuất [{method} | {'6-DOF mặt vải 3D' if use_6dof else '2.5D vuông góc sàn'}, d={standoff_mm:.0f}mm] "
                    f"({unity_res['point_count']} điểm) và gửi lệnh UDP sang Unity!"
                ),
            }

    def capture_zivid(self, simulate_if_missing: bool = False, auto_send_unity: bool = False, method: str = "P3_P4", standoff_mm: float = 0.0) -> dict:
        with self.lock:
            self.zivid_live_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = self.zivid_live_dir / "latest_zivid_capture.json"
            try:
                cap = capture_from_real_zivid(self.zivid_live_dir, denim_hdr=True)
            except Exception as exc:
                if simulate_if_missing:
                    cap = capture_from_dataset_demo(self.dataset_dir, manifest_path)
                    cap["hardware_note"] = str(exc)
                else:
                    raise RuntimeError(f"Chưa kết nối được camera Zivid 2 M70 thật: {exc}")

            cap["schema"] = "robot3t-zivid-capture-v1"
            cap["created_at"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(cap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            sample_data = self.load_sample(cap["ply_path"], force_yolo=True)
            out = {
                "ok": True,
                "capture": cap,
                "sample": sample_data,
            }
            if auto_send_unity:
                eff_method = method
                if eff_method != "P1" and not self.template_summary().get("exists"):
                    eff_method = "P1"
                out["export"] = self.export_and_push_unity({
                    "method": eff_method,
                    "standoff_mm": standoff_mm,
                    "orientation_mode": "auto",
                    "preserve_shape": True,
                    "auto_play": True,
                })
            return out

    def send_unity_command(self, body: dict) -> dict:
        cmd = str(body.get("cmd", "")).upper().strip()
        if not cmd:
            raise ValueError("Thiếu trường 'cmd'")
        packet = dict(body)
        packet["cmd"] = cmd
        n = send_udp_json(packet, self.unity_host, self.unity_cmd_port)
        return {"ok": True, "cmd": cmd, "udp_sent_bytes": n}


def make_handler(backend: Robot3TBackend, static_dir: Path):
    class Robot3THandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Keep console tidy (skip high-frequency /api/status polling noise)
            if args and isinstance(args[0], str) and "/api/status" in args[0]:
                return
            super().log_message(fmt, *args)

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/status":
                    self._send_json({
                        "ok": True,
                        "yolo_status": backend._yolo_status,
                        "sample": backend.current_sample_payload(),
                        "template": backend.template_summary(),
                        "unity": backend.telemetry.snapshot(),
                        "udp_cmd_port": backend.unity_cmd_port,
                        "udp_telemetry_port": backend.telemetry.port,
                    })
                    return
                if path == "/api/samples":
                    self._send_json({"ok": True, "samples": backend.list_samples()})
                    return
                if path == "/api/sample/image":
                    with backend.lock:
                        jpg = backend.cached_jpg
                    if not jpg:
                        self._send_json({"ok": False, "error": "Chưa nạp mẫu quần"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_bytes(jpg, "image/jpeg")
                    return

                # Serve static Web Studio assets
                rel = "index.html" if path in ("/", "") else path.lstrip("/")
                target = (static_dir / rel).resolve()
                if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                    self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
                if path == "/api/sample/load":
                    sample = body.get("sample_id") or body.get("ply_path")
                    if not sample:
                        raise ValueError("Thiếu sample_id hoặc ply_path")
                    res = backend.load_sample(str(sample), force_yolo=bool(body.get("force_yolo", False)))
                    self._send_json({"ok": True, "sample": res})
                    return
                if path == "/api/sample/landmarks":
                    if body.get("recompute_yolo"):
                        res = backend.load_sample(str(backend.current_ply), force_yolo=True)
                        self._send_json({"ok": True, "sample": res})
                        return
                    res = backend.update_landmarks(
                        body.get("landmarks", {}),
                        save_to_disk=bool(body.get("save", False)),
                    )
                    self._send_json({"ok": True, "sample": res})
                    return
                if path == "/api/zivid/capture":
                    res = backend.capture_zivid(
                        simulate_if_missing=bool(body.get("simulate_if_missing", False)),
                        auto_send_unity=bool(body.get("auto_send_unity", False)),
                        method=str(body.get("method", "P3_P4")),
                        standoff_mm=float(body.get("standoff_mm", 0.0)),
                    )
                    self._send_json(res)
                    return
                if path == "/api/template/save":
                    res = backend.save_template_from_strokes(
                        body.get("strokes", []),
                        body.get("forbidden_circles", []),
                        spacing_mm=float(body.get("spacing_mm", 3.0)),
                    )
                    self._send_json(res)
                    return
                if path == "/api/plan/preview":
                    res = backend.preview_plan(body)
                    self._send_json(res)
                    return
                if path == "/api/plan/export_unity":
                    res = backend.export_and_push_unity(body)
                    self._send_json(res)
                    return
                if path == "/api/unity/command":
                    res = backend.send_unity_command(body)
                    self._send_json(res)
                    return
                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return Robot3THandler


def start_server(
    host: str = DEFAULT_HTTP_HOST,
    port: int = DEFAULT_HTTP_PORT,
    dataset_dir: Path = Path(r"D:\INTERN\Robot3T\dataset\_3D"),
    unity_host: str = UNITY_CMD_HOST,
    unity_cmd_port: int = UNITY_CMD_PORT,
    telemetry_port: int = SERVER_TELEMETRY_PORT,
    preload_yolo: bool = True,
    initial_sample: str | None = None,
):
    backend = Robot3TBackend(
        dataset_dir=dataset_dir,
        unity_host=unity_host,
        unity_cmd_port=unity_cmd_port,
        telemetry_port=telemetry_port,
    )
    if preload_yolo:
        backend.preload_yolo_async()
    if initial_sample:
        try:
            backend.load_sample(initial_sample)
        except Exception as exc:
            print(f"[!] Không nạp được mẫu khởi đầu {initial_sample}: {exc}")

    static_dir = Path(__file__).resolve().parent / "static"
    handler_cls = make_handler(backend, static_dir)
    httpd = ThreadingHTTPServer((host, int(port)), handler_cls)
    return httpd, backend


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HTTP_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--dataset-dir", type=Path, default=Path(r"D:\INTERN\Robot3T\dataset\_3D"))
    parser.add_argument("--unity-host", default=UNITY_CMD_HOST)
    parser.add_argument("--unity-cmd-port", type=int, default=UNITY_CMD_PORT)
    parser.add_argument("--telemetry-port", type=int, default=SERVER_TELEMETRY_PORT)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--no-preload-yolo", action="store_true")
    args = parser.parse_args(argv)

    httpd, backend = start_server(
        host=args.host,
        port=args.port,
        dataset_dir=args.dataset_dir,
        unity_host=args.unity_host,
        unity_cmd_port=args.unity_cmd_port,
        telemetry_port=args.telemetry_port,
        preload_yolo=not args.no_preload_yolo,
    )
    lan_ip = _detect_lan_ip()
    local_url = f"http://127.0.0.1:{args.port}"
    print("=" * 68)
    print("  ROBOT3T WEB CONTROL SERVER (HTTP REST + UDP REALTIME BRIDGE)")
    print("=" * 68)
    print(f"  Web Studio (máy này) : {local_url}")
    print(f"  Web Studio (mạng LAN): http://{lan_ip}:{args.port}")
    print(f"  UDP gửi lệnh Unity   : {args.unity_host}:{args.unity_cmd_port}")
    print(f"  UDP nhận Telemetry   : 0.0.0.0:{args.telemetry_port}")
    print("=" * 68)
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Đang tắt Robot3T Web Server...")
    finally:
        httpd.server_close()
        backend.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
