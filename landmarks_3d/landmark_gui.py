"""PyQt5 review/editor for the 12 pants landmarks and organized 3D cloud."""

from __future__ import annotations

import argparse
import csv
import copy
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from extractor import PantsLandmarks3D
from size_classifier import RelativeSizeClassifier
from spray_planner_gui import SprayPlannerDialog


COLORS_BGR = {
    "waist": (255, 220, 0),
    "crotch": (40, 80, 255),
    "left": (80, 255, 80),
    "right": (0, 180, 255),
}


def sample_number(path):
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else 10**9


class ImageCanvas(QtWidgets.QLabel):
    landmarkSelected = QtCore.pyqtSignal(str)
    landmarkMoved = QtCore.pyqtSignal(str, int, int)

    def __init__(self):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(700, 520)
        self.setStyleSheet("background:#1F2937; border:1px solid #D0D7E2; border-radius:6px;")
        self.source_image = None
        self.landmarks = {}
        self.drag_name = None
        self.display_rect = QtCore.QRect()

    def set_frame(self, image_bgr, landmarks):
        self.source_image = image_bgr
        self.landmarks = landmarks or {}
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimage = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        pixmap = QtGui.QPixmap.fromImage(qimage)
        scaled = pixmap.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                               QtCore.Qt.SmoothTransformation)
        self.setPixmap(scaled)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self.display_rect = QtCore.QRect(x, y, scaled.width(), scaled.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.source_image is not None:
            self.set_frame(self.source_image, self.landmarks)

    def _source_position(self, event):
        if self.source_image is None or not self.display_rect.contains(event.pos()):
            return None
        h, w = self.source_image.shape[:2]
        u = (event.x() - self.display_rect.x()) * w / self.display_rect.width()
        v = (event.y() - self.display_rect.y()) * h / self.display_rect.height()
        return int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))

    def mousePressEvent(self, event):
        uv = self._source_position(event)
        if uv is None or not self.landmarks:
            return
        nearest = min(
            self.landmarks,
            key=lambda name: (self.landmarks[name]["pixel_u"] - uv[0]) ** 2
            + (self.landmarks[name]["pixel_v"] - uv[1]) ** 2,
        )
        distance = np.hypot(
            self.landmarks[nearest]["pixel_u"] - uv[0],
            self.landmarks[nearest]["pixel_v"] - uv[1],
        )
        if distance <= 45:
            self.drag_name = nearest
            self.landmarkSelected.emit(nearest)

    def mouseMoveEvent(self, event):
        if self.drag_name is None:
            return
        uv = self._source_position(event)
        if uv is not None:
            self.landmarkMoved.emit(self.drag_name, uv[0], uv[1])

    def mouseReleaseEvent(self, event):
        self.drag_name = None


class LandmarkWindow(QtWidgets.QMainWindow):
    def __init__(self, ply_dir, output_dir, initial_sample=None, queue_path=None):
        super().__init__()
        self.ply_dir = Path(ply_dir)
        self.output_dir = Path(output_dir)
        self.project_root = Path(__file__).resolve().parents[1]
        self.zivid_live_dir = self.project_root / "output_spray_plans/zivid_live"
        self.yolo_weights = self.project_root / "landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/weights/best.pt"
        self._yolo_model = None
        self._yolo_device = None
        self.extractor = PantsLandmarks3D()
        self.xyz = self.bgr = self.mask = self.height_map = self.plane = None
        self.landmarks = {}
        self.original_landmarks = {}
        self.current_ply = None
        self.selected_name = None
        self.loaded_from_saved_file = False
        self.review_status = None
        self.annotation_source = None
        self.dirty = False
        self.size_model = RelativeSizeClassifier.fit(
            self.output_dir.rglob("*_landmarks_3d.json")
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "size_calibration.json").write_text(
            json.dumps(self.size_model.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.size_result = None
        self.spray_dialog = None
        self._build_ui()
        self._load_file_list(initial_sample, queue_path)

    def _build_ui(self):
        self.setWindowTitle("Robot3T - Hiệu chỉnh 12 mốc giải phẫu 2D/3D (P3)")
        self.resize(1540, 920)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        toolbar = QtWidgets.QHBoxLayout()
        self.previous_button = QtWidgets.QPushButton("Mẫu trước")
        self.next_button = QtWidgets.QPushButton("Mẫu sau")
        self.sample_combo = QtWidgets.QComboBox()
        self.sample_combo.setMinimumWidth(240)
        self.zivid_capture_button = QtWidgets.QPushButton("Chụp Zivid + AI 12 mốc")
        self.zivid_capture_button.setStyleSheet(
            "background:#EA580C; color:#FFFFFF; border:none; font-weight:700; padding:8px 12px; border-radius:5px;"
        )
        self.zivid_latest_button = QtWidgets.QPushButton("Nạp ảnh Zivid mới chụp")
        self.zivid_latest_button.setStyleSheet(
            "background:#0F2C59; color:#FFFFFF; border:none; font-weight:700; padding:8px 12px; border-radius:5px;"
        )
        self.mask_checkbox = QtWidgets.QCheckBox("Hiện mask vải 3D")
        self.mask_checkbox.setChecked(True)
        self.skeleton_checkbox = QtWidgets.QCheckBox("Hiện khung xương")
        self.skeleton_checkbox.setChecked(True)
        fit_button = QtWidgets.QPushButton("Fit 100%")
        toolbar.addWidget(self.previous_button)
        toolbar.addWidget(QtWidgets.QLabel("Chọn mẫu phối:"))
        toolbar.addWidget(self.sample_combo, 1)
        toolbar.addWidget(self.next_button)
        toolbar.addWidget(self.zivid_capture_button)
        toolbar.addWidget(self.zivid_latest_button)
        toolbar.addSpacing(10)
        toolbar.addWidget(self.mask_checkbox)
        toolbar.addWidget(self.skeleton_checkbox)
        toolbar.addWidget(fit_button)
        root.addLayout(toolbar)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.canvas = ImageCanvas()
        splitter.addWidget(self.canvas)
        right = self._build_right_panel()
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Chọn một mẫu PLY để bắt đầu.")

        self.sample_combo.currentIndexChanged.connect(self.load_selected_sample)
        self.previous_button.clicked.connect(lambda: self._step_sample(-1))
        self.next_button.clicked.connect(lambda: self._step_sample(1))
        self.zivid_capture_button.clicked.connect(self.capture_zivid_live_now)
        self.zivid_latest_button.clicked.connect(self.load_latest_zivid_capture)
        self.mask_checkbox.toggled.connect(self.render)
        self.skeleton_checkbox.toggled.connect(self.render)
        fit_button.clicked.connect(self.render)
        self.canvas.landmarkSelected.connect(self.select_landmark)
        self.canvas.landmarkMoved.connect(self.move_landmark)

        self.setStyleSheet("""
            QMainWindow, QWidget { background:#F4F6F9; color:#111827; font-family:'Segoe UI'; font-size:13px; }
            QPushButton {
                background:#E6EBF1; color:#111827; border:1px solid #C5CEDB;
                padding:8px 10px; border-radius:5px; font-weight:600;
            }
            QPushButton:hover { background:#D8E1EC; border-color:#0F2C59; }
            QComboBox, QListWidget, QLabel#card {
                background:#FFFFFF; color:#111827; border:1px solid #D0D7E2;
                padding:6px; border-radius:4px;
            }
            QComboBox QAbstractItemView {
                background:#FFFFFF; color:#111827;
                selection-background-color:#0F2C59; selection-color:#FFFFFF;
            }
            QGroupBox {
                background:#FFFFFF; border:1px solid #D0D7E2; border-radius:6px;
                margin-top:12px; padding:14px 10px 10px 10px;
                font-weight:700; color:#0F2C59;
            }
            QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 6px; background:#F4F6F9; }
            QListWidget::item:selected { background:#0F2C59; color:#FFFFFF; }
            QStatusBar { background:#0F2C59; color:#FFFFFF; font-weight:600; padding:4px; }
            QCheckBox { color:#111827; font-weight:600; }
        """)

    def _build_right_panel(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(6, 0, 0, 0)

        info_group = QtWidgets.QGroupBox("THÔNG TIN MẪU 3D")
        info_layout = QtWidgets.QVBoxLayout(info_group)
        self.sample_info = QtWidgets.QLabel("Chưa nạp mẫu")
        self.sample_info.setObjectName("card")
        self.sample_info.setWordWrap(True)
        info_layout.addWidget(self.sample_info)
        layout.addWidget(info_group)

        list_group = QtWidgets.QGroupBox("DANH SÁCH 12 MỐC GIẢI PHẪU (CHỌN ĐỂ XEM)")
        list_layout = QtWidgets.QVBoxLayout(list_group)
        self.landmark_list = QtWidgets.QListWidget()
        self.landmark_list.setMinimumHeight(300)
        self.landmark_list.currentRowChanged.connect(self._list_selection_changed)
        list_layout.addWidget(self.landmark_list)
        layout.addWidget(list_group, 1)

        selected_group = QtWidgets.QGroupBox("MỐC ĐANG CHỌN")
        selected_layout = QtWidgets.QVBoxLayout(selected_group)
        self.selected_info = QtWidgets.QLabel("Chưa chọn mốc")
        self.selected_info.setObjectName("card")
        self.selected_info.setWordWrap(True)
        selected_layout.addWidget(self.selected_info)
        layout.addWidget(selected_group)

        size_group = QtWidgets.QGroupBox("KÍCH THƯỚC & THIẾT KẾ VÙNG PHUN")
        size_layout = QtWidgets.QVBoxLayout(size_group)
        self.size_info = QtWidgets.QLabel("Chưa tính kích thước")
        self.size_info.setObjectName("card")
        self.size_info.setWordWrap(True)
        planner_button = QtWidgets.QPushButton("MỞ BẢNG VẼ VÙNG PHUN / VÙNG CẤM")
        planner_button.setStyleSheet(
            "background:#EA580C; color:#FFFFFF; border:none; font-weight:700; padding:11px; border-radius:6px;"
        )
        planner_button.clicked.connect(self.open_spray_planner)
        size_layout.addWidget(self.size_info)
        size_layout.addWidget(planner_button)
        layout.addWidget(size_group)

        tools_group = QtWidgets.QGroupBox("CÔNG CỤ AI & HÌNH HỌC TỰ ĐỘNG")
        tools_layout = QtWidgets.QVBoxLayout(tools_group)
        auto_button = QtWidgets.QPushButton("Tự nhận diện 12 mốc bằng AI YOLO-Pose")
        reset_button = QtWidgets.QPushButton("Đặt lại mốc ban đầu (Reset)")
        auto_button.clicked.connect(self.recalculate_landmarks)
        reset_button.clicked.connect(self.reset_landmarks)
        tools_layout.addWidget(auto_button)
        tools_layout.addWidget(reset_button)
        layout.addWidget(tools_group)

        save_group = QtWidgets.QGroupBox("LƯU KẾT QUẢ HIỆU CHỈNH")
        save_layout = QtWidgets.QVBoxLayout(save_group)
        save_button = QtWidgets.QPushButton("LƯU NHÃN (JSON, YOLO-POSE, OVERLAY)")
        save_button.setStyleSheet(
            "background:#0F2C59; color:#FFFFFF; border:none; font-weight:700; padding:12px; border-radius:6px;"
        )
        save_button.clicked.connect(self.save_results)
        self.save_state = QtWidgets.QLabel("Trạng thái: Chưa lưu")
        self.save_state.setAlignment(QtCore.Qt.AlignCenter)
        save_layout.addWidget(save_button)
        save_layout.addWidget(self.save_state)
        layout.addWidget(save_group)
        return panel

    def _zivid_live_files(self):
        if not self.zivid_live_dir.is_dir():
            return []
        return sorted(
            self.zivid_live_dir.glob("*.ply"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    def _load_file_list(self, initial_sample, queue_path=None):
        split_by_stem = {}
        if queue_path:
            with Path(queue_path).open(newline="", encoding="utf-8-sig") as stream:
                queue_rows = list(csv.DictReader(stream))
            files = []
            for row in queue_rows:
                path = self.ply_dir / f"{row['sample']}.ply"
                if path.is_file():
                    files.append(path)
                    split_by_stem[path.stem] = row.get("split", "")
        else:
            files = sorted(self.ply_dir.glob("*.ply"), key=sample_number)

        live_files = self._zivid_live_files()
        seen = {str(p.resolve()).lower() for p in files}
        for lp in live_files:
            if str(lp.resolve()).lower() not in seen:
                files.append(lp)
                split_by_stem[lp.stem] = "Zivid Live"

        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        for path in files:
            split = split_by_stem.get(path.stem)
            label = f"{path.stem} [{split}]" if split else path.stem
            self.sample_combo.addItem(label, str(path))
        self.sample_combo.blockSignals(False)
        if not files:
            self.status.showMessage(f"Không tìm thấy file .ply trong {self.ply_dir}")
            return
        index = 0
        if initial_sample is not None:
            needle = str(initial_sample)
            for i, path in enumerate(files):
                if path.stem.endswith(needle) or path.stem == needle:
                    index = i
                    break
        self.sample_combo.setCurrentIndex(index)
        self.load_selected_sample()

    def _predict_landmarks_yolo_ai(self):
        """Run trained YOLO-Pose AI + contour refinement on the loaded PLY (cached on GPU/CPU)."""
        if not self.yolo_weights.is_file():
            return None, None
        try:
            import torch
            from ultralytics import YOLO
            from predict_pose_3d import predict_landmarks

            if self._yolo_model is None:
                self._yolo_device = "0" if torch.cuda.is_available() else "cpu"
                self._yolo_model = YOLO(str(self.yolo_weights))
            landmarks, meta = predict_landmarks(
                self._yolo_model,
                self.extractor,
                self.xyz,
                self.bgr,
                self.mask,
                self.plane,
                conf=0.05,
                device=self._yolo_device,
                refine_contour=True,
            )
            return landmarks, meta
        except Exception:
            return None, None

    def capture_zivid_live_now(self):
        """Capture directly from physical Zivid 2 M70, load PLY, and auto-detect 12 landmarks via YOLO-Pose."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.status.showMessage("Đang kết nối camera Zivid 2 M70 để chụp HDR...")
        QtWidgets.QApplication.processEvents()
        try:
            if str(self.project_root) not in sys.path:
                sys.path.insert(0, str(self.project_root))
            from robot_pipeline.zivid_capture_bridge import capture_from_real_zivid

            self.zivid_live_dir.mkdir(parents=True, exist_ok=True)
            res = capture_from_real_zivid(self.zivid_live_dir, denim_hdr=True)
            manifest_path = self.zivid_live_dir / "latest_zivid_capture.json"
            res["schema"] = "robot3t-zivid-capture-v1"
            res["created_at"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.load_latest_zivid_capture()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "Không chụp được từ Zivid",
                f"Lỗi kết nối camera Zivid:\n{exc}\n\n"
                "Kiểm tra: đã đóng Zivid Studio (hoặc Disconnect camera) và camera đang kết nối đúng IP 192.168.137.5.",
            )
            self.status.showMessage(f"Lỗi chụp Zivid: {exc}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def load_latest_zivid_capture(self):
        live_files = self._zivid_live_files()
        if not live_files:
            QtWidgets.QMessageBox.information(
                self,
                "Chưa có ảnh Zivid mới chụp",
                f"Chưa tìm thấy file .ply nào trong:\n{self.zivid_live_dir}\n\n"
                "Hãy bấm 'Chỉ Chụp PLY' hoặc 'Chụp Zivid Thật + Tự Phun' trong Unity trước!",
            )
            return
        latest = live_files[0]
        existing = {
            Path(self.sample_combo.itemData(i)).resolve(): i
            for i in range(self.sample_combo.count())
            if self.sample_combo.itemData(i)
        }
        self.sample_combo.blockSignals(True)
        for lp in reversed(live_files):
            rp = lp.resolve()
            if rp not in existing:
                self.sample_combo.addItem(f"{lp.stem} [Zivid Live]", str(lp))
                existing[rp] = self.sample_combo.count() - 1
        target_idx = existing[latest.resolve()]
        self.sample_combo.setCurrentIndex(target_idx)
        self.sample_combo.blockSignals(False)
        self.load_selected_sample()
        self.status.showMessage(f"Đã nạp ảnh Zivid mới chụp nhất: {latest.name}")

    def _step_sample(self, direction):
        count = self.sample_combo.count()
        if count:
            self.sample_combo.setCurrentIndex((self.sample_combo.currentIndex() + direction) % count)

    def load_selected_sample(self):
        data = self.sample_combo.currentData()
        if not data:
            return
        self.current_ply = Path(data)
        self.status.showMessage(f"Đang phân tích {self.current_ply.name}...")
        QtWidgets.QApplication.processEvents()
        try:
            self.xyz, self.bgr, _ = self.extractor.detector.load_ply(str(self.current_ply))
            self.plane = self.extractor.detector.fit_dominant_plane(self.xyz)
            self.mask, self.height_map = self.extractor.detector.segment_pants(
                self.xyz, self.bgr, self.plane
            )
            saved_path = self._saved_json_path()
            yolo_meta = None
            if saved_path.is_file():
                self.landmarks = self._read_saved_landmarks(saved_path)
                self.loaded_from_saved_file = True
            else:
                self.status.showMessage(f"Đang nhận diện 12 mốc bằng AI YOLO-Pose trên {self.current_ply.name}...")
                QtWidgets.QApplication.processEvents()
                ai_lm, yolo_meta = self._predict_landmarks_yolo_ai()
                if ai_lm:
                    self.landmarks = ai_lm
                    self.annotation_source = "yolo_pose_ai_auto"
                else:
                    self.landmarks = self.extractor.extract_landmarks(
                        self.xyz, self.bgr, self.mask, self.height_map, self.plane
                    )
                    self.annotation_source = "geometry_auto"
                self.loaded_from_saved_file = False
                self.review_status = None
            if not self.landmarks:
                raise RuntimeError("Không trích xuất được 12 mốc")
            self.original_landmarks = copy.deepcopy(self.landmarks)
            self.dirty = False
            self._populate_landmark_list()
            self._update_sample_info()
            self._update_size_info()
            self.selected_name = "waist_center"
            self.select_landmark(self.selected_name)
            if self.loaded_from_saved_file:
                if self.review_status == "needs_review":
                    self.save_state.setText(
                        "NHÃN AI CHƯA DUYỆT — KÉO SỬA RỒI BẤM LƯU"
                    )
                    self.save_state.setStyleSheet(
                        "background:#FFF7ED; color:#C2410C; border:1px solid #FDBA74; border-radius:4px; padding:8px; font-weight:700;"
                    )
                    self.status.showMessage(
                        f"Đã nạp nhãn AI cần duyệt: {saved_path}"
                    )
                else:
                    self.save_state.setText("Trạng thái: ĐÃ NẠP NHÃN ĐÃ DUYỆT")
                    self.save_state.setStyleSheet("")
                    self.status.showMessage(
                        f"Đã nạp lại nhãn đã duyệt: {saved_path}"
                    )
            elif yolo_meta is not None:
                conf_pct = float(yolo_meta.get("box_confidence", 0.0)) * 100.0
                self.save_state.setText(f"AI YOLO-Pose ({conf_pct:.1f}%) — Sẵn sàng vẽ / lưu")
                self.save_state.setStyleSheet(
                    "background:#EFF6FF; color:#0F2C59; border:1px solid #93C5FD; border-radius:4px; padding:8px; font-weight:700;"
                )
                self.status.showMessage(
                    f"Đã tự nhận diện 12 mốc bằng AI YOLO-Pose ({conf_pct:.1f}%) trên {self.current_ply.name}"
                )
            else:
                self.save_state.setText("Trạng thái: Đã tính tự động, chưa lưu")
                self.save_state.setStyleSheet("")
                self.status.showMessage(
                    f"Đã nạp {self.current_ply.stem}. Kéo trực tiếp điểm mốc để hiệu chỉnh."
                )
            self.render()
        except Exception as exc:
            self.status.showMessage(f"Lỗi: {exc}")
            QtWidgets.QMessageBox.critical(self, "Không nạp được mẫu", str(exc))

    def _saved_json_path(self):
        sample_dir = self.output_dir / self.current_ply.stem
        return sample_dir / f"{self.current_ply.stem}_landmarks_3d.json"

    def _read_saved_landmarks(self, json_path):
        """Load and validate user-edited landmarks instead of recalculating them."""
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.review_status = payload.get("review_status", "human_reviewed")
        self.annotation_source = payload.get("annotation_source", "legacy_human_label")
        landmarks = payload.get("landmarks")
        if not isinstance(landmarks, dict):
            raise ValueError(f"File nhãn không có trường landmarks: {json_path}")
        missing = [name for name in self.extractor.LANDMARK_NAMES if name not in landmarks]
        if missing:
            raise ValueError(f"File nhãn thiếu mốc {missing}: {json_path}")

        h, w = self.bgr.shape[:2]
        cleaned = {}
        for name in self.extractor.LANDMARK_NAMES:
            item = landmarks[name]
            u, v = int(item["pixel_u"]), int(item["pixel_v"])
            if not (0 <= u < w and 0 <= v < h):
                raise ValueError(f"Mốc {name} nằm ngoài ảnh trong {json_path}")
            cleaned[name] = {
                "pixel_u": u,
                "pixel_v": v,
                "coord_3d_mm": [float(value) for value in item["coord_3d_mm"]],
                "height_above_table_mm": float(item["height_above_table_mm"]),
                "normal_vector": [float(value) for value in item["normal_vector"]],
            }
        return cleaned

    def _update_sample_info(self):
        a, b, c = self.plane["a"], self.plane["b"], self.plane["c"]
        h, w = self.bgr.shape[:2]
        count = self.sample_combo.count()
        self.sample_info.setText(
            f"Mẫu: {self.current_ply.stem} ({self.sample_combo.currentIndex()+1}/{count})\n"
            f"Độ phân giải: {w} × {h}\n"
            f"Mặt phẳng bàn: Z = {a:.4f}X + {b:.4f}Y + {c:.1f}\n"
            f"Ngưỡng độ cao: {self.extractor.detector.height_threshold_mm:.1f} mm"
        )

    def _populate_landmark_list(self):
        self.landmark_list.blockSignals(True)
        self.landmark_list.clear()
        for name in self.extractor.LANDMARK_NAMES:
            data = self.landmarks[name]
            self.landmark_list.addItem(
                f"• {name:<18} ({data['pixel_u']:4d}, {data['pixel_v']:4d}) "
                f"| H={data['height_above_table_mm']:.1f} mm"
            )
        self.landmark_list.blockSignals(False)

    def _list_selection_changed(self, row):
        if 0 <= row < len(self.extractor.LANDMARK_NAMES):
            self.select_landmark(self.extractor.LANDMARK_NAMES[row])

    def select_landmark(self, name):
        if name not in self.landmarks:
            return
        self.selected_name = name
        row = self.extractor.LANDMARK_NAMES.index(name)
        self.landmark_list.blockSignals(True)
        self.landmark_list.setCurrentRow(row)
        self.landmark_list.blockSignals(False)
        data = self.landmarks[name]
        xyz = data["coord_3d_mm"]
        normal = data["normal_vector"]
        self.selected_info.setText(
            f"MỐC ĐANG CHỌN: {name}\n"
            f"• Tọa độ Pixel: (U={data['pixel_u']}, V={data['pixel_v']})\n"
            f"• Tọa độ 3D: [{xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}] mm\n"
            f"• Độ cao nổi: {data['height_above_table_mm']:.2f} mm\n"
            f"• Pháp tuyến n: [{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]"
        )
        self.render()

    def move_landmark(self, name, u, v):
        if self.mask[v, u] == 0:
            return
        point_3d = self.extractor.get_valid_3d_point(self.xyz, u, v)
        normal = self.extractor.estimate_normal(self.xyz, u, v)
        z_table = self.plane["a"] * point_3d[0] + self.plane["b"] * point_3d[1] + self.plane["c"]
        self.landmarks[name] = {
            "pixel_u": int(u),
            "pixel_v": int(v),
            "coord_3d_mm": [float(round(value, 2)) for value in point_3d],
            "height_above_table_mm": float(round(z_table - point_3d[2], 2)),
            "normal_vector": [float(value) for value in normal],
        }
        self._populate_landmark_list()
        self.select_landmark(name)
        self._update_size_info()
        self.dirty = True
        self.save_state.setText("Trạng thái: Đã chỉnh sửa, chưa lưu")

    def recalculate_landmarks(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.status.showMessage("Đang chạy AI YOLO-Pose nhận diện 12 mốc...")
        QtWidgets.QApplication.processEvents()
        try:
            result, meta = self._predict_landmarks_yolo_ai()
            used_ai = result is not None
            if not result:
                result = self.extractor.extract_landmarks(
                    self.xyz, self.bgr, self.mask, self.height_map, self.plane
                )
            if result:
                self.landmarks = result
                self._populate_landmark_list()
                self._update_size_info()
                self.select_landmark("waist_center")
                self.dirty = True
                if used_ai:
                    conf_pct = float(meta.get("box_confidence", 0.0)) * 100.0
                    self.annotation_source = "yolo_pose_ai_auto"
                    self.save_state.setText(f"AI YOLO-Pose ({conf_pct:.1f}%), chưa lưu")
                    self.status.showMessage(f"Đã nhận diện lại 12 mốc bằng AI YOLO-Pose ({conf_pct:.1f}%)")
                else:
                    self.annotation_source = "geometry_auto"
                    self.save_state.setText("Trạng thái: Đã tính hình học tự động, chưa lưu")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def reset_landmarks(self):
        self.landmarks = copy.deepcopy(self.original_landmarks)
        self._populate_landmark_list()
        self._update_size_info()
        self.select_landmark(self.selected_name or "waist_center")
        self.dirty = False
        if self.loaded_from_saved_file:
            if self.review_status == "needs_review":
                self.save_state.setText(
                    "NHÃN AI CHƯA DUYỆT — KÉO SỬA RỒI BẤM LƯU"
                )
            else:
                self.save_state.setText("Trạng thái: Đã reset về NHÃN ĐÃ DUYỆT")
        else:
            self.save_state.setText("Trạng thái: Đã reset về mốc tự động ban đầu")

    def _render_editable_overlay(self):
        overlay = self.bgr.copy()
        if self.mask_checkbox.isChecked():
            tint = np.zeros_like(overlay)
            tint[self.mask > 0] = (255, 90, 20)
            overlay = cv2.addWeighted(overlay, 0.82, tint, 0.22, 0)
            contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
        if self.skeleton_checkbox.isChecked():
            for first, second in self.extractor.SKELETON_EDGES:
                p1 = (self.landmarks[first]["pixel_u"], self.landmarks[first]["pixel_v"])
                p2 = (self.landmarks[second]["pixel_u"], self.landmarks[second]["pixel_v"])
                cv2.line(overlay, p1, p2, (255, 255, 0), 3, cv2.LINE_AA)
        for name, data in self.landmarks.items():
            if name == "crotch":
                color = COLORS_BGR["crotch"]
            elif "waist" in name:
                color = COLORS_BGR["waist"]
            elif "left" in name:
                color = COLORS_BGR["left"]
            else:
                color = COLORS_BGR["right"]
            radius = 11 if name == self.selected_name else 8
            point = (data["pixel_u"], data["pixel_v"])
            cv2.circle(overlay, point, radius + 3, (10, 10, 10), -1, cv2.LINE_AA)
            cv2.circle(overlay, point, radius, color, -1, cv2.LINE_AA)
            cv2.putText(overlay, name, (point[0] + 12, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, name, (point[0] + 12, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        return overlay

    def render(self):
        if self.bgr is not None and self.landmarks:
            self.canvas.set_frame(self._render_editable_overlay(), self.landmarks)

    def _update_size_info(self):
        if not self.landmarks:
            return
        self.size_result = self.size_model.classify(self.landmarks)
        measurements = self.size_result["measurements"]
        thresholds = self.size_result["calibration"]["decision_thresholds"]
        self.size_info.setText(
            f"Size tương đối: {self.size_result['size']}  |  "
            f"score={self.size_result['relative_size_score']:.3f}\n"
            f"Rộng cạp: {measurements['waist_width_mm']:.1f} mm  |  "
            f"Dài ống TB: {measurements['mean_leg_length_mm']:.1f} mm\n"
            f"Ngưỡng M/L={thresholds[0]:.3f}; L/XL={thresholds[1]:.3f}\n"
            f"Hiệu chuẩn từ {self.size_model.sample_count} mẫu đã duyệt (phân nhóm tương đối)."
        )

    def open_spray_planner(self):
        if self.bgr is None or not self.landmarks:
            return
        self._update_size_info()
        project_root = Path(__file__).resolve().parents[1]
        self.spray_dialog = SprayPlannerDialog(
            self, self.current_ply.stem, self.current_ply, self.bgr, self.mask, self.xyz,
            copy.deepcopy(self.landmarks), self.extractor, copy.deepcopy(self.size_result),
            project_root / "output_spray_plans", project_root,
        )
        self.spray_dialog.show()

    def save_results(self):
        if not self.landmarks:
            return
        sample_dir = self.output_dir / self.current_ply.stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "robot3t-pants-landmarks-p3-v1",
            "source_ply": str(self.current_ply.resolve()),
            "annotation_source": "human_review_gui",
            "previous_annotation_source": self.annotation_source,
            "review_status": "human_reviewed",
            "review_required": False,
            "reviewed_utc": datetime.now(timezone.utc).isoformat(),
            "plane_equation": {
                "a": float(self.plane["a"]), "b": float(self.plane["b"]),
                "c": float(self.plane["c"]),
                "normal": [float(value) for value in self.plane["normal"]],
            },
            "landmarks_count": len(self.landmarks),
            "landmark_order": self.extractor.LANDMARK_NAMES,
            "landmarks": self.landmarks,
            "skeleton_edges": self.extractor.SKELETON_EDGES,
        }
        json_path = sample_dir / f"{self.current_ply.stem}_landmarks_3d.json"
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        pose_path = sample_dir / f"{self.current_ply.stem}_yolo_pose.txt"
        h, w = self.bgr.shape[:2]
        self.extractor.export_yolo_pose_label(self.landmarks, str(pose_path), w, h)
        overlay_path = sample_dir / f"{self.current_ply.stem}_landmarks_overlay.png"
        cv2.imwrite(str(overlay_path), self._render_editable_overlay())
        self.original_landmarks = copy.deepcopy(self.landmarks)
        self.loaded_from_saved_file = True
        self.review_status = "human_reviewed"
        self.annotation_source = "human_review_gui"
        self.dirty = False
        self.save_state.setText("Trạng thái: Đã đồng bộ JSON + YOLO + overlay")
        self.save_state.setStyleSheet("")
        self.status.showMessage(f"Đã lưu kết quả vào {sample_dir}")


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply-dir", type=Path, default=Path(r"D:\INTERN\Robot3T\dataset\_3D"))
    parser.add_argument("--output", type=Path, default=project_root / "output_landmarks/gui_labels")
    parser.add_argument("--sample", help="Mã mẫu mở ban đầu, ví dụ 114")
    parser.add_argument("--queue", type=Path,
                        help="Optional review_queue.csv; preserves its priority order")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Load one sample, save a GUI screenshot, then exit")
    parser.add_argument("--planner-smoke-test", action="store_true",
                        help="Open the drawing board, save a screenshot, then exit")
    args = parser.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    window = LandmarkWindow(args.ply_dir, args.output, args.sample, args.queue)
    window.show()
    if args.smoke_test or args.planner_smoke_test:
        app.processEvents()
        args.output.mkdir(parents=True, exist_ok=True)
        if args.planner_smoke_test:
            window.open_spray_planner()
            app.processEvents()
            screenshot = args.output / "spray_planner_gui_smoke_test.png"
            window.spray_dialog.grab().save(str(screenshot))
            print(f"relative_size={window.size_result['size']}")
        else:
            screenshot = args.output / "landmark_gui_smoke_test.png"
            window.grab().save(str(screenshot))
        print(f"loaded_saved={window.loaded_from_saved_file}")
        print(str(screenshot.resolve()))
        return 0
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
