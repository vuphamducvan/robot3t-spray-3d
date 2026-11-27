"""PyQt5 drawing board for spray paths and no-spray zones."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

try:
    from .spray_planner import (
        apply_camera_standoff_to_path,
        apply_method_to_garment,
        build_drawn_spray_path,
        export_drawn_plan,
        load_drawn_template,
        path_bundle_to_2d_strokes,
        save_drawn_template,
    )
    from .spray_unity_export import export_unity_trace
except ImportError:
    from spray_planner import (
        apply_camera_standoff_to_path,
        apply_method_to_garment,
        build_drawn_spray_path,
        export_drawn_plan,
        load_drawn_template,
        path_bundle_to_2d_strokes,
        save_drawn_template,
    )
    from spray_unity_export import export_unity_trace


class DrawingCanvas(QtWidgets.QLabel):
    changed = QtCore.pyqtSignal()
    cursorMoved = QtCore.pyqtSignal(int, int)

    def __init__(self, image_shape):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(850, 620)
        self.setMouseTracking(True)
        self.setStyleSheet("background:#10141b; border:1px solid #465060;")
        self.image_shape = tuple(image_shape[:2])
        self.display_rect = QtCore.QRect()
        self.overlay_image = None
        self.mode = "spray"
        self.brush_radius = 35
        self.strokes = []
        self.forbidden_mask = np.zeros(self.image_shape, dtype=np.uint8)
        self._active_stroke = None
        self._last_uv = None
        self._history = []

    def set_overlay(self, image_bgr):
        self.overlay_image = image_bgr
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        pixmap = QtGui.QPixmap.fromImage(image).scaled(
            self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.setPixmap(pixmap)
        self.display_rect = QtCore.QRect(
            (self.width() - pixmap.width()) // 2,
            (self.height() - pixmap.height()) // 2,
            pixmap.width(), pixmap.height(),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.overlay_image is not None:
            self.set_overlay(self.overlay_image)

    def _uv(self, position):
        if not self.display_rect.contains(position):
            return None
        h, w = self.image_shape
        u = (position.x() - self.display_rect.x()) * w / self.display_rect.width()
        v = (position.y() - self.display_rect.y()) * h / self.display_rect.height()
        return int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return
        uv = self._uv(event.pos())
        if uv is None:
            return
        if self.mode == "spray":
            self._active_stroke = [uv]
            self.strokes.append(self._active_stroke)
            self._history.append(("stroke", None))
        else:
            self._history.append(("forbidden", self.forbidden_mask.copy()))
            value = 0 if self.mode == "erase" else 255
            cv2.circle(self.forbidden_mask, uv, self.brush_radius, value, -1)
        self._last_uv = uv
        self.changed.emit()

    def mouseMoveEvent(self, event):
        uv = self._uv(event.pos())
        if uv is None:
            return
        self.cursorMoved.emit(*uv)
        if not (event.buttons() & QtCore.Qt.LeftButton) or self._last_uv is None:
            return
        if self.mode == "spray" and self._active_stroke is not None:
            if np.hypot(uv[0] - self._last_uv[0], uv[1] - self._last_uv[1]) >= 2:
                self._active_stroke.append(uv)
        else:
            value = 0 if self.mode == "erase" else 255
            cv2.line(self.forbidden_mask, self._last_uv, uv, value,
                     max(1, 2 * self.brush_radius), cv2.LINE_AA)
        self._last_uv = uv
        self.changed.emit()

    def mouseReleaseEvent(self, event):
        if self._active_stroke is not None and len(self._active_stroke) < 2:
            self.strokes.pop()
            if self._history:
                self._history.pop()
        self._active_stroke = None
        self._last_uv = None
        self.changed.emit()

    def undo(self):
        if not self._history:
            return
        kind, snapshot = self._history.pop()
        if kind == "stroke" and self.strokes:
            self.strokes.pop()
        elif kind == "all_strokes" and snapshot is not None:
            self.strokes = snapshot
        elif kind == "forbidden" and snapshot is not None:
            self.forbidden_mask = snapshot
        self.changed.emit()

    def clear_strokes(self):
        if self.strokes:
            old = copy.deepcopy(self.strokes)
            self._history.append(("all_strokes", old))
            self.strokes.clear()
            self.changed.emit()

    def clear_forbidden(self):
        self._history.append(("forbidden", self.forbidden_mask.copy()))
        self.forbidden_mask.fill(0)
        self.changed.emit()


class SprayPlannerDialog(QtWidgets.QDialog):
    def __init__(self, parent, sample_name, source_ply, image_bgr, garment_mask, xyz,
                 landmarks, extractor, size_result, output_root, project_root):
        super().__init__(parent)
        self.sample_name = sample_name
        self.source_ply = Path(source_ply).resolve()
        self.image_bgr = image_bgr
        self.garment_mask = garment_mask
        self.xyz = xyz
        self.landmarks = landmarks
        self.extractor = extractor
        self.size_result = size_result
        self.output_root = Path(output_root)
        self.project_root = Path(project_root)
        self.template_file = self.output_root / "saved_drawn_template.json"
        self.last_export = None
        self.last_generated_path = None
        self.setWindowTitle(f"Robot3T - Vẽ vùng phun / chuyển mẫu P1-P3-P4 - {sample_name}")
        self.resize(1520, 920)
        self._build_ui()
        self._refresh_template_label()
        self.render()

    def _build_ui(self):
        root = QtWidgets.QHBoxLayout(self)
        self.canvas = DrawingCanvas(self.image_bgr.shape)
        self.canvas.changed.connect(self.render)
        self.canvas.cursorMoved.connect(
            lambda u, v: self.cursor_label.setText(f"Con trỏ: U={u}, V={v}")
        )
        root.addWidget(self.canvas, 1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(420)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        side = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(side)
        layout.setSpacing(8)

        size_group = QtWidgets.QGroupBox("PHÂN LOẠI KÍCH THƯỚC TỪ 12 MỐC 3D")
        size_layout = QtWidgets.QVBoxLayout(size_group)
        m = self.size_result["measurements"]
        self.size_label = QtWidgets.QLabel(
            f"Kích thước tương đối: {self.size_result['size']}  |  Điểm: {self.size_result['relative_size_score']:.3f}\n"
            f"Rộng cạp: {m['waist_width_mm']:.1f} mm  |  Dài ống TB: {m['mean_leg_length_mm']:.1f} mm\n"
            f"Gấu trái/phải: {m['left_cuff_width_mm']:.1f} / {m['right_cuff_width_mm']:.1f} mm"
        )
        self.size_label.setWordWrap(True)
        size_layout.addWidget(self.size_label)
        layout.addWidget(size_group)

        draw_group = QtWidgets.QGroupBox("BẢNG VẼ BẰNG CHUỘT")
        draw_layout = QtWidgets.QVBoxLayout(draw_group)
        self.spray_radio = QtWidgets.QRadioButton("Vẽ đường phun (màu vàng)")
        self.forbidden_radio = QtWidgets.QRadioButton("Tô vùng CẤM phun (màu đỏ)")
        self.erase_radio = QtWidgets.QRadioButton("Tẩy vùng cấm")
        self.spray_radio.setChecked(True)
        for button, mode in ((self.spray_radio, "spray"),
                             (self.forbidden_radio, "forbidden"),
                             (self.erase_radio, "erase")):
            button.toggled.connect(lambda checked, value=mode: self._set_mode(value) if checked else None)
            draw_layout.addWidget(button)
        draw_layout.addWidget(QtWidgets.QLabel("Bán kính cọ vùng cấm (pixel)"))
        brush = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        brush.setRange(5, 100)
        brush.setValue(self.canvas.brush_radius)
        brush.valueChanged.connect(lambda value: setattr(self.canvas, "brush_radius", value))
        draw_layout.addWidget(brush)
        self.cursor_label = QtWidgets.QLabel("Con trỏ: U=—, V=—")
        draw_layout.addWidget(self.cursor_label)
        buttons = QtWidgets.QHBoxLayout()
        undo = QtWidgets.QPushButton("Hoàn tác")
        clear_path = QtWidgets.QPushButton("Xóa nét phun")
        clear_forbidden = QtWidgets.QPushButton("Xóa vùng cấm")
        undo.clicked.connect(self.canvas.undo)
        clear_path.clicked.connect(self.canvas.clear_strokes)
        clear_forbidden.clicked.connect(self.canvas.clear_forbidden)
        for button in (undo, clear_path, clear_forbidden):
            buttons.addWidget(button)
        draw_layout.addLayout(buttons)
        layout.addWidget(draw_group)

        method_group = QtWidgets.QGroupBox("MẪU CHUẨN & PHƯƠNG PHÁP (P1 / P3 / P4)")
        method_layout = QtWidgets.QVBoxLayout(method_group)
        save_tpl_btn = QtWidgets.QPushButton("LƯU NÉT VẼ LÀM MẪU CHUẨN (TEMPLATE)")
        save_tpl_btn.setStyleSheet(
            "background:#0F2C59; color:#FFFFFF; border:none; font-weight:700; padding:9px; border-radius:5px;"
        )
        save_tpl_btn.clicked.connect(self.save_current_as_template)
        method_layout.addWidget(save_tpl_btn)
        self.template_label = QtWidgets.QLabel("Mẫu chuẩn: Chưa lưu")
        self.template_label.setWordWrap(True)
        self.template_label.setStyleSheet("color:#0F2C59; font-weight:600; font-size:12px;")
        method_layout.addWidget(self.template_label)

        method_layout.addWidget(QtWidgets.QLabel("Chọn phương pháp tạo / chuyển quỹ đạo:"))
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItem("Vẽ tay trực tiếp (nét vàng hiện tại)", "MANUAL")
        self.method_combo.addItem("P1 — Zigzag 2.5D (vuông góc mặt sàn)", "P1")
        self.method_combo.addItem("P3 — 12 mốc + 6-DOF vuông góc mặt quần 3D", "P3")
        self.method_combo.addItem("P4 — ICP/TPS 3D + 6-DOF vuông góc mặt quần", "P4")
        self.method_combo.addItem("P3+P4 — Kết hợp + 6-DOF vuông góc mặt quần 3D", "P3_P4")
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        method_layout.addWidget(self.method_combo)

        self.preserve_shape = QtWidgets.QCheckBox("Bảo toàn dáng chữ / Logo (chống méo, làm mượt)")
        self.preserve_shape.setChecked(True)
        self.preserve_shape.setToolTip(
            "Giữ nguyên tỷ lệ, góc nét và độ mượt của chữ/logo gốc (Similarity 2D theo từng cụm), "
            "chỉ dịch chuyển, xoay và phóng/thu đều theo dáng quần mới."
        )
        method_layout.addWidget(self.preserve_shape)

        p1_row = QtWidgets.QHBoxLayout()
        p1_row.addWidget(QtWidgets.QLabel("Bước lượt P1 (s):"))
        self.p1_spacing = QtWidgets.QDoubleSpinBox()
        self.p1_spacing.setRange(10.0, 80.0)
        self.p1_spacing.setValue(25.0)
        self.p1_spacing.setSuffix(" mm")
        p1_row.addWidget(self.p1_spacing)
        method_layout.addLayout(p1_row)

        preview_btn = QtWidgets.QPushButton("XEM TRƯỚC PHƯƠNG PHÁP TRÊN QUẦN NÀY")
        preview_btn.setStyleSheet(
            "background:#1E3A8A; color:#FFFFFF; border:none; font-weight:700; padding:9px; border-radius:5px;"
        )
        preview_btn.clicked.connect(self.preview_selected_method)
        method_layout.addWidget(preview_btn)
        layout.addWidget(method_group)

        export_group = QtWidgets.QGroupBox("CHUYỂN 2D → 3D → UNITY")
        export_layout = QtWidgets.QVBoxLayout(export_group)
        spacing_row = QtWidgets.QHBoxLayout()
        spacing_row.addWidget(QtWidgets.QLabel("Khoảng cách waypoint:"))
        self.spacing = QtWidgets.QDoubleSpinBox()
        self.spacing.setRange(2.0, 50.0)
        self.spacing.setValue(8.0)
        self.spacing.setSuffix(" mm")
        spacing_row.addWidget(self.spacing)
        export_layout.addLayout(spacing_row)

        standoff_row = QtWidgets.QHBoxLayout()
        standoff_row.addWidget(QtWidgets.QLabel("Khoảng cách súng d:"))
        self.standoff = QtWidgets.QDoubleSpinBox()
        self.standoff.setRange(0.0, 200.0)
        self.standoff.setValue(0.0)
        self.standoff.setSuffix(" mm")
        self.standoff.setToolTip("Đặt d = 80–120 mm để nhìn rõ tia nón phun 3D và góc nghiêng 6-DOF trên Unity.")
        standoff_row.addWidget(self.standoff)
        export_layout.addLayout(standoff_row)

        self.use_normal_orient = QtWidgets.QCheckBox("Xoay súng vuông góc mặt quần 3D (6-DOF, θmax=25°)")
        self.use_normal_orient.setChecked(True)
        self.use_normal_orient.setToolTip(
            "Bật (P3/P4/P3+P4): đầu súng tự nghiêng vuông góc bề mặt 3D của quần.\n"
            "Tắt (P1): đầu súng luôn thẳng đứng vuông góc mặt sàn."
        )
        export_layout.addWidget(self.use_normal_orient)

        self.orient_hint = QtWidgets.QLabel("Chế độ đầu súng: 6-DOF vuông góc mặt quần 3D (θmax=25°)")
        self.orient_hint.setWordWrap(True)
        self.orient_hint.setStyleSheet("color:#EA580C; font-weight:600; font-size:12px;")
        export_layout.addWidget(self.orient_hint)

        save_3d = QtWidgets.QPushButton("1. LƯU VÙNG + QUỸ ĐẠO 3D")
        save_unity = QtWidgets.QPushButton("2. XUẤT IK + NẠP CHO UNITY")
        save_3d.clicked.connect(lambda: self.export_plan(False))
        save_unity.clicked.connect(lambda: self.export_plan(True))
        save_unity.setStyleSheet(
            "background:#EA580C; color:#FFFFFF; border:none; font-weight:700; padding:12px; border-radius:6px;"
        )
        export_layout.addWidget(save_3d)
        export_layout.addWidget(save_unity)
        self.status = QtWidgets.QLabel(
            "Vẽ nét vàng trên quần A rồi bấm 'LƯU NÉT VẼ LÀM MẪU CHUẨN', sau đó sang quần B chọn P1 / P3 / P4 / P3+P4."
        )
        self.status.setWordWrap(True)
        export_layout.addWidget(self.status)
        layout.addWidget(export_group)
        layout.addStretch(1)
        scroll.setWidget(side)
        root.addWidget(scroll)

        self.setStyleSheet("""
            QDialog, QWidget { background:#F4F6F9; color:#111827; font-family:'Segoe UI'; font-size:13px; }
            QScrollArea { border:none; background:#F4F6F9; }
            QGroupBox {
                background:#FFFFFF; border:1px solid #D0D7E2; border-radius:6px;
                margin-top:12px; padding:14px 10px 10px 10px;
                font-weight:700; color:#0F2C59;
            }
            QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 6px; background:#F4F6F9; }
            QPushButton {
                background:#E6EBF1; color:#111827; border:1px solid #C5CEDB;
                padding:8px 10px; border-radius:5px; font-weight:600;
            }
            QPushButton:hover { background:#D8E1EC; border-color:#0F2C59; }
            QComboBox, QDoubleSpinBox {
                background:#FFFFFF; color:#111827; border:1px solid #C5CEDB;
                padding:5px 7px; border-radius:4px;
            }
            QComboBox QAbstractItemView { background:#FFFFFF; color:#111827; selection-background-color:#0F2C59; selection-color:#FFFFFF; }
            QRadioButton, QCheckBox { color:#111827; spacing:6px; }
            QSlider::groove:horizontal { height:6px; background:#D0D7E2; border-radius:3px; }
            QSlider::handle:horizontal { width:16px; margin:-5px 0; background:#EA580C; border-radius:8px; }
        """)
        self._on_method_changed()

    def _on_method_changed(self):
        method_key = self.method_combo.currentData()
        if method_key == "P1":
            self.use_normal_orient.setChecked(False)
            self.orient_hint.setText("Chế độ P1: đầu súng LUÔN thẳng đứng vuông góc mặt sàn (2.5D).")
            self.orient_hint.setStyleSheet("color:#0F2C59; font-weight:600; font-size:12px;")
        else:
            self.use_normal_orient.setChecked(True)
            self.orient_hint.setText(
                f"Chế độ {method_key}: đầu súng tự nghiêng vuông góc mặt quần 3D (6-DOF, θmax=25°)."
            )
            self.orient_hint.setStyleSheet("color:#EA580C; font-weight:600; font-size:12px;")

    def _refresh_template_label(self):
        tpl = load_drawn_template(self.template_file)
        if not tpl:
            self.template_label.setText("Mẫu chuẩn: Chưa có (hãy vẽ nét vàng rồi bấm nút Lưu ở trên).")
            return
        n_pts = len(tpl.get("source_path", {}).get("waypoints", []))
        n_seg = tpl.get("source_path", {}).get("segment_count", 0)
        self.template_label.setText(
            f"Mẫu chuẩn đang lưu: {tpl.get('source_sample_id')} ({n_pts} điểm, {n_seg} đoạn)"
        )

    def save_current_as_template(self):
        if not self.canvas.strokes:
            QtWidgets.QMessageBox.warning(
                self, "Chưa có đường vẽ", "Hãy vẽ ít nhất một nét màu vàng trên quần trước khi lưu làm Mẫu chuẩn."
            )
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        QtWidgets.QApplication.processEvents()
        try:
            # Save templates at fine resolution (<= 3 mm) so handwritten curves & logos stay crisp
            template_spacing = min(3.0, float(self.spacing.value()))
            source_path = build_drawn_spray_path(
                self.canvas.strokes, self.canvas.forbidden_mask,
                self.garment_mask, self.xyz, self.extractor,
                waypoint_spacing_mm=template_spacing,
                image_bgr=self.image_bgr,
            )
            payload = save_drawn_template(
                self.template_file,
                self.sample_name,
                self.source_ply,
                self.landmarks,
                self.extractor.LANDMARK_NAMES,
                source_path,
            )
            self._refresh_template_label()
            msg = (
                f"Đã lưu Mẫu chuẩn từ {self.sample_name} ({len(source_path['waypoints'])} điểm, "
                f"{source_path['segment_count']} đoạn).\n\n"
                "Bây giờ bạn có thể chọn bất kỳ chiếc quần mới nào rồi chọn P3, P4 hoặc P3+P4 để tự áp mẫu!"
            )
            self.status.setText(msg)
            QtWidgets.QMessageBox.information(self, "Đã lưu Mẫu chuẩn", msg)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Không lưu được Mẫu chuẩn", str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _build_path_for_selected_method(self):
        method_key = self.method_combo.currentData()
        if method_key == "MANUAL":
            if not self.canvas.strokes:
                raise ValueError("Chưa có nét vẽ màu vàng. Hãy vẽ trên quần hoặc chọn phương pháp P1 / P3 / P4.")
            return method_key, build_drawn_spray_path(
                self.canvas.strokes, self.canvas.forbidden_mask,
                self.garment_mask, self.xyz, self.extractor,
                waypoint_spacing_mm=self.spacing.value(),
                image_bgr=self.image_bgr,
            )

        tpl = load_drawn_template(self.template_file) if method_key != "P1" else None
        path = apply_method_to_garment(
            method_key,
            self.garment_mask,
            self.xyz,
            self.landmarks,
            self.extractor,
            forbidden_mask=self.canvas.forbidden_mask,
            template_payload=tpl,
            spacing_mm=self.p1_spacing.value(),
            waypoint_spacing_mm=self.spacing.value(),
            preserve_shape=self.preserve_shape.isChecked(),
            smooth_curves=self.preserve_shape.isChecked(),
            image_bgr=self.image_bgr,
        )
        return method_key, path

    def preview_selected_method(self):
        method_key = self.method_combo.currentData()
        if method_key == "MANUAL":
            self.status.setText("Đang ở chế độ Vẽ tay trực tiếp (hiển thị đúng các nét vàng bạn vẽ).")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        QtWidgets.QApplication.processEvents()
        try:
            _, path = self._build_path_for_selected_method()
            self.last_generated_path = path
            strokes = path_bundle_to_2d_strokes(path)
            self.canvas.strokes = strokes
            self.render()
            extra_info = ""
            if "registration_rmse_mm" in path:
                extra_info = f" | RMSE đăng ký 3D: {path['registration_rmse_mm']:.1f} mm"
            self.status.setText(
                f"Đã xem trước [{method_key}] trên {self.sample_name}: "
                f"{len(path['waypoints'])} điểm, {path['segment_count']} đoạn{extra_info}. "
                "Bấm '2. XUẤT IK + NẠP CHO UNITY' để chạy trên robot!"
            )
        except Exception as exc:
            self.status.setText(f"Lỗi: {exc}")
            QtWidgets.QMessageBox.critical(self, "Không tạo được quỹ đạo", str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _set_mode(self, mode):
        self.canvas.mode = mode
        cursors = {
            "spray": QtCore.Qt.CrossCursor,
            "forbidden": QtCore.Qt.PointingHandCursor,
            "erase": QtCore.Qt.SizeAllCursor,
        }
        self.canvas.setCursor(cursors[mode])

    def render(self):
        overlay = self.image_bgr.copy()
        tint = np.zeros_like(overlay)
        tint[self.garment_mask > 0] = (180, 70, 20)
        overlay = cv2.addWeighted(overlay, 0.88, tint, 0.18, 0)
        contours, _ = cv2.findContours(
            self.garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
        if np.any(self.canvas.forbidden_mask):
            red = np.zeros_like(overlay)
            red[self.canvas.forbidden_mask > 0] = (0, 0, 255)
            overlay = cv2.addWeighted(overlay, 1.0, red, 0.42, 0)
        for stroke in self.canvas.strokes:
            if len(stroke) >= 2:
                cv2.polylines(overlay, [np.asarray(stroke, dtype=np.int32)], False,
                              (0, 255, 255), 4, cv2.LINE_AA)
        for name, data in self.landmarks.items():
            point = (int(data["pixel_u"]), int(data["pixel_v"]))
            cv2.circle(overlay, point, 6, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(overlay, name, (point[0] + 8, point[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
        self.canvas.set_overlay(overlay)

    def export_plan(self, create_unity):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        QtWidgets.QApplication.processEvents()
        try:
            method_key, path = self._build_path_for_selected_method()
            if method_key != "MANUAL":
                self.canvas.strokes = path_bundle_to_2d_strokes(path)
                self.render()

            standoff_mm = float(self.standoff.value())
            use_6dof_normal = bool(self.use_normal_orient.isChecked())
            if standoff_mm > 0.0:
                path = apply_camera_standoff_to_path(
                    path, standoff_mm=standoff_mm, along_vertical=not use_6dof_normal
                )

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            prefix = method_key.lower() if method_key != "MANUAL" else "drawn"
            run_dir = self.output_root / self.sample_name / f"{prefix}_{stamp}"
            extra = {
                "sample": self.sample_name,
                "sample_id": self.sample_name,
                "source_ply": str(self.source_ply),
                "relative_size": self.size_result,
                "selected_method": method_key,
                "standoff_mm": standoff_mm,
                "orientation_mode": "normal_clamped" if use_6dof_normal else "fixed_down",
                "source": "interactive_mouse_drawing" if method_key == "MANUAL" else f"template_transfer_{method_key}",
            }
            files = export_drawn_plan(
                path, self.image_bgr, self.garment_mask, self.canvas.forbidden_mask,
                run_dir, f"01_{prefix}_camera_path", extra=extra,
            )
            message = (
                f"[{method_key}] Đã lưu {len(path['waypoints'])} waypoint 3D, "
                f"{path['segment_count']} đoạn (d={standoff_mm:.0f}mm).\n{run_dir}"
            )
            if create_unity:
                orient_mode = "normal_clamped" if use_6dof_normal else "fixed_down"
                result = export_unity_trace(
                    files["csv"], run_dir, self.project_root,
                    source_ply=self.source_ply, sample_id=self.sample_name,
                    orientation_mode=orient_mode,
                )
                message += (
                    f"\n\nUNITY PASS ({orient_mode}): {result['point_count']} waypoint, "
                    f"{result['segment_count']} đoạn.\n"
                    "Dừng/Play lại Unity (hoặc bấm nút 'Vẽ Tay') để robot chạy ngay đường mới!"
                )
            self.last_export = run_dir
            self.status.setText(message)
            QtWidgets.QMessageBox.information(self, "Xuất quỹ đạo thành công", message)
        except Exception as exc:
            self.status.setText(f"Lỗi: {exc}")
            QtWidgets.QMessageBox.critical(self, "Không xuất được quỹ đạo", str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

