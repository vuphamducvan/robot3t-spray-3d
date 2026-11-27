"""Live Zivid 3D Camera Capture Bridge for Unity (supports real Zivid SDK + offline dataset demo).

When a physical Zivid 2 M70 camera and the `zivid` Python SDK are available, captures a real
HDR 3D point cloud (denim-dark preset) into `output_spray_plans/zivid_live/` and writes
`latest_zivid_capture.json` for Unity's PLYDirectLoader.
When no physical camera is connected, either reports NO_HARDWARE_DETECTED cleanly or (with
`--simulate-if-missing`) replays the next real Zivid PLY from the dataset so Unity's capture
workflow can be tested end-to-end without hardware.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_WEIGHTS = (
    PROJECT_ROOT / "landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/weights/best.pt"
)
DEFAULT_TEMPLATE = PROJECT_ROOT / "output_spray_plans/saved_drawn_template.json"


def _sample_sort_key(path: Path):
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else 10**9


def run_auto_plan_for_capture(
    ply_path: Path,
    sample_id: str,
    method_key: str = "P3_P4",
    standoff_mm: float = 0.0,
    orientation_mode: str = "auto",
    template_path: Path = DEFAULT_TEMPLATE,
    weights_path: Path = DEFAULT_WEIGHTS,
):
    """Run full automated pipeline on a newly captured PLY:
    Segment pants -> Detect 12 landmarks (YOLO-Pose + contour refine, fallback geometric) ->
    Transfer saved template via P3/P4/P3+P4 (or P1) -> Solve IK + Safety Gate -> Export for Unity.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    landmarks_dir = PROJECT_ROOT / "landmarks_3d"
    if str(landmarks_dir) not in sys.path:
        sys.path.insert(0, str(landmarks_dir))

    import numpy as np
    from landmarks_3d.extractor import PantsLandmarks3D
    from landmarks_3d.spray_planner import (
        apply_camera_standoff_to_path,
        apply_method_to_garment,
        export_drawn_plan,
        load_drawn_template,
    )
    from landmarks_3d.spray_unity_export import export_unity_trace

    extractor = PantsLandmarks3D()
    xyz, bgr, _ = extractor.detector.load_ply(str(ply_path))
    plane = extractor.detector.fit_dominant_plane(xyz)
    mask, height_map = extractor.detector.segment_pants(xyz, bgr, plane)
    if mask is None or int(np.count_nonzero(mask)) < 500:
        raise RuntimeError("Không phát hiện được quần trên bàn chụp Zivid.")

    # Step 2: Detect 12 landmarks (YOLO-Pose first, geometric fallback)
    landmarks = None
    landmark_source = "geometric_3d"
    if weights_path and Path(weights_path).is_file():
        try:
            import torch
            from ultralytics import YOLO
            from landmarks_3d.predict_pose_3d import predict_landmarks

            device = "0" if torch.cuda.is_available() else "cpu"
            model = YOLO(str(weights_path))
            landmarks, _ = predict_landmarks(
                model, extractor, xyz, bgr, mask, plane,
                device=device, refine_contour=True,
            )
            landmark_source = f"yolo_pose_3d ({device})"
        except Exception:
            landmarks = None

    if not landmarks:
        landmarks = extractor.extract_landmarks(xyz, bgr, mask, height_map, plane)
        landmark_source = "geometric_3d"
    if not landmarks:
        raise RuntimeError("Không trích xuất được 12 mốc giải phẫu trên quần vừa chụp.")

    # Step 3: Load saved drawn template (or fall back cleanly to P1 zigzag if none saved)
    tpl = load_drawn_template(template_path) if method_key != "P1" else None
    effective_method = method_key
    fallback_note = ""
    if method_key != "P1" and not tpl:
        effective_method = "P1"
        fallback_note = " (chưa có Mẫu chuẩn nên tự chuyển sang P1 Zigzag)"

    # Step 4: Generate / transfer trajectory using our full shape-preserving & anti-cliff pipeline
    path = apply_method_to_garment(
        effective_method,
        mask,
        xyz,
        landmarks,
        extractor,
        forbidden_mask=np.zeros_like(mask, dtype=np.uint8),
        template_payload=tpl,
        spacing_mm=25.0,
        waypoint_spacing_mm=8.0,
        preserve_shape=True,
        smooth_curves=True,
        image_bgr=bgr,
    )
    if float(standoff_mm) > 0.0:
        path = apply_camera_standoff_to_path(path, standoff_mm=float(standoff_mm))

    # Step 5: Export camera path + solve CR10A IK + update latest_unity_run.json
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = f"zivid_auto_{effective_method.lower()}"
    run_dir = PROJECT_ROOT / "output_spray_plans" / sample_id / f"{prefix}_{stamp}"
    extra = {
        "sample": sample_id,
        "sample_id": sample_id,
        "source_ply": str(ply_path.resolve()),
        "selected_method": effective_method,
        "landmark_source": landmark_source,
        "standoff_mm": float(standoff_mm),
        "source": f"zivid_live_auto_{effective_method}",
    }
    files = export_drawn_plan(
        path, bgr, mask, np.zeros_like(mask, dtype=np.uint8),
        run_dir, f"01_{prefix}_camera_path", extra=extra,
    )
    # P1: 2.5D perpendicular to floor; P3/P4/P3_P4: 6-DOF perpendicular to 3D cloth surface normal
    if orientation_mode == "auto":
        eff_orient = "fixed_down" if effective_method == "P1" else "normal_clamped"
    else:
        eff_orient = orientation_mode
    unity_res = export_unity_trace(
        files["csv"],
        run_dir,
        PROJECT_ROOT,
        source_ply=ply_path,
        sample_id=sample_id,
        orientation_mode=eff_orient,
    )
    return {
        "auto_planned": True,
        "planned_method": effective_method,
        "landmark_source": landmark_source,
        "trajectory_csv": str(Path(unity_res["trace"]).resolve()),
        "point_count": int(unity_res["point_count"]),
        "segment_count": int(unity_res["segment_count"]),
        "standoff_mm": float(standoff_mm),
        "registration_rmse_mm": float(path.get("registration_rmse_mm", 0.0)),
        "fallback_note": fallback_note,
    }


def _register_zivid_sdk_dll_dirs():
    """Ensure Zivid C++ SDK `bin` directory is registered before importing `zivid` on Windows."""
    import os
    if sys.platform != "win32":
        return

    candidates = []
    # Check Windows Uninstall registry for exact InstallLocation (supports C:\ or D:\ installs)
    try:
        import winreg
        for root_key in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for sub in (
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
                r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
            ):
                try:
                    with winreg.OpenKey(root_key, sub) as key:
                        for i in range(winreg.QueryInfoKey(key)[0]):
                            try:
                                with winreg.OpenKey(key, winreg.EnumKey(key, i)) as app_key:
                                    name, _ = winreg.QueryValueEx(app_key, "DisplayName")
                                    if "Zivid" in str(name):
                                        loc, _ = winreg.QueryValueEx(app_key, "InstallLocation")
                                        if loc:
                                            candidates.append(Path(loc) / "bin")
                            except OSError:
                                continue
                except OSError:
                    continue
    except Exception:
        pass

    candidates.extend([
        Path(r"D:\Program Files\Zivid\bin"),
        Path(r"C:\Program Files\Zivid\bin"),
    ])

    current_path = os.environ.get("PATH", "")
    for d in candidates:
        if d.is_dir():
            s = str(d)
            if s.lower() not in current_path.lower():
                os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
                current_path = os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(s)
                except OSError:
                    pass


def _write_organized_zivid_ply(ply_path: Path, xyz, rgba):
    """Write an organized binary_little_endian PLY (x,y,z float32 + r,g,b uint8 = 15 bytes/vertex)
    matching the exact 1200x1944 layout expected by Unity PLYDirectLoader & detect_pants_3d.py.
    """
    import numpy as np

    xyz_f = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    rgb_u8 = np.asarray(rgba, dtype=np.uint8).reshape(-1, rgba.shape[-1])[:, :3]
    n_verts = len(xyz_f)

    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    arr = np.empty(n_verts, dtype=dtype)
    arr["x"] = xyz_f[:, 0]
    arr["y"] = xyz_f[:, 1]
    arr["z"] = xyz_f[:, 2]
    arr["red"] = rgb_u8[:, 0]
    arr["green"] = rgb_u8[:, 1]
    arr["blue"] = rgb_u8[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Zivid Point Cloud\n"
        f"element vertex {n_verts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(ply_path, "wb") as f:
        f.write(header)
        arr.tofile(f)


def capture_from_real_zivid(output_dir: Path, denim_hdr: bool = True):
    """Attempt live acquisition from physical Zivid camera via official Zivid Python SDK."""
    from datetime import timedelta

    _register_zivid_sdk_dll_dirs()
    import zivid  # type: ignore

    app = zivid.Application()
    camera = app.connect_camera()
    try:
        if denim_hdr:
            # Multi-exposure HDR 3D + 2D RGB preset suited for dark & bright denim fabrics (Zivid 2 M70)
            settings = zivid.Settings(
                acquisitions=[
                    zivid.Settings.Acquisition(
                        aperture=2.8, exposure_time=timedelta(microseconds=10000), brightness=1.8
                    ),
                    zivid.Settings.Acquisition(
                        aperture=2.0, exposure_time=timedelta(microseconds=33000), brightness=1.8
                    ),
                ],
                color=zivid.Settings2D(
                    acquisitions=[
                        zivid.Settings2D.Acquisition(
                            aperture=2.8, exposure_time=timedelta(microseconds=10000), brightness=1.8
                        )
                    ]
                ),
            )
            settings.processing.filters.outlier.removal.enabled = True
            settings.processing.filters.outlier.removal.threshold = 5.0
        else:
            settings = zivid.Settings(
                acquisitions=[zivid.Settings.Acquisition()],
                color=zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()]),
            )

        capture_fn = getattr(camera, "capture_2d_3d", camera.capture)
        with capture_fn(settings) as frame:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zdf_path = output_dir / f"zivid_live_{stamp}.zdf"
            ply_path = output_dir / f"zivid_live_{stamp}.ply"
            frame.save(str(zdf_path))
            pc = frame.point_cloud()
            xyz = pc.copy_data("xyz")
            try:
                rgba = pc.copy_data("rgba_srgb")
            except Exception:
                rgba = pc.copy_data("rgba")
            _write_organized_zivid_ply(ply_path, xyz, rgba)
            return {
                "status": "OK_HARDWARE",
                "mode": "real_zivid_sdk_hdr" if denim_hdr else "real_zivid_sdk_single",
                "camera_serial": str(camera.info.serial_number),
                "camera_model": str(camera.info.model_name),
                "ply_path": str(ply_path.resolve()),
                "zdf_path": str(zdf_path.resolve()),
                "sample_id": ply_path.stem,
                "message": f"Đã chụp thành công từ camera Zivid thật ({camera.info.model_name} #{camera.info.serial_number})",
            }
    finally:
        camera.disconnect()


def capture_from_dataset_demo(dataset_dir: Path, state_file: Path):
    """Cycle through real Zivid PLY captures in the dataset to test the Unity bridge offline."""
    ply_files = sorted(dataset_dir.glob("*.ply"), key=_sample_sort_key)
    if not ply_files:
        raise FileNotFoundError(f"Không tìm thấy file PLY nào trong {dataset_dir}")

    next_index = 0
    if state_file.is_file():
        try:
            prev = json.loads(state_file.read_text(encoding="utf-8"))
            next_index = (int(prev.get("demo_index", -1)) + 1) % len(ply_files)
        except Exception:
            next_index = 0

    chosen = ply_files[next_index]
    return {
        "status": "OK_SIMULATED_DATASET",
        "mode": "dataset_replay_no_hardware",
        "demo_index": next_index,
        "ply_path": str(chosen.resolve()),
        "zdf_path": "",
        "sample_id": chosen.stem,
        "message": f"Chế độ Demo (không có phần cứng Zivid): đã nạp mẫu Zivid thật {chosen.name}",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output_spray_plans/zivid_live",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\INTERN\Robot3T\dataset\_3D"),
    )
    parser.add_argument(
        "--simulate-if-missing",
        action="store_true",
        help="Fallback to cycling real dataset PLY files when physical Zivid SDK/camera is unavailable",
    )
    parser.add_argument("--no-hdr", action="store_true")
    parser.add_argument(
        "--auto-plan",
        action="store_true",
        help="Automatically detect 12 landmarks, transfer saved template (P3/P4/P3_P4/P1), solve IK, and export for Unity",
    )
    parser.add_argument(
        "--method",
        default="P3_P4",
        choices=("P1", "P3", "P4", "P3_P4"),
        help="Trajectory method for --auto-plan",
    )
    parser.add_argument("--standoff-mm", type=float, default=0.0)
    parser.add_argument(
        "--orientation-mode",
        default="auto",
        choices=("auto", "fixed_down", "normal_clamped"),
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "latest_zivid_capture.json"

    try:
        payload = capture_from_real_zivid(args.output_dir, denim_hdr=not args.no_hdr)
    except Exception as exc:
        if args.simulate_if_missing:
            payload = capture_from_dataset_demo(args.dataset_dir, manifest_path)
            payload["hardware_note"] = f"Zivid SDK/Camera chưa kết nối ({exc})"
        else:
            payload = {
                "status": "NO_HARDWARE_DETECTED",
                "mode": "hardware_required",
                "ply_path": "",
                "zdf_path": "",
                "sample_id": "",
                "message": f"Chưa phát hiện camera Zivid hoặc Zivid SDK: {exc}",
            }

    payload.setdefault("auto_planned", False)
    payload.setdefault("planned_method", "")
    payload.setdefault("landmark_source", "")
    payload.setdefault("trajectory_csv", "")
    payload.setdefault("point_count", 0)
    payload.setdefault("segment_count", 0)
    payload.setdefault("standoff_mm", float(args.standoff_mm))
    payload.setdefault("registration_rmse_mm", 0.0)

    if args.auto_plan and payload["status"].startswith("OK") and payload.get("ply_path"):
        try:
            plan_info = run_auto_plan_for_capture(
                Path(payload["ply_path"]),
                payload["sample_id"],
                method_key=args.method,
                standoff_mm=args.standoff_mm,
                orientation_mode=args.orientation_mode,
            )
            fallback_note = plan_info.pop("fallback_note", "")
            payload.update(plan_info)
            payload["message"] = (
                f"Đã chụp + tự tạo quỹ đạo [{plan_info['planned_method']}] "
                f"({plan_info['point_count']} điểm, {plan_info['segment_count']} đoạn, "
                f"{plan_info['landmark_source']}) trên {payload['sample_id']}{fallback_note}"
            )
        except Exception as plan_exc:
            payload["auto_planned"] = False
            payload["auto_plan_error"] = str(plan_exc)
            payload["message"] = f"{payload['message']} | Lỗi tự tạo quỹ đạo: {plan_exc}"

    payload["schema"] = "robot3t-zivid-capture-v1"
    payload["created_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["status"].startswith("OK") else 2


if __name__ == "__main__":
    raise SystemExit(main())
