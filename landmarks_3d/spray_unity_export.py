"""Convert a drawn camera-frame spray path into a validated Unity trace."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from robot_pipeline.camera_robot_coordinates import main as coordinates_main
    from robot_pipeline.solve_ik_cr10a import test_trajectory_ik
    from robot_pipeline.build_unity_trace import main as build_trace_main
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from robot_pipeline.camera_robot_coordinates import main as coordinates_main
    from robot_pipeline.solve_ik_cr10a import test_trajectory_ik
    from robot_pipeline.build_unity_trace import main as build_trace_main


def export_unity_trace(camera_csv, run_dir, project_root=None,
                       source_ply=None, sample_id=None,
                       orientation_mode="fixed_down", max_tilt_deg=25.0):
    project = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    camera_csv = Path(camera_csv).resolve()
    source_ply = Path(source_ply).resolve() if source_ply else None
    if source_ply is None or not source_ply.is_file():
        raise FileNotFoundError(f"Thiếu đúng file PLY của mẫu đang vẽ: {source_ply}")
    sample_id = str(sample_id or source_ply.stem)
    if sample_id != source_ply.stem:
        raise ValueError(
            f"Mẫu chọn ({sample_id}) không khớp tên PLY ({source_ply.stem}); chặn xuất Unity"
        )
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    transform = project / "calibration/unity_scene_only.json"
    scene = project / "dobot_cr10a/Assets/Scenes/SampleScene.unity"
    if not transform.is_file():
        raise FileNotFoundError(f"Thiếu phép đổi hệ tọa độ Unity: {transform}")
    if not scene.is_file():
        raise FileNotFoundError(f"Thiếu Unity scene: {scene}")

    robot_csv = run_dir / "02_robot_global_points_mm.csv"
    ik_csv = run_dir / "03_robot_ik.csv"
    trace_csv = run_dir / "04_camera_to_robot_trace.csv"
    report_json = run_dir / "05_validation_report.json"
    for output in (robot_csv, ik_csv, trace_csv, report_json):
        if output.exists():
            raise FileExistsError(f"Không ghi đè bằng chứng cũ: {output}")

    result = coordinates_main([
        "apply", "--input", str(camera_csv), "--transform", str(transform),
        "--out", str(robot_csv), "--input-frame", "camera_zivid",
        "--input-unit", "mm",
    ])
    if result:
        raise RuntimeError("Đổi hệ Camera → Unity Robot Global thất bại")

    test_trajectory_ik(
        str(robot_csv), str(ik_csv), str(scene), "unity_robot_global",
        orientation_mode=orientation_mode, standoff_mm=0.0, max_tilt_deg=max_tilt_deg,
    )
    if not ik_csv.is_file():
        raise RuntimeError("IK không đạt cho toàn bộ đường vẽ; chưa tạo file Unity")

    result = build_trace_main([
        "--camera", str(camera_csv), "--robot", str(robot_csv),
        "--ik", str(ik_csv), "--transform", str(transform),
        "--trace", str(trace_csv), "--report", str(report_json),
    ])
    if result not in (None, 0) or not trace_csv.is_file():
        raise RuntimeError("Không tạo được Unity trace")
    report = json.loads(report_json.read_text(encoding="utf-8"))
    if not report.get("simulation_playback_allowed"):
        raise RuntimeError("Báo cáo kiểm tra không cho phép chạy mô phỏng Unity")

    pointer = project / "output_spray_plans/latest_unity_trace.txt"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(trace_csv.resolve()) + "\n", encoding="utf-8")
    manifest_path = project / "output_spray_plans/latest_unity_run.json"
    manifest = {
        "schema": "robot3t-unity-run-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_id": sample_id,
        "source_ply": str(source_ply),
        "trajectory_csv": str(trace_csv.resolve()),
        "validation_report": str(report_json.resolve()),
        "point_count": int(report["point_count"]),
        "segment_count": int(report["segment_count"]),
        "simulation_playback_allowed": True,
        "physical_robot_execution_allowed": False,
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return {
        "trace": trace_csv,
        "report": report_json,
        "robot_csv": robot_csv,
        "ik_csv": ik_csv,
        "latest_pointer": pointer,
        "manifest": manifest_path,
        "sample_id": sample_id,
        "source_ply": source_ply,
        "point_count": report["point_count"],
        "segment_count": report["segment_count"],
        "simulation_playback_allowed": True,
        "physical_robot_execution_allowed": False,
    }

