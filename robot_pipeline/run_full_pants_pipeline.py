"""Build and verify the complete Camera -> Robot Global -> IK trajectory.

The output keeps the camera point, transformed robot point and joint solution
on the same CSV row. Unity can therefore prove every stage of the coordinate
chain instead of merely replaying precomputed joint angles.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

try:
    from .camera_robot_coordinates import main as coordinates_main
    from .export_full_pants_camera_outline import main as export_main
    from .solve_ik_cr10a import test_trajectory_ik
except ImportError:  # Cho phép chạy trực tiếp file này bằng Python.
    from camera_robot_coordinates import main as coordinates_main
    from export_full_pants_camera_outline import main as export_main
    from solve_ik_cr10a import test_trajectory_ik


TRACE_FIELDS = [
    "index", "distance_mm", "arc_length_mm",
    "camera_x_mm", "camera_y_mm", "camera_z_mm",
    "camera_normal_x", "camera_normal_y", "camera_normal_z",
    "robot_x_mm", "robot_y_mm", "robot_z_mm",
    "robot_normal_x", "robot_normal_y", "robot_normal_z",
    "roll_deg", "pitch_deg", "yaw_deg",
    "j1_deg", "j2_deg", "j3_deg", "j4_deg", "j5_deg", "j6_deg",
    "j1_rad", "j2_rad", "j3_rad", "j4_rad", "j5_rad", "j6_rad",
    "fk_error_mm", "fk_error_deg", "status",
    "source_frame", "target_frame", "unit", "coordinate_scope", "transform_id",
]


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def xyz(records):
    return np.asarray(
        [[float(row[key]) for key in ("x_mm", "y_mm", "z_mm")] for row in records],
        dtype=np.float64,
    )


def transform_points(matrix, points):
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
    return (matrix @ homogeneous.T).T[:, :3]


def write_trace(path, camera_rows, robot_rows, ik_rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        for camera, robot, ik in zip(camera_rows, robot_rows, ik_rows):
            writer.writerow({
                "index": camera["index"],
                "distance_mm": camera["distance_mm"],
                "arc_length_mm": camera["arc_length_mm"],
                "camera_x_mm": camera["x_mm"],
                "camera_y_mm": camera["y_mm"],
                "camera_z_mm": camera["z_mm"],
                "camera_normal_x": camera["normal_x"],
                "camera_normal_y": camera["normal_y"],
                "camera_normal_z": camera["normal_z"],
                "robot_x_mm": robot["x_mm"],
                "robot_y_mm": robot["y_mm"],
                "robot_z_mm": robot["z_mm"],
                "robot_normal_x": robot["normal_x"],
                "robot_normal_y": robot["normal_y"],
                "robot_normal_z": robot["normal_z"],
                "roll_deg": ik["roll_deg"],
                "pitch_deg": ik["pitch_deg"],
                "yaw_deg": ik["yaw_deg"],
                **{f"j{i}_deg": ik[f"j{i}_deg"] for i in range(1, 7)},
                **{f"j{i}_rad": ik[f"j{i}_rad"] for i in range(1, 7)},
                "fk_error_mm": ik["err_pos_mm"],
                "fk_error_deg": ik["err_rot_deg"],
                "status": ik["status"],
                "source_frame": camera["frame_id"],
                "target_frame": robot["frame_id"],
                "unit": robot["unit"],
                "coordinate_scope": robot["coordinate_scope"],
                "transform_id": robot["transform_id"],
            })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("output_coordinates/camera_to_robot_visible_v1"),
    )
    parser.add_argument("--spacing-mm", type=float, default=5.0)
    parser.add_argument("--conversion-tolerance-mm", type=float, default=1e-6)
    parser.add_argument("--fk-tolerance-mm", type=float, default=1.0)
    parser.add_argument("--joint-step-limit-deg", type=float, default=10.0)
    args = parser.parse_args(argv)

    project = args.project.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    scene = project / "dobot_cr10a/Assets/Scenes/SampleScene.unity"
    mesh = project / "dobot_cr10a/Assets/PointCloud/garment_3d.obj"
    solver = Path(__file__).resolve().parent / "solve_ik_cr10a.py"
    transform = project / "calibration/unity_scene_only.json"
    for required in (scene, mesh, solver):
        if not required.is_file():
            parser.error(f"Missing required project file: {required}")

    output.mkdir(parents=True, exist_ok=True)
    camera_csv = output / "01_camera_points_mm.csv"
    preview = output / "01_camera_outline_preview.png"
    robot_csv = output / "02_robot_global_points_mm.csv"
    ik_csv = output / "03_robot_ik.csv"
    trace_csv = output / "04_camera_to_robot_trace.csv"
    report_path = output / "05_validation_report.json"
    generated = [
        camera_csv, camera_csv.with_suffix(".meta.json"), preview,
        robot_csv, robot_csv.with_suffix(".meta.json"), ik_csv, trace_csv, report_path,
    ]
    existing = [path for path in generated if path.exists()]
    if existing:
        parser.error("Output already exists; choose another --output-dir: " + str(existing[0]))

    if not transform.exists():
        transform.parent.mkdir(parents=True, exist_ok=True)
        if coordinates_main(["audit-unity", "--scene", str(scene), "--out", str(transform)]):
            raise RuntimeError("Unity scene coordinate audit failed")

    if export_main([
        "--mesh", str(mesh), "--scene", str(scene), "--out", str(camera_csv),
        "--preview", str(preview), "--spacing-mm", str(args.spacing_mm),
    ]):
        raise RuntimeError("Camera-frame outline export failed")

    if coordinates_main([
        "apply", "--input", str(camera_csv), "--transform", str(transform),
        "--out", str(robot_csv), "--input-frame", "camera_zivid", "--input-unit", "mm",
    ]):
        raise RuntimeError("Camera-to-Robot-Global conversion failed")

    test_trajectory_ik(
        str(robot_csv), str(ik_csv), str(scene), "unity_robot_global", "fixed_down"
    )
    if not ik_csv.is_file():
        raise RuntimeError("IK did not solve the complete trajectory")

    camera_rows = read_rows(camera_csv)
    robot_rows = read_rows(robot_csv)
    ik_rows = read_rows(ik_csv)
    if not len(camera_rows) == len(robot_rows) == len(ik_rows):
        raise RuntimeError("Stage row counts differ")
    if any(int(a["index"]) != int(b["index"]) or int(a["index"]) != int(c["index"])
           for a, b, c in zip(camera_rows, robot_rows, ik_rows)):
        raise RuntimeError("Point indices differ between Camera, Robot and IK stages")

    transform_record = json.loads(transform.read_text(encoding="utf-8"))
    matrix = np.asarray(transform_record["matrix"], dtype=np.float64)
    camera_points = xyz(camera_rows)
    robot_points = xyz(robot_rows)
    expected_robot_points = transform_points(matrix, camera_points)
    conversion_errors = np.linalg.norm(expected_robot_points - robot_points, axis=1)
    max_conversion_error = float(conversion_errors.max())

    ik_points = np.asarray(
        [[float(row[key]) for key in ("x_mm", "y_mm", "z_mm")] for row in ik_rows],
        dtype=np.float64,
    )
    ik_copy_errors = np.linalg.norm(ik_points - robot_points, axis=1)
    status_success = sum(row.get("status") == "SUCCESS" for row in ik_rows)
    fk_position_error = np.asarray([float(row["err_pos_mm"]) for row in ik_rows])
    fk_rotation_error = np.asarray([float(row["err_rot_deg"]) for row in ik_rows])
    joints = np.radians(
        [[float(row[f"j{i}_deg"]) for i in range(1, 7)] for row in ik_rows]
    )
    joint_steps = np.degrees(np.abs(np.arctan2(
        np.sin(np.diff(joints, axis=0)), np.cos(np.diff(joints, axis=0))
    )))
    maximum_joint_step = float(joint_steps.max())
    camera_closed = float(np.linalg.norm(camera_points[0] - camera_points[-1]))
    robot_closed = float(np.linalg.norm(robot_points[0] - robot_points[-1]))

    checks = {
        "row_counts_match": len(camera_rows) == len(robot_rows) == len(ik_rows),
        "indices_match": True,
        "source_frame_is_camera_zivid": all(
            row["frame_id"] == "camera_zivid" for row in camera_rows
        ),
        "target_frame_is_unity_robot_global": all(
            row["frame_id"] == "unity_robot_global" for row in robot_rows
        ),
        "unit_is_mm": all(row["unit"] == "mm" for row in camera_rows + robot_rows),
        "transform_id_matches": all(
            row["transform_id"] == transform_record["transform_id"] for row in robot_rows
        ),
        "conversion_error_within_tolerance": max_conversion_error <= args.conversion_tolerance_mm,
        "ik_copy_error_below_rounding_tolerance": float(ik_copy_errors.max()) <= 0.001,
        "ik_all_success": status_success == len(ik_rows),
        "fk_error_within_tolerance": float(fk_position_error.max()) <= args.fk_tolerance_mm,
        "joint_step_within_limit": maximum_joint_step <= args.joint_step_limit_deg,
        "path_closed": camera_closed <= 1e-6 and robot_closed <= 1e-6,
    }
    simulation_playback_allowed = all(checks.values())

    write_trace(trace_csv, camera_rows, robot_rows, ik_rows)
    report = {
        "schema": "cr10a.camera-to-robot-visible-validation.v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline": [
            "camera_zivid_mm", "rigid_transform", "unity_robot_global_mm",
            "inverse_kinematics", "unity_joint_playback", "actual_tcp_verification",
        ],
        "source_frame": "camera_zivid",
        "target_frame": "unity_robot_global",
        "coordinate_scope": "unity_scene_only",
        "unit": "mm",
        "transform_id": transform_record["transform_id"],
        "camera_to_robot_matrix": transform_record["matrix"],
        "point_count": len(camera_rows),
        "closed_arc_length_mm": float(robot_rows[-1]["arc_length_mm"]),
        "maximum_camera_to_robot_error_mm": max_conversion_error,
        "maximum_robot_to_ik_copy_error_mm": float(ik_copy_errors.max()),
        "ik_success_count": status_success,
        "ik_success_rate_percent": 100.0 * status_success / len(ik_rows),
        "fk_position_mean_mm": float(fk_position_error.mean()),
        "fk_position_max_mm": float(fk_position_error.max()),
        "fk_orientation_max_deg": float(fk_rotation_error.max()),
        "maximum_adjacent_joint_step_deg": maximum_joint_step,
        "camera_path_closure_error_mm": camera_closed,
        "robot_path_closure_error_mm": robot_closed,
        "thresholds": {
            "conversion_tolerance_mm": args.conversion_tolerance_mm,
            "fk_tolerance_mm": args.fk_tolerance_mm,
            "joint_step_limit_deg": args.joint_step_limit_deg,
        },
        "checks": checks,
        "simulation_playback_allowed": simulation_playback_allowed,
        "collision_check": "NOT_EVALUATED_NO_MOVEIT_OR_COLLISION_SCENE",
        "tcp_physical_calibration": "NOT_MEASURED",
        "physical_camera_robot_calibration": "NOT_MEASURED",
        "physical_robot_execution_allowed": False,
        "unity_trace_csv": "../" + trace_csv.relative_to(project).as_posix(),
        "files": {
            "camera": str(camera_csv), "robot_global": str(robot_csv),
            "ik": str(ik_csv), "trace": str(trace_csv), "preview": str(preview),
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\nCAMERA -> ROBOT -> IK VALIDATION")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")
    print(f"  Camera-to-Robot max error : {max_conversion_error:.12g} mm")
    print(f"  IK success                : {status_success}/{len(ik_rows)}")
    print(f"  FK max error              : {fk_position_error.max():.6f} mm")
    print(f"  Maximum joint step        : {maximum_joint_step:.6f} deg")
    print(f"  Unity trace               : {trace_csv}")
    if not simulation_playback_allowed:
        raise RuntimeError("Validation failed; Unity playback is blocked")
    print("CAMERA -> ROBOT VISIBLE PIPELINE PASSED")
    print("Physical robot export remains blocked until measured hand-eye and TCP calibration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
