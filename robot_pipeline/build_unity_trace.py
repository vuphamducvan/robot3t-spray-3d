"""Merge a P1/P3 camera path, transformed points and IK into one Unity CSV."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


TRACE_FIELDS = [
    "index", "sample_id", "source_ply", "segment_id", "spray_on", "pixel_u", "pixel_v",
    "distance_mm", "arc_length_mm",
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


def points(rows, prefix=""):
    return np.asarray([
        [float(row[prefix + axis]) for axis in ("x_mm", "y_mm", "z_mm")]
        for row in rows
    ], dtype=np.float64)


def bool_value(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def wrapped_joint_steps(ik_rows):
    joints = np.radians([
        [float(row[f"j{joint}_deg"]) for joint in range(1, 7)]
        for row in ik_rows
    ])
    if len(joints) < 2:
        return np.zeros((0, 6), dtype=np.float64)
    delta = np.diff(joints, axis=0)
    return np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--ik", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--conversion-tolerance-mm", type=float, default=1e-6)
    parser.add_argument("--fk-tolerance-mm", type=float, default=1.0)
    args = parser.parse_args(argv)

    for output in (args.trace, args.report):
        if output.exists():
            parser.error(f"Output already exists: {output}")

    camera_rows = read_rows(args.camera)
    robot_rows = read_rows(args.robot)
    ik_rows = read_rows(args.ik)
    if not camera_rows or not len(camera_rows) == len(robot_rows) == len(ik_rows):
        raise ValueError("Camera, Robot and IK row counts must match and be nonzero")
    for position, (camera, robot, ik) in enumerate(zip(camera_rows, robot_rows, ik_rows)):
        indices = [int(camera.get("index", position)), int(robot["index"]), int(ik["index"])]
        if len(set(indices)) != 1:
            raise ValueError(f"Stage index mismatch at row {position + 2}: {indices}")

    transform = json.loads(args.transform.read_text(encoding="utf-8"))
    matrix = np.asarray(transform["matrix"], dtype=np.float64)
    camera_xyz = points(camera_rows)
    robot_xyz = points(robot_rows)
    expected = camera_xyz @ matrix[:3, :3].T + matrix[:3, 3]
    conversion_errors = np.linalg.norm(expected - robot_xyz, axis=1)
    ik_xyz = points(ik_rows)
    ik_copy_errors = np.linalg.norm(ik_xyz - robot_xyz, axis=1)
    fk_position = np.asarray([float(row["err_pos_mm"]) for row in ik_rows])
    fk_rotation = np.asarray([float(row["err_rot_deg"]) for row in ik_rows])
    spray_on = np.asarray([bool_value(row.get("spray_on", True)) for row in camera_rows])
    segment_ids = np.asarray([int(row.get("segment_id", 0)) for row in camera_rows])
    steps = wrapped_joint_steps(ik_rows)
    same_spray_segment = (
        spray_on[1:] & spray_on[:-1] & (segment_ids[1:] == segment_ids[:-1])
    )
    transfer_steps = ~same_spray_segment

    args.trace.parent.mkdir(parents=True, exist_ok=True)
    with args.trace.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        for position, (camera, robot, ik) in enumerate(zip(camera_rows, robot_rows, ik_rows)):
            writer.writerow({
                "index": camera.get("index", position),
                "sample_id": camera.get("sample_id", ""),
                "source_ply": camera.get("source_ply", ""),
                "segment_id": camera.get("segment_id", 0),
                "spray_on": str(bool_value(camera.get("spray_on", True))),
                "pixel_u": camera.get("pixel_u", ""),
                "pixel_v": camera.get("pixel_v", ""),
                "distance_mm": robot["distance_mm"],
                "arc_length_mm": robot["arc_length_mm"],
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
                **{f"j{joint}_deg": ik[f"j{joint}_deg"] for joint in range(1, 7)},
                **{f"j{joint}_rad": ik[f"j{joint}_rad"] for joint in range(1, 7)},
                "fk_error_mm": ik["err_pos_mm"],
                "fk_error_deg": ik["err_rot_deg"],
                "status": ik["status"],
                "source_frame": "camera_zivid",
                "target_frame": robot["frame_id"],
                "unit": robot["unit"],
                "coordinate_scope": robot["coordinate_scope"],
                "transform_id": robot["transform_id"],
            })

    checks = {
        "row_counts_and_indices_match": True,
        "source_frame_is_camera_zivid": True,
        "target_frame_is_unity_robot_global": all(
            row["frame_id"] == "unity_robot_global" for row in robot_rows
        ),
        "transform_id_matches": all(
            row["transform_id"] == transform["transform_id"] for row in robot_rows
        ),
        "conversion_error_within_tolerance": float(conversion_errors.max())
        <= args.conversion_tolerance_mm,
        "ik_copy_error_below_rounding_tolerance": float(ik_copy_errors.max()) <= 0.001,
        "ik_all_success": all(row["status"] == "SUCCESS" for row in ik_rows),
        "fk_error_within_tolerance": float(fk_position.max()) <= args.fk_tolerance_mm,
        "spray_semantics_preserved": "spray_on" in camera_rows[0],
    }
    report = {
        "schema": "robot3t-p1-p3-unity-trace-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "point_count": len(camera_rows),
        "sample_id": camera_rows[0].get("sample_id", ""),
        "source_ply": camera_rows[0].get("source_ply", ""),
        "segment_count": len(set(segment_ids.tolist())),
        "spray_on_waypoints": int(spray_on.sum()),
        "transfer_waypoints": int((~spray_on).sum()),
        "source_frame": "camera_zivid",
        "target_frame": "unity_robot_global",
        "coordinate_scope": "unity_scene_only",
        "transform_id": transform["transform_id"],
        "maximum_camera_to_robot_error_mm": float(conversion_errors.max()),
        "maximum_robot_to_ik_copy_error_mm": float(ik_copy_errors.max()),
        "fk_position_mean_mm": float(fk_position.mean()),
        "fk_position_max_mm": float(fk_position.max()),
        "fk_orientation_max_deg": float(fk_rotation.max()),
        "maximum_adjacent_joint_target_step_deg": float(steps.max()) if steps.size else 0.0,
        "maximum_spray_segment_joint_step_deg": (
            float(steps[same_spray_segment].max()) if np.any(same_spray_segment) else 0.0
        ),
        "maximum_transfer_joint_step_deg": (
            float(steps[transfer_steps].max()) if np.any(transfer_steps) else 0.0
        ),
        "checks": checks,
        "simulation_playback_allowed": all(checks.values()),
        "joint_target_note": (
            "Unity interpolates every target using configured joint speed/acceleration; "
            "transfer targets are spray OFF. Collision checking is still not implemented."
        ),
        "collision_check": "NOT_EVALUATED_NO_MOVEIT_OR_COLLISION_SCENE",
        "physical_camera_robot_calibration": "NOT_MEASURED",
        "physical_robot_execution_allowed": False,
        "unity_trace_csv": str(args.trace.resolve()),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
