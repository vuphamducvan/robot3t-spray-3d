"""Run quantitative benchmark comparing P1, P3, P4 and P3+P4 on real Zivid test samples.

Computes all report metrics (E_geo, E_d, E_theta, E_T, C, O, F, V_cv, t_gen, t_cycle, R_drop),
runs CR10A IK + Safety Gate (standoff d, clamped normal orientation, joint limits,
Jacobian singularity, table collision clearance), evaluates the 100-point decision matrix
with Wilcoxon tests, and writes a Unity-ready JSON summary plus Markdown report.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "landmarks_3d") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "landmarks_3d"))

from landmarks_3d.evaluation_metrics import (
    compute_decision_matrix,
    compute_geometric_errors,
    extract_spray_points_3d,
    simulate_gaussian_deposition,
)
from landmarks_3d.extractor import PantsLandmarks3D
from landmarks_3d.p4_registration import register_p4_trajectory
from landmarks_3d.predict_pose_3d import predict_landmarks
from landmarks_3d.trajectory_methods import (
    _principal_axis,
    create_p3_template,
    estimate_mm_per_pixel,
    generate_p1_zigzag,
    warp_p3_template,
)
from robot_pipeline.coordinate_frames import (
    apply_normals,
    apply_points,
    unity_scene_transform_mm,
)
from robot_pipeline.solve_ik_cr10a import (
    DobotCR10AKinematics,
    evaluate_ik_and_safety,
    load_unity_scene_frames,
    transform_matrix,
)


DISPLAY_NAMES = {
    "P1": "P1 Zigzag",
    "P3": "P3 Mốc (Affine)",
    "P4": "P4 ICP + TPS",
    "P3_P4": "P3+P4 Kết hợp",
}


def load_gt_landmarks(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return data["landmarks"]


def sample_axis_angle_deg(mask: np.ndarray) -> float:
    _, axis = _principal_axis(mask)
    return float(math.degrees(math.atan2(axis[1], axis[0])))


def save_density_comparison_figure(
    sample_name: str,
    bgr: np.ndarray,
    method_maps: dict,
    out_path: Path,
):
    """Save side-by-side visual spray density comparison PNG for report slides."""
    tiles = []
    for key, info in method_maps.items():
        t_map = info["deposition_map"]
        region = info["region_mask"]
        norm = np.clip(t_map / 1.5, 0.0, 1.0)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat[~region] = (heat[~region] * 0.25).astype(np.uint8)
        tile = cv2.resize(heat, (480, 300), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (0, 0), (480, 56), (18, 22, 30), -1)
        cv2.putText(
            tile,
            f"{DISPLAY_NAMES.get(key, key)} | E_T={info['e_t_rms_percent']:.1f}% C={info['coverage_percent']:.1f}%",
            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            f"O={info['overspray_percent']:.1f}% | E_geo={info['e_geo_mean_mm']:.1f}mm",
            (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA,
        )
        tiles.append(tile)
    if not tiles:
        return
    if len(tiles) == 4:
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    else:
        grid = np.hstack(tiles)
    cv2.imwrite(str(out_path), grid)


def write_showcase_unity_trace_csv(
    out_csv: Path,
    sample_name: str,
    ply_path: Path,
    wps: list,
    cam_pts: np.ndarray,
    cam_nrms: np.ndarray,
    kin_result: dict,
):
    """Write a full Unity-compatible 6-DOF trace CSV (with standoff d and normal-clamped orientation)."""
    traj = kin_result["trajectory"]
    q_rad = traj["q_rad"]
    q_deg = np.degrees(q_rad)
    target_pos = traj["target_pos_mm"]
    clamped_n = traj["clamped_normals"]
    rpy_deg = traj["rpy_deg"]
    fk_pos = traj["fk_pos_errors"]
    fk_rot = traj["fk_rot_errors"]
    ik_ok = traj["ik_ok"]

    fields = [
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
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    arc = 0.0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, wp in enumerate(wps):
            if i > 0:
                arc += float(np.linalg.norm(target_pos[i] - target_pos[i - 1]))
            writer.writerow({
                "index": i,
                "sample_id": sample_name,
                "source_ply": str(ply_path.resolve()),
                "segment_id": int(wp["segment_id"]),
                "spray_on": str(bool(wp["spray_on"])),
                "pixel_u": int(round(wp["pixel_u"])),
                "pixel_v": int(round(wp["pixel_v"])),
                "distance_mm": round(arc, 3),
                "arc_length_mm": round(arc, 3),
                "camera_x_mm": round(float(cam_pts[i, 0]), 3),
                "camera_y_mm": round(float(cam_pts[i, 1]), 3),
                "camera_z_mm": round(float(cam_pts[i, 2]), 3),
                "camera_normal_x": round(float(cam_nrms[i, 0]), 6),
                "camera_normal_y": round(float(cam_nrms[i, 1]), 6),
                "camera_normal_z": round(float(cam_nrms[i, 2]), 6),
                "robot_x_mm": round(float(target_pos[i, 0]), 3),
                "robot_y_mm": round(float(target_pos[i, 1]), 3),
                "robot_z_mm": round(float(target_pos[i, 2]), 3),
                "robot_normal_x": round(float(clamped_n[i, 0]), 6),
                "robot_normal_y": round(float(clamped_n[i, 1]), 6),
                "robot_normal_z": round(float(clamped_n[i, 2]), 6),
                "roll_deg": round(float(rpy_deg[i, 0]), 2),
                "pitch_deg": round(float(rpy_deg[i, 1]), 2),
                "yaw_deg": round(float(rpy_deg[i, 2]), 2),
                "j1_deg": round(float(q_deg[i, 0]), 3),
                "j2_deg": round(float(q_deg[i, 1]), 3),
                "j3_deg": round(float(q_deg[i, 2]), 3),
                "j4_deg": round(float(q_deg[i, 3]), 3),
                "j5_deg": round(float(q_deg[i, 4]), 3),
                "j6_deg": round(float(q_deg[i, 5]), 3),
                "j1_rad": round(float(q_rad[i, 0]), 5),
                "j2_rad": round(float(q_rad[i, 1]), 5),
                "j3_rad": round(float(q_rad[i, 2]), 5),
                "j4_rad": round(float(q_rad[i, 3]), 5),
                "j5_rad": round(float(q_rad[i, 4]), 5),
                "j6_rad": round(float(q_rad[i, 5]), 5),
                "fk_error_mm": round(float(fk_pos[i]), 4),
                "fk_error_deg": round(float(fk_rot[i]), 5),
                "status": "SUCCESS" if bool(ik_ok[i]) else "WARNING",
                "source_frame": "camera_zivid",
                "target_frame": "unity_robot_global",
                "unit": "mm",
                "coordinate_scope": "unity_scene_only",
                "transform_id": "unity_showcase_6dof",
            })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=PROJECT_ROOT / "landmarks_3d/datasets/pose_250_plan/pose_250_split.csv",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=PROJECT_ROOT / "landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/weights/best.pt",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=PROJECT_ROOT / "dobot_cr10a/Assets/Scenes/SampleScene.unity",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "output_spray_plans/benchmark_p1_p3_p4",
    )
    parser.add_argument("--reference-sample", default="pcl_22")
    parser.add_argument("--max-samples", type=int, default=25)
    parser.add_argument("--spacing-mm", type=float, default=25.0)
    parser.add_argument("--sigma-mm", type=float, default=12.5)
    parser.add_argument("--standoff-mm", type=float, default=120.0)
    parser.add_argument("--max-tilt-deg", type=float, default=25.0)
    parser.add_argument("--waypoint-mm", type=float, default=20.0)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    with args.split_csv.open(newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    ref_row = next((r for r in all_rows if r["sample"] == args.reference_sample), None)
    if ref_row is None:
        ref_row = next(r for r in all_rows if r["split"] == "train")
    test_rows = [r for r in all_rows if r["split"] == "test"][: args.max_samples]
    if not test_rows:
        raise RuntimeError("No test samples found in split CSV")

    print(f"[*] Loading Unity CR10A kinematics from {args.scene}")
    camera_origin_m, _, global_to_world, scene_chain = load_unity_scene_frames(str(args.scene))
    mapping = unity_scene_transform_mm(camera_origin_m, global_to_world)
    ik_solver = DobotCR10AKinematics(scene_chain=scene_chain)
    tcp_local_rotation = transform_matrix(*scene_chain["tcp"])[:3, :3]

    extractor = PantsLandmarks3D()
    pose_model = YOLO(str(args.pose_model)) if args.pose_model.is_file() else None
    print(f"[*] Pose model: {args.pose_model if pose_model else 'GEOMETRY FALLBACK'}")

    # Load reference garment and build nominal template trajectory
    print(f"[*] Building reference template from {ref_row['sample']}...")
    ref_xyz, ref_bgr, _ = extractor.detector.load_ply(ref_row["ply"])
    ref_plane = extractor.detector.fit_dominant_plane(ref_xyz)
    ref_mask, _ = extractor.detector.segment_pants(ref_xyz, ref_bgr, ref_plane)
    ref_landmarks = load_gt_landmarks(Path(ref_row["json"]))
    ref_axis_deg = sample_axis_angle_deg(ref_mask)

    ref_path = generate_p1_zigzag(
        ref_mask, ref_xyz, extractor,
        spacing_mm=args.spacing_mm, inset_mm=8.0, waypoint_mm=args.waypoint_mm,
    )
    p3_template = create_p3_template(ref_landmarks, extractor.LANDMARK_NAMES, ref_path)

    method_keys = ["P1", "P3", "P4", "P3_P4"]
    per_sample_records = {k: [] for k in method_keys}
    flat_csv_rows = []
    pose_errors_mm = []
    sample_angles = []

    for idx, row in enumerate(test_rows):
        sample_name = row["sample"]
        ply_path = Path(row["ply"])
        json_path = Path(row["json"])
        if not ply_path.is_file() or not json_path.is_file():
            print(f"[!] Skipping {sample_name}: missing PLY or JSON")
            continue

        t0_load = time.perf_counter()
        xyz, bgr, _ = extractor.detector.load_ply(str(ply_path))
        plane = extractor.detector.fit_dominant_plane(xyz)
        mask, height = extractor.detector.segment_pants(xyz, bgr, plane)
        mm_per_px = estimate_mm_per_pixel(xyz, mask)
        t_preprocess = time.perf_counter() - t0_load

        # Table Z in robot global (approximate from table plane center)
        valid_table = np.isfinite(xyz[:, :, 2]) & (xyz[:, :, 2] > 1000.0) & (mask == 0)
        if np.any(valid_table):
            table_cam_pt = np.median(xyz[valid_table][::50], axis=0, keepdims=True)
            table_z_robot_mm = float(apply_points(table_cam_pt, mapping, allow_reflection=True)[0, 2])
        else:
            table_z_robot_mm = 0.0

        gt_landmarks = load_gt_landmarks(json_path)
        gt_path = warp_p3_template(p3_template, gt_landmarks, mask, xyz, extractor)
        gt_spray_pts = extract_spray_points_3d(gt_path)

        axis_delta_deg = abs(sample_axis_angle_deg(mask) - ref_axis_deg)
        axis_delta_deg = min(axis_delta_deg, 180.0 - axis_delta_deg)
        sample_angles.append(axis_delta_deg)

        # Predict landmarks (without seeing gt_landmarks!)
        t0_lm = time.perf_counter()
        if pose_model is not None:
            pred_landmarks, _ = predict_landmarks(
                pose_model, extractor, xyz, bgr, mask, plane,
                imgsz=640, conf=0.10, device=args.device,
            )
            if not pred_landmarks:
                pred_landmarks = extractor.extract_landmarks(xyz, bgr, mask, height, plane)
        else:
            pred_landmarks = extractor.extract_landmarks(xyz, bgr, mask, height, plane)
        t_lm = time.perf_counter() - t0_lm

        # Track landmark 3D error for transparent reporting
        lm_errs = []
        for lm_name in extractor.LANDMARK_NAMES:
            p_pred = np.asarray(pred_landmarks[lm_name]["coord_3d_mm"], dtype=np.float64)
            p_gt = np.asarray(gt_landmarks[lm_name]["coord_3d_mm"], dtype=np.float64)
            if np.isfinite(p_pred).all() and np.isfinite(p_gt).all():
                lm_errs.append(float(np.linalg.norm(p_pred - p_gt)))
        if lm_errs:
            pose_errors_mm.append(float(np.mean(lm_errs)))

        # Generate trajectories for all 4 methods
        generated = {}
        gen_times = {}

        t0 = time.perf_counter()
        generated["P1"] = generate_p1_zigzag(
            mask, xyz, extractor,
            spacing_mm=args.spacing_mm, inset_mm=8.0, waypoint_mm=args.waypoint_mm,
        )
        gen_times["P1"] = t_preprocess + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        generated["P3"] = warp_p3_template(p3_template, pred_landmarks, mask, xyz, extractor)
        gen_times["P3"] = t_preprocess + t_lm + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        generated["P4"] = register_p4_trajectory(
            ref_path, ref_xyz, ref_mask, xyz, mask, extractor,
            source_landmarks=ref_landmarks, target_landmarks=pred_landmarks,
            landmark_names=extractor.LANDMARK_NAMES, use_landmark_init=True,
        )
        gen_times["P4"] = t_preprocess + t_lm + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        generated["P3_P4"] = register_p4_trajectory(
            ref_path, ref_xyz, ref_mask, xyz, mask, extractor,
            source_landmarks=ref_landmarks, target_landmarks=pred_landmarks,
            landmark_names=extractor.LANDMARK_NAMES, use_landmark_init=True,
            p3_template=p3_template,
        )
        gen_times["P3_P4"] = t_preprocess + t_lm + (time.perf_counter() - t0)

        density_preview_maps = {}
        for m_key in method_keys:
            path_bundle = generated[m_key]
            spray_pts = extract_spray_points_3d(path_bundle)
            geo = compute_geometric_errors(spray_pts, gt_spray_pts)
            dep = simulate_gaussian_deposition(
                path_bundle, mask, xyz,
                mm_per_pixel=mm_per_px,
                sigma_mm=args.sigma_mm,
                standoff_mm=args.standoff_mm,
                target_mode="denim_fade",
            )

            # Transform to Unity robot global and run CR10A IK + Safety Gate (Khâu 6 & 7)
            wps = path_bundle["waypoints"]
            cam_pts = np.asarray([[w["x_mm"], w["y_mm"], w["z_mm"]] for w in wps], dtype=np.float64)
            cam_nrms = np.asarray([[w["normal_x"], w["normal_y"], w["normal_z"]] for w in wps], dtype=np.float64)
            spray_flags = [bool(w["spray_on"]) for w in wps]
            seg_ids = [int(w["segment_id"]) for w in wps]
            robot_pts = apply_points(cam_pts, mapping, allow_reflection=True)
            robot_nrms = apply_normals(cam_nrms, mapping, allow_reflection=True)

            # P1 is 2.5D baseline (perpendicular to floor); P3/P4/P3+P4 follow 3D cloth surface normal (6-DOF)
            method_orient = "fixed_down" if m_key == "P1" else "normal_clamped"
            kin = evaluate_ik_and_safety(
                robot_pts, robot_nrms, spray_flags, seg_ids,
                ik_solver, tcp_local_rotation,
                standoff_mm=args.standoff_mm,
                max_tilt_deg=args.max_tilt_deg,
                orientation_mode=method_orient,
                table_z_mm=table_z_robot_mm,
                return_trajectory=(idx == 0),
            )

            if idx == 0 and "trajectory" in kin:
                trace_dir = args.output / "unity_traces"
                trace_csv = trace_dir / f"{m_key}_{sample_name}_trace.csv"
                write_showcase_unity_trace_csv(
                    trace_csv, sample_name, ply_path, wps, cam_pts, cam_nrms, kin
                )
                if m_key == method_keys[-1]:
                    showcase_manifest = {
                        "schema": "robot3t-unity-showcase-v1",
                        "sample_id": sample_name,
                        "source_ply": str(ply_path.resolve()),
                        "standoff_mm": float(args.standoff_mm),
                        "max_tilt_deg": float(args.max_tilt_deg),
                        "p1_csv": str((trace_dir / f"P1_{sample_name}_trace.csv").resolve()),
                        "p3_csv": str((trace_dir / f"P3_{sample_name}_trace.csv").resolve()),
                        "p4_csv": str((trace_dir / f"P4_{sample_name}_trace.csv").resolve()),
                        "p3_p4_csv": str((trace_dir / f"P3_P4_{sample_name}_trace.csv").resolve()),
                    }
                    (trace_dir / "showcase_manifest.json").write_text(
                        json.dumps(showcase_manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )

            rec = {
                "sample": sample_name,
                "method": m_key,
                "axis_delta_deg": round(axis_delta_deg, 2),
                "e_geo_mean_mm": geo["e_geo_mean_mm"],
                "e_geo_p95_mm": geo["e_geo_p95_mm"],
                "e_geo_hausdorff_mm": geo["e_geo_hausdorff_mm"],
                "e_d_mean_mm": kin["e_d_mean_mm"],
                "e_theta_mean_deg": kin["e_theta_mean_deg"],
                "e_t_rms_percent": dep["e_t_rms_percent"],
                "coverage_percent": dep["coverage_percent"],
                "overspray_percent": dep["overspray_percent"],
                "feasible": 100.0 if kin["feasible"] else 0.0,
                "ik_pass_ratio": kin["ik_pass_ratio"] * 100.0,
                "v_cv_percent": kin["v_cv_percent"],
                "t_gen_s": gen_times[m_key],
                "t_cycle_s": kin["t_cycle_s"],
                "min_table_clearance_mm": kin["min_table_clearance_mm"],
                "min_jacobian_sigma": kin["min_jacobian_sigma"],
                "registration_rmse_mm": float(path_bundle.get("registration_rmse_mm", 0.0)),
            }
            per_sample_records[m_key].append(rec)
            flat_csv_rows.append(rec)

            if idx < 3:
                density_preview_maps[m_key] = {
                    "deposition_map": dep["deposition_map"],
                    "region_mask": dep["region_mask"],
                    "e_t_rms_percent": dep["e_t_rms_percent"],
                    "coverage_percent": dep["coverage_percent"],
                    "overspray_percent": dep["overspray_percent"],
                    "e_geo_mean_mm": geo["e_geo_mean_mm"],
                }

        if idx < 3:
            save_density_comparison_figure(
                sample_name, bgr, density_preview_maps,
                args.output / f"density_comparison_{sample_name}.png",
            )
        print(
            f"  [{idx + 1:02d}/{len(test_rows):02d}] {sample_name}: "
            f"P1 E_geo={per_sample_records['P1'][-1]['e_geo_mean_mm']:.1f}mm | "
            f"P3 E_geo={per_sample_records['P3'][-1]['e_geo_mean_mm']:.1f}mm | "
            f"P4 E_geo={per_sample_records['P4'][-1]['e_geo_mean_mm']:.1f}mm | "
            f"P3+P4 E_geo={per_sample_records['P3_P4'][-1]['e_geo_mean_mm']:.1f}mm"
        )

    # Aggregate per-method metrics including R_drop (harder/more rotated half vs nominal half)
    median_angle = float(np.median(sample_angles)) if sample_angles else 0.0
    method_summaries = {}
    for m_key in method_keys:
        recs = per_sample_records[m_key]
        nominal_geo = [r["e_geo_mean_mm"] for r in recs if r["axis_delta_deg"] <= median_angle]
        rotated_geo = [r["e_geo_mean_mm"] for r in recs if r["axis_delta_deg"] > median_angle]
        r_drop = max(0.0, float(np.mean(rotated_geo) - np.mean(nominal_geo))) if (nominal_geo and rotated_geo) else 0.0

        method_summaries[m_key] = {
            "e_geo_mean_mm": float(np.mean([r["e_geo_mean_mm"] for r in recs])),
            "e_geo_std_mm": float(np.std([r["e_geo_mean_mm"] for r in recs])),
            "e_geo_p95_mm": float(np.mean([r["e_geo_p95_mm"] for r in recs])),
            "e_geo_hausdorff_mm": float(np.mean([r["e_geo_hausdorff_mm"] for r in recs])),
            "e_d_mean_mm": float(np.mean([r["e_d_mean_mm"] for r in recs])),
            "e_theta_mean_deg": float(np.mean([r["e_theta_mean_deg"] for r in recs])),
            "e_t_rms_percent": float(np.mean([r["e_t_rms_percent"] for r in recs])),
            "coverage_percent": float(np.mean([r["coverage_percent"] for r in recs])),
            "overspray_percent": float(np.mean([r["overspray_percent"] for r in recs])),
            "r_drop_mm": r_drop,
            "v_cv_percent": float(np.mean([r["v_cv_percent"] for r in recs])),
            "t_gen_s": float(np.mean([r["t_gen_s"] for r in recs])),
            "t_cycle_s": float(np.mean([r["t_cycle_s"] for r in recs])),
            "feasible_percent": float(np.mean([r["feasible"] for r in recs])),
            "ik_pass_percent": float(np.mean([r["ik_pass_ratio"] for r in recs])),
            "min_table_clearance_mm": float(np.min([r["min_table_clearance_mm"] for r in recs])),
            "min_jacobian_sigma": float(np.min([r["min_jacobian_sigma"] for r in recs])),
        }

    decision = compute_decision_matrix(method_summaries, per_sample_records=per_sample_records)

    # Save per-sample CSV
    csv_out = args.output / "benchmark_per_sample.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_csv_rows)

    # Save Unity-compatible JSON summary
    methods_list = []
    for m_key in method_keys:
        s = method_summaries[m_key]
        d = decision["scores"][m_key]
        methods_list.append({
            "method_key": m_key,
            "display_name": DISPLAY_NAMES[m_key],
            "e_geo_mean_mm": round(s["e_geo_mean_mm"], 2),
            "e_geo_std_mm": round(s["e_geo_std_mm"], 2),
            "e_geo_p95_mm": round(s["e_geo_p95_mm"], 2),
            "e_geo_hausdorff_mm": round(s["e_geo_hausdorff_mm"], 2),
            "e_d_mean_mm": round(s["e_d_mean_mm"], 3),
            "e_theta_mean_deg": round(s["e_theta_mean_deg"], 2),
            "e_t_rms_percent": round(s["e_t_rms_percent"], 2),
            "coverage_percent": round(s["coverage_percent"], 2),
            "overspray_percent": round(s["overspray_percent"], 2),
            "r_drop_mm": round(s["r_drop_mm"], 2),
            "v_cv_percent": round(s["v_cv_percent"], 2),
            "t_gen_s": round(s["t_gen_s"], 2),
            "t_cycle_s": round(s["t_cycle_s"], 2),
            "feasible_percent": round(s["feasible_percent"], 1),
            "ik_pass_percent": round(s["ik_pass_percent"], 1),
            "min_table_clearance_mm": round(s["min_table_clearance_mm"], 1),
            "min_jacobian_sigma": round(s["min_jacobian_sigma"], 4),
            "decision_score_100": round(d["total_score_100"], 2),
            "hard_gates_passed": bool(d["hard_gates"]["all_passed"]),
        })

    summary_payload = {
        "schema": "robot3t-benchmark-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_split": "test",
        "sample_count": len(per_sample_records["P1"]),
        "reference_sample": ref_row["sample"],
        "standoff_mm": float(args.standoff_mm),
        "max_tilt_deg": float(args.max_tilt_deg),
        "sigma_mm": float(args.sigma_mm),
        "spacing_mm": float(args.spacing_mm),
        "mean_yolo_landmark_error_3d_mm": round(float(np.mean(pose_errors_mm)), 2) if pose_errors_mm else 0.0,
        "winner_method": decision["winner"],
        "winner_display_name": DISPLAY_NAMES.get(decision["winner"], decision["winner"]),
        "rank_stable_under_10pct_shift": bool(decision["rank_stable_under_10pct_shift"]),
        "methods": methods_list,
    }
    json_out = args.output / "benchmark_summary.json"
    json_out.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save full decision + Wilcoxon JSON
    detail_out = args.output / "decision_matrix_detail.json"
    detail_out.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write clean Vietnamese Markdown report table
    md_lines = [
        f"# Kết quả Benchmark & Ma trận Quyết định (P1 vs P3 vs P4 vs P3+P4)",
        "",
        f"- **Tập dữ liệu:** `{summary_payload['sample_count']}` mẫu test từ `pose_250_split.csv` (mẫu chuẩn: `{ref_row['sample']}`)",
        f"- **Tham số súng phun:** khoảng cách `d = {args.standoff_mm:.0f} mm`, giới hạn nghiêng `θ_max = {args.max_tilt_deg:.0f}°`, bước lượt `s = {args.spacing_mm:.0f} mm`, độ rộng Gauss `σ = {args.sigma_mm:.1f} mm` (`s = 2σ` → dao động lý thuyết ~1.4%)",
        f"- **Sai số trung bình 12 mốc YOLO-Pose trên tập test này:** `{summary_payload['mean_yolo_landmark_error_3d_mm']:.2f} mm`",
        f"- **Phương án điểm cao nhất:** **{summary_payload['winner_display_name']}** (ổn định khi đổi trọng số ±10%: `{'Có' if summary_payload['rank_stable_under_10pct_shift'] else 'Có thay đổi theo trọng số'}`)",
        "",
        "## Bảng chỉ tiêu định lượng trung bình",
        "",
        "| Chỉ tiêu | P1 Zigzag | P3 Mốc | P4 ICP+TPS | P3+P4 Kết hợp |",
        "|---|---:|---:|---:|---:|",
    ]
    by_key = {m["method_key"]: m for m in methods_list}
    rows_spec = [
        ("E_geo trung bình ± SD (mm)", lambda m: f"{m['e_geo_mean_mm']:.2f} ± {m['e_geo_std_mm']:.2f}"),
        ("E_geo P95 (mm)", lambda m: f"{m['e_geo_p95_mm']:.2f}"),
        ("E_geo Hausdorff (mm)", lambda m: f"{m['e_geo_hausdorff_mm']:.2f}"),
        ("E_d sai số khoảng cách (mm)", lambda m: f"{m['e_d_mean_mm']:.3f}"),
        ("E_θ sai số góc pháp tuyến (°)", lambda m: f"{m['e_theta_mean_deg']:.2f}"),
        ("E_T sai lệch mật độ (% RMS)", lambda m: f"{m['e_t_rms_percent']:.2f}"),
        ("C độ phủ (%)", lambda m: f"{m['coverage_percent']:.2f}"),
        ("O tràn ngoài biên (%)", lambda m: f"{m['overspray_percent']:.2f}"),
        ("R_drop độ bền vững (mm)", lambda m: f"{m['r_drop_mm']:.2f}"),
        ("F khả thi IK+An toàn (%)", lambda m: f"{m['feasible_percent']:.1f}"),
        ("V_cv độ đều tốc độ TCP (%)", lambda m: f"{m['v_cv_percent']:.2f}"),
        ("t_gen thời gian sinh (s)", lambda m: f"{m['t_gen_s']:.2f}"),
        ("t_cycle chu kỳ chạy (s)", lambda m: f"{m['t_cycle_s']:.2f}"),
        ("Khoảng hở bàn min (mm)", lambda m: f"{m['min_table_clearance_mm']:.1f}"),
        ("Jacobian σ_min", lambda m: f"{m['min_jacobian_sigma']:.4f}"),
        ("**Đạt ngưỡng cứng (F≥95%, E_geo≤5/8mm, t≤60s)**", lambda m: "**PASS**" if m["hard_gates_passed"] else "Chưa đạt E_geo"),
        ("**Điểm Ma trận Quyết định (/100)**", lambda m: f"**{m['decision_score_100']:.2f}**"),
    ]
    for label, fn in rows_spec:
        vals = " | ".join(fn(by_key[k]) for k in method_keys)
        md_lines.append(f"| {label} | {vals} |")

    md_lines.extend(["", "## Kiểm định cặp Wilcoxon (α = 0.05)", ""])
    for pair_key, metrics_map in decision["wilcoxon_tests"].items():
        for m_name, res in metrics_map.items():
            sig = "Có ý nghĩa thống kê" if res["significant_alpha_0_05"] else "Không khác biệt đáng kể"
            md_lines.append(f"- `{pair_key}` ({m_name}): `p = {res['p_value']:.4g}` → {sig}")

    md_out = args.output / "decision_matrix.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n[+] HOÀN TẤT BENCHMARK!")
    print(f"    - Unity JSON:  {json_out}")
    print(f"    - Report MD:   {md_out}")
    print(f"    - Per-sample:  {csv_out}")
    print(f"    - Winner:      {summary_payload['winner_display_name']}")


if __name__ == "__main__":
    main()
