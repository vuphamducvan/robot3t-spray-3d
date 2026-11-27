"""Run report ablation studies, quantitative 5-method hole-filling RMSE benchmark,
vertical-mannequin CR10A 6-DOF reachability analysis, and generate 300-DPI report charts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "landmarks_3d") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "landmarks_3d"))

from landmarks_3d.evaluation_metrics import (
    compute_geometric_errors,
    extract_spray_points_3d,
    simulate_gaussian_deposition,
)
from landmarks_3d.extractor import PantsLandmarks3D
from landmarks_3d.p4_registration import register_p4_trajectory
from landmarks_3d.predict_pose_3d import predict_landmarks
from landmarks_3d.trajectory_methods import (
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
    rotation_from_gun_normal_scene,
    solve_ik_within_limits,
    transform_matrix,
)


def benchmark_5_hole_filling_methods(ply_paths, extractor, patch_size=34, color_sigma=28.0):
    """Mask synthetic known-Z patches on real Zivid PLYs and measure RMSE/MAE/P95/time of 5 methods."""
    methods = ["KNN_IDW", "ColorGuided", "Laplacian", "MLS_Plane", "ThinPlate"]
    errors_by_method = {m: [] for m in methods}
    times_by_method = {m: [] for m in methods}
    inv_2s2 = 1.0 / (2.0 * color_sigma * color_sigma)

    for ply_path in ply_paths:
        xyz, bgr, rgb = extractor.detector.load_ply(str(ply_path))
        plane = extractor.detector.fit_dominant_plane(xyz)
        mask, _ = extractor.detector.segment_pants(xyz, bgr, plane)
        valid_gt = (mask > 0) & np.isfinite(xyz[:, :, 2]) & (xyz[:, :, 2] > 500.0) & (xyz[:, :, 2] < 2400.0)
        # Pick 3 well-interior patch centers on the pants
        dist = cv2.distanceTransform(valid_gt.astype(np.uint8), cv2.DIST_L2, 5)
        ys, xs = np.where(dist > patch_size)
        if len(ys) < 10:
            continue
        picks = np.linspace(0, len(ys) - 1, min(3, len(ys)), dtype=int)

        for p_idx in picks:
            cy, cx = int(ys[p_idx]), int(xs[p_idx])
            r = patch_size // 2
            pad = r + 14
            z_crop_gt = xyz[cy - pad : cy + pad + 1, cx - pad : cx + pad + 1, 2].astype(np.float64).copy()
            rgb_crop = rgb[cy - pad : cy + pad + 1, cx - pad : cx + pad + 1].astype(np.float64)
            H, W = z_crop_gt.shape
            hole = np.zeros((H, W), dtype=bool)
            hole[pad - r : pad + r + 1, pad - r : pad + r + 1] = True
            valid_ring = np.isfinite(z_crop_gt) & (z_crop_gt > 500.0) & (~hole)
            if np.count_nonzero(valid_ring) < 40:
                continue

            # Boundary coordinates for 4/8-dir scan inside crop
            hy, hx = np.where(hole)
            y0, y1 = pad - r, pad + r
            x0, x1 = pad - r, pad + r
            bL, bR, bT, bB = x0 - 1, x1 + 1, y0 - 1, y1 + 1

            # 1) KNN / IDW (1/d^2, no color)
            t0 = time.perf_counter()
            z_knn = z_crop_gt.copy()
            for y, x in zip(hy, hx):
                pts = [(y, bL, x - bL), (y, bR, bR - x), (bT, x, y - bT), (bB, x, bB - y)]
                ws = [1.0 / ((d + 0.5) ** 2) for _, _, d in pts]
                zs = [z_crop_gt[ny, nx] for ny, nx, _ in pts]
                z_knn[y, x] = float(np.dot(ws, zs) / sum(ws))
            times_by_method["KNN_IDW"].append((time.perf_counter() - t0) * 1000.0)
            errors_by_method["KNN_IDW"].extend(np.abs(z_knn[hole] - z_crop_gt[hole]).tolist())

            # 2) Color-Guided Linear (8-dir weighted by color Gaussian)
            t0 = time.perf_counter()
            z_cg = z_crop_gt.copy()
            for y, x in zip(hy, hx):
                c0 = rgb_crop[y, x]
                pts = [(y, bL, x - bL), (y, bR, bR - x), (bT, x, y - bT), (bB, x, bB - y)]
                z_sum, w_sum = 0.0, 0.0
                for ny, nx, d in pts:
                    dc = c0 - rgb_crop[ny, nx]
                    cw = math.exp(-float(np.dot(dc, dc)) * inv_2s2) + 1e-5
                    w = cw / (d + 0.5)
                    z_sum += w * z_crop_gt[ny, nx]
                    w_sum += w
                z_cg[y, x] = z_sum / w_sum
            times_by_method["ColorGuided"].append((time.perf_counter() - t0) * 1000.0)
            errors_by_method["ColorGuided"].extend(np.abs(z_cg[hole] - z_crop_gt[hole]).tolist())

            # 3) Laplacian / Harmonic PDE (24 Gauss-Seidel iterations)
            t0 = time.perf_counter()
            z_lap = z_cg.copy()
            for _ in range(24):
                z_lap[y0 : y1 + 1, x0 : x1 + 1] = 0.25 * (
                    z_lap[y0 - 1 : y1, x0 : x1 + 1]
                    + z_lap[y0 + 1 : y1 + 2, x0 : x1 + 1]
                    + z_lap[y0 : y1 + 1, x0 - 1 : x1]
                    + z_lap[y0 : y1 + 1, x0 + 1 : x1 + 2]
                )
            times_by_method["Laplacian"].append((time.perf_counter() - t0) * 1000.0)
            errors_by_method["Laplacian"].extend(np.abs(z_lap[hole] - z_crop_gt[hole]).tolist())

            # 4) MLS Local Plane Fit (Weighted Least Squares Z = c0 + c1*du + c2*dv)
            t0 = time.perf_counter()
            z_mls = z_crop_gt.copy()
            ry, rx = np.where(valid_ring)
            ring_pts = np.column_stack([rx.astype(np.float64), ry.astype(np.float64)])
            ring_z = z_crop_gt[ry, rx]
            ring_rgb = rgb_crop[ry, rx]
            for y, x in zip(hy, hx):
                du = ring_pts[:, 0] - x
                dv = ring_pts[:, 1] - y
                dist = np.hypot(du, dv)
                dc = ring_rgb - rgb_crop[y, x]
                cw = np.exp(-np.sum(dc * dc, axis=1) * inv_2s2) + 1e-5
                w = cw / (dist + 0.5)
                A = np.column_stack([np.ones_like(du), du, dv])
                Aw = A * w[:, None]
                M = A.T @ Aw + 1e-4 * np.eye(3)
                rhs = Aw.T @ ring_z
                c = np.linalg.solve(M, rhs)
                z_mls[y, x] = float(c[0])
            times_by_method["MLS_Plane"].append((time.perf_counter() - t0) * 1000.0)
            errors_by_method["MLS_Plane"].extend(np.abs(z_mls[hole] - z_crop_gt[hole]).tolist())

            # 5) Thin-Plate / Biharmonic 13-point stencil (28 iterations from MLS init)
            t0 = time.perf_counter()
            z_tps = z_mls.copy()
            for _ in range(28):
                c_slice = z_tps[y0 : y1 + 1, x0 : x1 + 1]
                adj4 = (
                    z_tps[y0 - 1 : y1, x0 : x1 + 1]
                    + z_tps[y0 + 1 : y1 + 2, x0 : x1 + 1]
                    + z_tps[y0 : y1 + 1, x0 - 1 : x1]
                    + z_tps[y0 : y1 + 1, x0 + 1 : x1 + 2]
                )
                diag4 = (
                    z_tps[y0 - 1 : y1, x0 - 1 : x1]
                    + z_tps[y0 - 1 : y1, x0 + 1 : x1 + 2]
                    + z_tps[y0 + 1 : y1 + 2, x0 - 1 : x1]
                    + z_tps[y0 + 1 : y1 + 2, x0 + 1 : x1 + 2]
                )
                far4 = (
                    z_tps[y0 - 2 : y1 - 1, x0 : x1 + 1]
                    + z_tps[y0 + 2 : y1 + 3, x0 : x1 + 1]
                    + z_tps[y0 : y1 + 1, x0 - 2 : x1 - 1]
                    + z_tps[y0 : y1 + 1, x0 + 2 : x1 + 3]
                )
                z_star = (8.0 * adj4 - 2.0 * diag4 - far4) * 0.05
                z_tps[y0 : y1 + 1, x0 : x1 + 1] = 0.45 * c_slice + 0.55 * z_star
            times_by_method["ThinPlate"].append((time.perf_counter() - t0) * 1000.0)
            errors_by_method["ThinPlate"].extend(np.abs(z_tps[hole] - z_crop_gt[hole]).tolist())

    summary = {}
    for m in methods:
        errs = np.asarray(errors_by_method[m], dtype=np.float64)
        summary[m] = {
            "rmse_mm": round(float(np.sqrt(np.mean(errs ** 2))), 3),
            "mae_mm": round(float(np.mean(errs)), 3),
            "p95_mm": round(float(np.percentile(errs, 95)), 3),
            "mean_patch_ms": round(float(np.mean(times_by_method[m])), 2),
        }
    return summary


def evaluate_vertical_mannequin_reachability(ik_solver, tcp_local_rotation, out_chart: Path):
    """PDF Critique #8 (Page 4): Analyze CR10A 6-DOF reachability on a standing 3D mannequin leg."""
    # Cylindrical standing mannequin leg in front of CR10A:
    # Center at X = 700 mm, Y = 0 mm, height Z in [220, 920] mm, leg radius = 85 mm, standoff d = 120 mm
    cx, cy = 700.0, 0.0
    radius_mm = 85.0
    standoff_mm = 120.0
    angles_deg = np.linspace(-65.0, 65.0, 11)  # Front + side wrap around standing mannequin
    heights_mm = np.linspace(220.0, 920.0, 12)

    grid_ok = np.zeros((len(heights_mm), len(angles_deg)), dtype=float)
    q_prev = None
    total_pts = 0
    solved_pts = 0
    solved_angles_deg = []

    for iz, z_mm in enumerate(heights_mm):
        for ia, ang in enumerate(angles_deg):
            total_pts += 1
            rad = math.radians(ang)
            # Outward surface normal pointing back toward robot (-X, sin(ang) Y, 0)
            normal = np.array([-math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
            surf_pt = np.array([cx + radius_mm * normal[0], cy + radius_mm * normal[1], z_mm], dtype=np.float64)
            tcp_pt = surf_pt + standoff_mm * normal

            # Build horizontal gun orientation pointing along -normal (into the mannequin)
            z_flange = -normal
            up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            x_flange = np.cross(up_ref, z_flange)
            x_flange /= max(float(np.linalg.norm(x_flange)), 1e-12)
            y_flange = np.cross(z_flange, x_flange)
            R_target = np.column_stack([x_flange, y_flange, z_flange]) @ tcp_local_rotation

            q_sol, _, _, _, _, solved, in_limits = solve_ik_within_limits(
                ik_solver, tcp_pt, R_target, q_prev=q_prev
            )
            if solved and in_limits:
                grid_ok[iz, ia] = 1.0
                solved_pts += 1
                solved_angles_deg.append(abs(ang))
                q_prev = q_sol

    reach_pct = 100.0 * solved_pts / max(total_pts, 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)
    im = ax.imshow(
        grid_ok, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
        extent=[angles_deg[0], angles_deg[-1], heights_mm[0], heights_mm[-1]],
    )
    ax.set_title(
        f"Dobot CR10A 6-DOF Reachability on Standing 3D Mannequin ({reach_pct:.1f}% feasible, d=120mm)",
        fontsize=10.5, fontweight="bold",
    )
    ax.set_xlabel("Surface Wrap Angle around Standing Leg (deg)")
    ax.set_ylabel("Height Z above Robot Base (mm)")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1])
    cbar.ax.set_yticklabels(["Unreachable", "IK+Limits OK"])
    ax.grid(True, alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_chart)
    plt.close(fig)

    return {
        "mannequin_center_mm": [cx, cy],
        "height_range_mm": [float(heights_mm[0]), float(heights_mm[-1])],
        "wrap_angle_range_deg": [float(angles_deg[0]), float(angles_deg[-1])],
        "standoff_mm": standoff_mm,
        "total_grid_poses": total_pts,
        "feasible_poses": solved_pts,
        "reachability_percent": round(reach_pct, 1),
        "max_feasible_wrap_angle_deg": round(max(solved_angles_deg) if solved_angles_deg else 0.0, 1),
        "fixed_down_3dof_angle_error_deg": 90.0,
    }


def plot_benchmark_and_hole_charts(benchmark_json: Path, hole_summary: dict, out_dir: Path):
    if benchmark_json.is_file():
        data = json.loads(benchmark_json.read_text(encoding="utf-8"))
        methods = data["methods"]
        labels = [m["display_name"] for m in methods]
        x = np.arange(len(labels))

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
        colors = ["#38bdf8", "#34d399", "#fbbf24", "#a78bfa"]

        axes[0].bar(x, [m["e_geo_mean_mm"] for m in methods], color=colors, edgecolor="#1e293b")
        axes[0].axhline(5.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Target <= 5 mm")
        axes[0].set_title("Geometric Error E_geo (mm, lower better)", fontsize=9.5, fontweight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=14, fontsize=8)
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        w = 0.36
        axes[1].bar(x - w / 2, [m["coverage_percent"] for m in methods], w, label="Coverage C (%)", color="#22c55e")
        axes[1].bar(x + w / 2, [m["e_t_rms_percent"] for m in methods], w, label="Density RMS E_T (%)", color="#f97316")
        axes[1].set_title("Gaussian Spray Quality (C vs E_T)", fontsize=9.5, fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=14, fontsize=8)
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

        bars = axes[2].bar(x, [m["decision_score_100"] for m in methods], color=colors, edgecolor="#1e293b")
        for bar, m in zip(bars, methods):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{m['decision_score_100']:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )
        axes[2].set_ylim(0, 105)
        axes[2].set_title("Weighted Decision Matrix Score (/100)", fontsize=9.5, fontweight="bold")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, rotation=14, fontsize=8)
        axes[2].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "chart_p1_p3_p4_comparison.png")
        plt.close(fig)

    # Hole-filling 5-method RMSE chart
    h_keys = list(hole_summary.keys())
    h_x = np.arange(len(h_keys))
    fig, ax1 = plt.subplots(figsize=(8.0, 4.2), dpi=300)
    rmses = [hole_summary[k]["rmse_mm"] for k in h_keys]
    maes = [hole_summary[k]["mae_mm"] for k in h_keys]
    w = 0.36
    ax1.bar(h_x - w / 2, rmses, w, label="RMSE (mm)", color="#0ea5e9")
    ax1.bar(h_x + w / 2, maes, w, label="MAE (mm)", color="#10b981")
    ax1.set_xticks(h_x)
    ax1.set_xticklabels(h_keys, fontsize=9)
    ax1.set_ylabel("Depth Reconstruction Error (mm)")
    ax1.set_title("Quantitative Benchmark: 5 Point Cloud Hole-Filling Methods (Known-Z Mask Test)", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "chart_hole_filling_rmse.png")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-csv", type=Path,
        default=PROJECT_ROOT / "landmarks_3d/datasets/pose_250_plan/pose_250_split.csv",
    )
    parser.add_argument(
        "--pose-model", type=Path,
        default=PROJECT_ROOT / "landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/weights/best.pt",
    )
    parser.add_argument(
        "--scene", type=Path,
        default=PROJECT_ROOT / "dobot_cr10a/Assets/Scenes/SampleScene.unity",
    )
    parser.add_argument(
        "--benchmark-json", type=Path,
        default=PROJECT_ROOT / "output_spray_plans/benchmark_p1_p3_p4/benchmark_summary.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "output_spray_plans/report_artifacts",
    )
    parser.add_argument("--ablation-samples", type=int, default=6)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    with args.split_csv.open(newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    ref_row = next(r for r in all_rows if r["sample"] == "pcl_22")
    test_rows = [r for r in all_rows if r["split"] == "test"][: args.ablation_samples]

    camera_origin_m, _, global_to_world, scene_chain = load_unity_scene_frames(str(args.scene))
    mapping = unity_scene_transform_mm(camera_origin_m, global_to_world)
    ik_solver = DobotCR10AKinematics(scene_chain=scene_chain)
    tcp_local_rotation = transform_matrix(*scene_chain["tcp"])[:3, :3]

    extractor = PantsLandmarks3D()
    pose_model = YOLO(str(args.pose_model))

    print("[1/4] Running 5-method Point Cloud Hole-Filling RMSE Benchmark...")
    hole_summary = benchmark_5_hole_filling_methods([Path(r["ply"]) for r in test_rows], extractor)

    print("[2/4] Running Vertical Standing Mannequin 6-DOF Reachability Check...")
    mannequin_summary = evaluate_vertical_mannequin_reachability(
        ik_solver, tcp_local_rotation, args.output / "chart_vertical_mannequin_reachability.png"
    )

    print("[3/4] Running PDF Page 11 Ablation Studies (2D vs 2.5D, P4 Landmark vs PCA, Geometry vs YOLO vs Refined YOLO)...")
    ref_xyz, ref_bgr, _ = extractor.detector.load_ply(ref_row["ply"])
    ref_plane = extractor.detector.fit_dominant_plane(ref_xyz)
    ref_mask, _ = extractor.detector.segment_pants(ref_xyz, ref_bgr, ref_plane)
    ref_gt = json.loads(Path(ref_row["json"]).read_text(encoding="utf-8"))["landmarks"]
    ref_path = generate_p1_zigzag(ref_mask, ref_xyz, extractor, spacing_mm=25.0, inset_mm=8.0, waypoint_mm=25.0)
    p3_tpl = create_p3_template(ref_gt, extractor.LANDMARK_NAMES, ref_path)

    ablation_2d_ed, ablation_2d_eth, ablation_25d_ed, ablation_25d_eth = [], [], [], []
    ablation_p4_lm, ablation_p4_pca = [], []
    lm_err_geom, lm_err_yolo, lm_err_refined = [], [], []
    p3_geo_geom, p3_geo_yolo, p3_geo_refined = [], [], []

    for row in test_rows:
        xyz, bgr, _ = extractor.detector.load_ply(row["ply"])
        plane = extractor.detector.fit_dominant_plane(xyz)
        mask, height = extractor.detector.segment_pants(xyz, bgr, plane)
        gt_lm = json.loads(Path(row["json"]).read_text(encoding="utf-8"))["landmarks"]
        gt_path = warp_p3_template(p3_tpl, gt_lm, mask, xyz, extractor)
        gt_pts = extract_spray_points_3d(gt_path)

        # Landmark ablation: Geometry vs Raw YOLO vs Contour-Refined YOLO
        geom_lm = extractor.extract_landmarks(xyz, bgr, mask, height, plane)
        yolo_lm, _ = predict_landmarks(pose_model, extractor, xyz, bgr, mask, plane, imgsz=640, conf=0.10, device=args.device, refine_contour=False)
        ref_yolo_lm, _ = predict_landmarks(pose_model, extractor, xyz, bgr, mask, plane, imgsz=640, conf=0.10, device=args.device, refine_contour=True)

        for lm_dict, err_bucket, p3_bucket in (
            (geom_lm, lm_err_geom, p3_geo_geom),
            (yolo_lm, lm_err_yolo, p3_geo_yolo),
            (ref_yolo_lm, lm_err_refined, p3_geo_refined),
        ):
            if lm_dict:
                errs = [
                    float(np.linalg.norm(np.asarray(lm_dict[n]["coord_3d_mm"]) - np.asarray(gt_lm[n]["coord_3d_mm"])))
                    for n in extractor.LANDMARK_NAMES
                ]
                err_bucket.append(float(np.mean(errs)))
                p3_p = warp_p3_template(p3_tpl, lm_dict, mask, xyz, extractor)
                p3_bucket.append(compute_geometric_errors(extract_spray_points_3d(p3_p), gt_pts)["e_geo_mean_mm"])

        # P4 ablation: with landmark init vs PCA-only
        p4_with_lm = register_p4_trajectory(
            ref_path, ref_xyz, ref_mask, xyz, mask, extractor,
            source_landmarks=ref_gt, target_landmarks=yolo_lm,
            landmark_names=extractor.LANDMARK_NAMES, use_landmark_init=True,
        )
        p4_pca = register_p4_trajectory(
            ref_path, ref_xyz, ref_mask, xyz, mask, extractor,
            use_landmark_init=False,
        )
        ablation_p4_lm.append(compute_geometric_errors(extract_spray_points_3d(p4_with_lm), gt_pts)["e_geo_mean_mm"])
        ablation_p4_pca.append(compute_geometric_errors(extract_spray_points_3d(p4_pca), gt_pts)["e_geo_mean_mm"])

        # 2D flat (fixed Z = median garment Z, fixed_down) vs 2.5D (true Z + normal_clamped)
        p1 = generate_p1_zigzag(mask, xyz, extractor, spacing_mm=25.0, inset_mm=8.0, waypoint_mm=25.0)
        wps = p1["waypoints"]
        cam_pts = np.asarray([[w["x_mm"], w["y_mm"], w["z_mm"]] for w in wps], dtype=np.float64)
        cam_nrms = np.asarray([[w["normal_x"], w["normal_y"], w["normal_z"]] for w in wps], dtype=np.float64)
        spray_flags = [bool(w["spray_on"]) for w in wps]
        seg_ids = [int(w["segment_id"]) for w in wps]
        r_pts = apply_points(cam_pts, mapping, allow_reflection=True)
        r_nrms = apply_normals(cam_nrms, mapping, allow_reflection=True)

        kin_25d = evaluate_ik_and_safety(
            r_pts, r_nrms, spray_flags, seg_ids, ik_solver, tcp_local_rotation,
            standoff_mm=120.0, max_tilt_deg=25.0, orientation_mode="normal_clamped",
        )
        # 2D baseline: assumes flat constant Z (median) and fixed vertical gun
        r_pts_flat = r_pts.copy()
        r_pts_flat[:, 2] = float(np.median(r_pts[:, 2]))
        e_d_2d = float(np.mean(np.abs(r_pts_flat[:, 2] - r_pts[:, 2])))
        kin_2d = evaluate_ik_and_safety(
            r_pts, r_nrms, spray_flags, seg_ids, ik_solver, tcp_local_rotation,
            standoff_mm=120.0, max_tilt_deg=0.0, orientation_mode="fixed_down",
        )
        ablation_2d_ed.append(e_d_2d)
        ablation_2d_eth.append(kin_2d["e_theta_mean_deg"])
        ablation_25d_ed.append(kin_25d["e_d_mean_mm"])
        ablation_25d_eth.append(kin_25d["e_theta_mean_deg"])

    ablation_summary = {
        "input_2d_vs_25d": {
            "2D_flat_fixed_down": {"e_d_mean_mm": round(float(np.mean(ablation_2d_ed)), 2), "e_theta_mean_deg": round(float(np.mean(ablation_2d_eth)), 2)},
            "2.5D_true_Z_normal_clamped": {"e_d_mean_mm": round(float(np.mean(ablation_25d_ed)), 3), "e_theta_mean_deg": round(float(np.mean(ablation_25d_eth)), 2)},
        },
        "p4_init_ablation": {
            "P4_with_landmark_init_e_geo_mm": round(float(np.mean(ablation_p4_lm)), 2),
            "P4_PCA_only_e_geo_mm": round(float(np.mean(ablation_p4_pca)), 2),
        },
        "landmark_source_ablation": {
            "Geometry_Extractor": {"lm_3d_err_mm": round(float(np.mean(lm_err_geom)), 2), "p3_e_geo_mm": round(float(np.mean(p3_geo_geom)), 2)},
            "YOLO_Pose_Raw": {"lm_3d_err_mm": round(float(np.mean(lm_err_yolo)), 2), "p3_e_geo_mm": round(float(np.mean(p3_geo_yolo)), 2)},
            "YOLO_Pose_Contour_Refined": {"lm_3d_err_mm": round(float(np.mean(lm_err_refined)), 2), "p3_e_geo_mm": round(float(np.mean(p3_geo_refined)), 2)},
        },
        "hole_filling_5_methods": hole_summary,
        "vertical_mannequin_reachability": mannequin_summary,
    }

    print("[4/4] Generating 300-DPI Report Charts & Markdown Tables...")
    plot_benchmark_and_hole_charts(args.benchmark_json, hole_summary, args.output)
    (args.output / "ablation_summary.json").write_text(
        json.dumps(ablation_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md = [
        "# Báo cáo Ablation, Đánh giá 5 PP Vá Lỗ Point Cloud & Tầm với Khuôn Đứng CR10A",
        "",
        "## 1. Ablation: Đầu vào 2D phẳng vs 2.5D (Z thật + Pháp tuyến 3D)",
        "| Cấu hình | Sai số khoảng cách E_d (mm) | Sai số góc súng E_θ (°) |",
        "|---|---:|---:|",
        f"| 2D phẳng + súng cắm đứng (`fixed_down`) | {ablation_summary['input_2d_vs_25d']['2D_flat_fixed_down']['e_d_mean_mm']:.2f} | {ablation_summary['input_2d_vs_25d']['2D_flat_fixed_down']['e_theta_mean_deg']:.2f} |",
        f"| **2.5D Z thật + xoay pháp tuyến (`θmax=25°`)** | **{ablation_summary['input_2d_vs_25d']['2.5D_true_Z_normal_clamped']['e_d_mean_mm']:.3f}** | **{ablation_summary['input_2d_vs_25d']['2.5D_true_Z_normal_clamped']['e_theta_mean_deg']:.2f}** |",
        "",
        "## 2. Ablation: P4 có khởi tạo mốc vs P4 PCA thuần",
        "| Biến thể P4 | E_geo trung bình (mm) |",
        "|---|---:|",
        f"| P4 khởi tạo bằng 12 mốc + ICP + TPS | {ablation_summary['p4_init_ablation']['P4_with_landmark_init_e_geo_mm']:.2f} |",
        f"| P4 chỉ khởi tạo bằng PCA + ICP + TPS | {ablation_summary['p4_init_ablation']['P4_PCA_only_e_geo_mm']:.2f} |",
        "",
        "## 3. Ablation: Nguồn 12 mốc (Hình học vs YOLO-Pose vs YOLO + Bám biên Contour)",
        "| Nguồn mốc | Sai số 12 mốc 3D (mm) | Sai số quỹ đạo P3 E_geo (mm) |",
        "|---|---:|---:|",
        f"| Trích xuất hình học (Geometry) | {ablation_summary['landmark_source_ablation']['Geometry_Extractor']['lm_3d_err_mm']:.2f} | {ablation_summary['landmark_source_ablation']['Geometry_Extractor']['p3_e_geo_mm']:.2f} |",
        f"| YOLO-Pose gốc | {ablation_summary['landmark_source_ablation']['YOLO_Pose_Raw']['lm_3d_err_mm']:.2f} | {ablation_summary['landmark_source_ablation']['YOLO_Pose_Raw']['p3_e_geo_mm']:.2f} |",
        f"| YOLO-Pose + Tinh chỉnh bám biên | {ablation_summary['landmark_source_ablation']['YOLO_Pose_Contour_Refined']['lm_3d_err_mm']:.2f} | {ablation_summary['landmark_source_ablation']['YOLO_Pose_Contour_Refined']['p3_e_geo_mm']:.2f} |",
        "",
        "## 4. Định lượng 5 Phương pháp Vá Lỗ Point Cloud (Che thử ô 34×34 đã biết Z thật)",
        "| Phương pháp | RMSE (mm) | MAE (mm) | P95 (mm) | Thời gian / ô (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m_name, st in hole_summary.items():
        md.append(f"| {m_name} | {st['rmse_mm']:.3f} | {st['mae_mm']:.3f} | {st['p95_mm']:.3f} | {st['mean_patch_ms']:.2f} |")

    md.extend([
        "",
        "## 5. Phân tích tầm với Dobot CR10A 6-DOF trên Khuôn Đứng 3D (Trả lời Phản biện #8)",
        f"- Khuôn chân đứng đặt tại `X = 700 mm`, chiều cao `Z = 220–920 mm`, góc bao quanh ống chân `±65°`, khoảng cách súng `d = 120 mm`.",
        f"- **Tỷ lệ tư thế khả thi (IK + Giới hạn khớp CR10A):** **`{mannequin_summary['reachability_percent']:.1f}%`** (`{mannequin_summary['feasible_poses']}/{mannequin_summary['total_grid_poses']}` tư thế), góc bao đạt tới **`±{mannequin_summary['max_feasible_wrap_angle_deg']:.0f}°`**.",
        f"- So sánh: cấu hình súng cắm thẳng đứng (3–4 DOF) có sai số góc tới `90°` (không thể phun lên khuôn đứng) → chứng minh sự cần thiết của cobot **6 bậc tự do**.",
    ])
    (args.output / "ablation_and_report_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[+] DONE! Saved all report artifacts & 300-DPI charts to {args.output}")


if __name__ == "__main__":
    main()
