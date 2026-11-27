"""Unit tests for Method P4 (ICP + TPS), spray standoff & normal clamping,
Gaussian deposition T(x), and the 100-point decision matrix.
"""

from __future__ import annotations

import math
import numpy as np

from landmarks_3d.evaluation_metrics import (
    compute_decision_matrix,
    compute_geometric_errors,
    simulate_gaussian_deposition,
)
from landmarks_3d.p4_registration import (
    apply_tps_3d,
    fit_tps_3d,
    kabsch_rigid_transform,
    register_p4_trajectory,
    rigid_icp_3d,
)
from robot_pipeline.solve_ik_cr10a import (
    apply_spray_standoff,
    clamp_normal_tilt,
    smooth_normals_along_path,
)


def test_clamp_normal_tilt_and_standoff():
    # 60-degree tilted normal should be clamped to 25 degrees from +Z
    n_tilted = np.array([math.sin(math.radians(60.0)), 0.0, math.cos(math.radians(60.0))])
    clamped = clamp_normal_tilt(n_tilted, max_tilt_deg=25.0)
    angle_deg = math.degrees(math.acos(np.clip(clamped[2], -1.0, 1.0)))
    assert abs(angle_deg - 25.0) < 1e-6

    # Standoff translates points exactly by d along unit normal
    pts = np.array([[100.0, 200.0, 50.0], [120.0, 210.0, 55.0]])
    nrms = np.array([[0.0, 0.0, 1.0], clamped])
    shifted = apply_spray_standoff(pts, nrms, standoff_mm=120.0)
    assert np.allclose(np.linalg.norm(shifted - pts, axis=1), 120.0, atol=1e-6)

    # Smoothing preserves unit length
    sm = smooth_normals_along_path(nrms, segment_ids=[0, 0], window=3)
    assert np.allclose(np.linalg.norm(sm, axis=1), 1.0, atol=1e-6)


def test_rigid_icp_and_tps_3d_recovery():
    from landmarks_3d.p4_registration import pca_coarse_init

    rng = np.random.default_rng(42)
    src = np.column_stack([
        rng.uniform(-220.0, 220.0, size=240),
        rng.uniform(-75.0, 75.0, size=240),
        rng.uniform(-5.0, 5.0, size=240),
    ])

    theta = math.radians(18.0)
    R_true = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    t_true = np.array([35.0, -22.0, 10.0])
    dst = src @ R_true.T + t_true

    R_init, t_init = pca_coarse_init(src, dst)
    R_est, t_est, rmse, _ = rigid_icp_3d(
        src, dst, init_R=R_init, init_t=t_init, max_iter=40, trim_quantile=0.95
    )
    assert rmse < 1.0
    assert np.linalg.norm(t_est - t_true) < 2.0

    # Non-rigid TPS should accurately capture anisotropic scaling (size change)
    ctrl_src = src[:30]
    ctrl_dst = ctrl_src * np.array([1.15, 0.92, 1.0]) + np.array([10.0, -5.0, 2.0])
    tps = fit_tps_3d(ctrl_src, ctrl_dst, reg=1.0)
    pred_test = apply_tps_3d(src[30:60], tps)
    true_test = src[30:60] * np.array([1.15, 0.92, 1.0]) + np.array([10.0, -5.0, 2.0])
    assert float(np.mean(np.linalg.norm(pred_test - true_test, axis=1))) < 1.5


def test_gaussian_deposition_and_decision_matrix():
    h, w = 200, 200
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[30:170, 30:170] = 255
    yy, xx = np.indices((h, w))
    xyz = np.dstack([xx * 0.5, yy * 0.5, np.full((h, w), 1500.0)])

    # Build a synthetic zigzag path inside mask
    waypoints = []
    seg_id = 0
    for row in range(45, 160, 25):
        pts = [(col, row) for col in range(45, 160, 10)]
        waypoints.append({
            "pixel_u": pts[0][0], "pixel_v": pts[0][1], "spray_on": False, "segment_id": seg_id,
            "x_mm": pts[0][0] * 0.5, "y_mm": pts[0][1] * 0.5, "z_mm": 1500.0,
            "normal_x": 0.0, "normal_y": 0.0, "normal_z": -1.0,
        })
        for u, v in pts:
            waypoints.append({
                "pixel_u": u, "pixel_v": v, "spray_on": True, "segment_id": seg_id,
                "x_mm": u * 0.5, "y_mm": v * 0.5, "z_mm": 1500.0,
                "normal_x": 0.0, "normal_y": 0.0, "normal_z": -1.0,
            })
        seg_id += 1

    dep = simulate_gaussian_deposition(
        {"waypoints": waypoints, "spacing_mm": 12.5},
        mask, xyz, mm_per_pixel=0.5, sigma_mm=6.25, grid_step=4, target_mode="uniform",
    )
    assert dep["coverage_percent"] > 75.0
    assert dep["overspray_percent"] < 25.0
    assert dep["e_t_rms_percent"] < 60.0

    # Verify geometric error returns 0 for identical trajectories
    pts3d = np.array([[w["x_mm"], w["y_mm"], w["z_mm"]] for w in waypoints if w["spray_on"]])
    geo_zero = compute_geometric_errors(pts3d, pts3d)
    assert geo_zero["e_geo_mean_mm"] == 0.0
    assert geo_zero["e_geo_hausdorff_mm"] == 0.0

    # Decision matrix selects clearly superior method
    summaries = {
        "P1": {
            "e_t_rms_percent": 45.0, "coverage_percent": 82.0, "overspray_percent": 14.0,
            "e_geo_mean_mm": 14.0, "e_geo_p95_mm": 22.0, "e_d_mean_mm": 0.2,
            "e_theta_mean_deg": 4.0, "r_drop_mm": 4.0, "feasible_percent": 100.0,
            "v_cv_percent": 5.0, "t_cycle_s": 22.0, "t_gen_s": 1.0,
        },
        "P4": {
            "e_t_rms_percent": 20.0, "coverage_percent": 94.0, "overspray_percent": 5.0,
            "e_geo_mean_mm": 3.5, "e_geo_p95_mm": 6.0, "e_d_mean_mm": 0.1,
            "e_theta_mean_deg": 2.5, "r_drop_mm": 1.0, "feasible_percent": 100.0,
            "v_cv_percent": 3.0, "t_cycle_s": 20.0, "t_gen_s": 3.5,
        },
    }
    decision = compute_decision_matrix(summaries)
    assert decision["winner"] == "P4"
    assert decision["scores"]["P4"]["hard_gates"]["all_passed"] is True
    assert decision["scores"]["P1"]["hard_gates"]["all_passed"] is False
