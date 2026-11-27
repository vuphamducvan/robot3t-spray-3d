"""Quantitative evaluation metrics, Gaussian spray deposition simulator T(x),
paired Wilcoxon test, and 100-point decision matrix matching the report specification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon


def extract_spray_points_3d(path_bundle) -> np.ndarray:
    """Return (N, 3) array of 3D coordinates for waypoints with spray_on=True."""
    pts = [
        [float(wp["x_mm"]), float(wp["y_mm"]), float(wp["z_mm"])]
        for wp in path_bundle.get("waypoints", [])
        if wp.get("spray_on", True)
    ]
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def compute_geometric_errors(pred_pts_mm: np.ndarray, gt_pts_mm: np.ndarray) -> Dict[str, float]:
    """Compute E_geo (mean, P95, symmetric Hausdorff in mm) between 3D trajectories."""
    pred = np.asarray(pred_pts_mm, dtype=np.float64)
    gt = np.asarray(gt_pts_mm, dtype=np.float64)
    if len(pred) == 0 or len(gt) == 0:
        return {
            "e_geo_mean_mm": float("nan"),
            "e_geo_p95_mm": float("nan"),
            "e_geo_hausdorff_mm": float("nan"),
        }
    gt_tree = cKDTree(gt)
    pred_tree = cKDTree(pred)
    d_p2g, _ = gt_tree.query(pred)
    d_g2p, _ = pred_tree.query(gt)
    return {
        "e_geo_mean_mm": float(np.mean(d_p2g)),
        "e_geo_p95_mm": float(np.percentile(d_p2g, 95)),
        "e_geo_hausdorff_mm": float(max(np.max(d_p2g), np.max(d_g2p))),
    }


def build_target_density_map(
    garment_mask: np.ndarray,
    grid_step: int = 8,
    mode: str = "denim_fade",
    inset_px: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build region mask R and target normalized spray density map T*(x) on a metric grid."""
    h, w = garment_mask.shape
    work = (garment_mask > 0).astype(np.uint8) * 255
    if inset_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset_px + 1, 2 * inset_px + 1))
        eroded = cv2.erode(work, k)
        if cv2.countNonZero(eroded) > 500:
            work = eroded

    sub_mask = (work[::grid_step, ::grid_step] > 0)
    if mode == "uniform":
        t_star = sub_mask.astype(np.float64)
        return sub_mask, t_star

    # Realistic denim PP fade: stronger in garment interior (distance transform), softer near border
    dist = cv2.distanceTransform(work, cv2.DIST_L2, 5)[::grid_step, ::grid_step].astype(np.float64)
    if np.any(sub_mask):
        max_d = max(float(np.percentile(dist[sub_mask], 95)), 1e-6)
        norm_d = np.clip(dist / max_d, 0.0, 1.0)
        # Smooth interior-to-border fade in [0.45, 1.25], normalized to mean 1.0 inside R
        t_star = np.where(sub_mask, 0.45 + 0.80 * np.sqrt(norm_d), 0.0)
        mean_val = float(np.mean(t_star[sub_mask]))
        if mean_val > 1e-6:
            t_star = np.where(sub_mask, t_star / mean_val, 0.0)
    else:
        t_star = np.zeros_like(dist)
    return sub_mask, t_star


def simulate_gaussian_deposition(
    path_bundle,
    garment_mask: np.ndarray,
    xyz: np.ndarray,
    mm_per_pixel: float = 0.52,
    sigma_mm: float = 12.5,
    flow_rate_q: float = 1.0,
    tcp_speed_mm_s: float = 180.0,
    standoff_mm: float = 120.0,
    grid_step: int = 8,
    target_mode: str = "denim_fade",
) -> Dict[str, object]:
    """
    Simulate 2.5D Gaussian spray deposition T(x) along all spray_on=True segments:
        T_perp(y) = Q / (sqrt(2*pi) * sigma * v) * exp(-y^2 / (2 * sigma^2))
    with incidence angle cos(theta) attenuation, then compute E_T, C (coverage), and O (overspray).
    """
    h, w = garment_mask.shape
    region_r, t_star = build_target_density_map(
        garment_mask, grid_step=grid_step, mode=target_mode,
        inset_px=max(1, int(round(5.0 / max(mm_per_pixel, 1e-3)))),
    )
    gh, gw = region_r.shape
    cell_mm = float(grid_step) * float(mm_per_pixel)
    yy_g, xx_g = np.indices((gh, gw), dtype=np.float64)
    grid_u = xx_g * grid_step
    grid_v = yy_g * grid_step

    # Collect spray-on sub-samples along segments
    waypoints = path_bundle.get("waypoints", [])
    deposition = np.zeros((gh, gw), dtype=np.float64)
    sigma_px = max(float(sigma_mm) / max(float(mm_per_pixel), 1e-3), 1.0)
    inv_two_sigma_sq = 1.0 / (2.0 * float(sigma_mm) ** 2)
    # Normalization constant per unit arc length ds so single straight pass has cross-section Q / (sqrt(2*pi)*sigma*v)
    coeff = float(flow_rate_q) / (2.0 * math.pi * (float(sigma_mm) ** 2) * max(float(tcp_speed_mm_s), 1.0))
    radius_cells = int(math.ceil(3.0 * sigma_px / grid_step)) + 1

    for a, b in zip(waypoints, waypoints[1:]):
        if not (a.get("spray_on", False) and b.get("spray_on", False)):
            continue
        if a.get("segment_id", 0) != b.get("segment_id", 0):
            continue
        ua, va = float(a["pixel_u"]), float(a["pixel_v"])
        ub, vb = float(b["pixel_u"]), float(b["pixel_v"])
        pa = np.array([float(a["x_mm"]), float(a["y_mm"]), float(a["z_mm"])], dtype=np.float64)
        pb = np.array([float(b["x_mm"]), float(b["y_mm"]), float(b["z_mm"])], dtype=np.float64)
        seg_len_mm = float(np.linalg.norm(pb - pa))
        if seg_len_mm < 1e-4:
            continue

        # Incidence angle cosine (surface normal vs camera/vertical axis)
        na = np.array([
            float(a.get("normal_x", 0.0)),
            float(a.get("normal_y", 0.0)),
            float(a.get("normal_z", -1.0)),
        ], dtype=np.float64)
        n_len = float(np.linalg.norm(na))
        cos_inc = abs(na[2]) / n_len if n_len > 1e-9 else 1.0
        cos_inc = float(np.clip(cos_inc, 0.5, 1.0))

        n_steps = max(1, int(math.ceil(seg_len_mm / max(cell_mm, 3.0))))
        ds_mm = seg_len_mm / n_steps
        ts = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps

        for t in ts:
            u = ua + t * (ub - ua)
            v = va + t * (vb - va)
            gu = int(round(u / grid_step))
            gv = int(round(v / grid_step))
            x0 = max(0, gu - radius_cells)
            x1 = min(gw, gu + radius_cells + 1)
            y0 = max(0, gv - radius_cells)
            y1 = min(gh, gv + radius_cells + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            du_mm = (grid_u[y0:y1, x0:x1] - u) * mm_per_pixel
            dv_mm = (grid_v[y0:y1, x0:x1] - v) * mm_per_pixel
            r2 = du_mm * du_mm + dv_mm * dv_mm
            deposition[y0:y1, x0:x1] += coeff * ds_mm * cos_inc * np.exp(-r2 * inv_two_sigma_sq)

    total_spray = float(np.sum(deposition))
    if np.any(region_r) and total_spray > 1e-12:
        # Scale simulated deposition to match nominal mean dose (equivalent to calibrating Q for this gun)
        mean_in_r = float(np.mean(deposition[region_r]))
        t_norm = deposition / mean_in_r if mean_in_r > 1e-12 else deposition
        diff_r = t_norm[region_r] - t_star[region_r]
        mean_t_star = max(float(np.mean(t_star[region_r])), 1e-9)
        e_t_rms_percent = float(np.sqrt(np.mean(diff_r ** 2)) / mean_t_star * 100.0)
        coverage_percent = float(np.mean(t_norm[region_r] >= 0.5 * t_star[region_r]) * 100.0)
        overspray_percent = float(np.sum(deposition[~region_r]) / total_spray * 100.0)
    else:
        t_norm = deposition
        e_t_rms_percent = 100.0
        coverage_percent = 0.0
        overspray_percent = 100.0

    # Predicted ripple metric from PDF Page 6: Delta_T / T_bar = 2 * exp(-2*pi^2*sigma^2 / s^2)
    spacing_mm = float(path_bundle.get("spacing_mm", 25.0))
    theoretical_ripple_pct = float(
        2.0 * math.exp(-2.0 * (math.pi ** 2) * (sigma_mm ** 2) / max(spacing_mm ** 2, 1e-6)) * 100.0
    )

    return {
        "e_t_rms_percent": e_t_rms_percent,
        "coverage_percent": coverage_percent,
        "overspray_percent": overspray_percent,
        "theoretical_ripple_percent": theoretical_ripple_pct,
        "sigma_mm": float(sigma_mm),
        "deposition_map": t_norm,
        "target_map": t_star,
        "region_mask": region_r,
    }


def _normalize_lower_better(value: float, target: float, worst: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if worst <= target:
        return 100.0 if value <= target else 0.0
    score = (worst - value) / (worst - target)
    return float(100.0 * np.clip(score, 0.0, 1.0))


def _normalize_higher_better(value: float, target: float, worst: float) -> float:
    if not np.isfinite(value):
        return 0.0
    if target <= worst:
        return 100.0 if value >= target else 0.0
    score = (value - worst) / (target - worst)
    return float(100.0 * np.clip(score, 0.0, 1.0))


DEFAULT_DECISION_WEIGHTS = {
    "spray_quality": 0.30,    # E_T, C, O
    "geometry": 0.20,         # E_geo, E_d, E_theta
    "robustness": 0.15,       # R_drop, E_geo_p95
    "feasibility_cycle": 0.15,  # F, V_cv, t_cycle
    "speed_setup": 0.10,      # t_gen
    "maintainability": 0.10,  # engineering score 1..5
}

DEFAULT_MAINTAINABILITY_SCORES = {
    "P1": 4.8,     # Rất dễ cài, không cần mẫu
    "P3": 4.2,     # Nhanh, dễ giải thích, kỹ sư chỉnh được mốc
    "P4": 3.4,     # Thêm ICP/TPS và kiểm định độ tin cậy
    "P3_P4": 3.6,  # Kết hợp P3 khởi tạo + P4 tinh chỉnh
}


def compute_decision_matrix(
    method_summaries: Dict[str, Dict[str, float]],
    per_sample_records: Optional[Dict[str, List[Dict[str, float]]]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Compute the 2-step decision matrix from PDF Pages 11-12:
    - Step 1: Hard threshold checks (F >= 95%, E_geo_mean <= 5 mm, E_geo_p95 <= 8 mm, t_gen <= 60 s).
    - Step 2: Weighted 0-100 score across the 6 criterion groups + sensitivity check (+-10% weights)
      + paired Wilcoxon signed-rank tests between methods.
    """
    w = dict(DEFAULT_DECISION_WEIGHTS if weights is None else weights)
    w_sum = sum(w.values())
    w = {k: v / w_sum for k, v in w.items()}

    def score_all(weight_map):
        out = {}
        for name, m in method_summaries.items():
            # Group 1: Spray quality (E_T, C, O)
            s_et = _normalize_lower_better(m["e_t_rms_percent"], target=10.0, worst=80.0)
            s_c = _normalize_higher_better(m["coverage_percent"], target=95.0, worst=40.0)
            s_o = _normalize_lower_better(m["overspray_percent"], target=3.0, worst=35.0)
            g_spray = (s_et + s_c + s_o) / 3.0

            # Group 2: Geometric accuracy (E_geo, E_d, E_theta)
            s_geo = _normalize_lower_better(m["e_geo_mean_mm"], target=3.0, worst=30.0)
            s_ed = _normalize_lower_better(m["e_d_mean_mm"], target=0.5, worst=10.0)
            s_eth = _normalize_lower_better(m["e_theta_mean_deg"], target=2.0, worst=25.0)
            g_geom = (s_geo + s_ed + s_eth) / 3.0

            # Group 3: Robustness (R_drop, E_geo_p95)
            s_rdrop = _normalize_lower_better(m["r_drop_mm"], target=0.0, worst=20.0)
            s_p95 = _normalize_lower_better(m["e_geo_p95_mm"], target=5.0, worst=40.0)
            g_robust = (s_rdrop + s_p95) / 2.0

            # Group 4: Feasibility & cycle (F, V_cv, t_cycle)
            s_f = _normalize_higher_better(m["feasible_percent"], target=100.0, worst=70.0)
            s_vcv = _normalize_lower_better(m["v_cv_percent"], target=2.0, worst=30.0)
            s_cyc = _normalize_lower_better(m["t_cycle_s"], target=10.0, worst=60.0)
            g_feas = (s_f + s_vcv + s_cyc) / 3.0

            # Group 5: Generation speed (t_gen)
            g_speed = _normalize_lower_better(m["t_gen_s"], target=1.0, worst=60.0)

            # Group 6: Maintainability (1..5 -> 0..100)
            maint_1_5 = float(m.get("maintainability_score_1_5", DEFAULT_MAINTAINABILITY_SCORES.get(name, 3.5)))
            g_maint = _normalize_higher_better(maint_1_5, target=5.0, worst=1.0)

            total = (
                weight_map["spray_quality"] * g_spray
                + weight_map["geometry"] * g_geom
                + weight_map["robustness"] * g_robust
                + weight_map["feasibility_cycle"] * g_feas
                + weight_map["speed_setup"] * g_speed
                + weight_map["maintainability"] * g_maint
            )

            gate_f = bool(m["feasible_percent"] >= 95.0)
            gate_geo = bool(m["e_geo_mean_mm"] <= 5.0 and m["e_geo_p95_mm"] <= 8.0)
            gate_tgen = bool(m["t_gen_s"] <= 60.0)

            out[name] = {
                "hard_gates": {
                    "feasible_ge_95": gate_f,
                    "e_geo_within_5_and_8_mm": gate_geo,
                    "t_gen_le_60s": gate_tgen,
                    "all_passed": bool(gate_f and gate_geo and gate_tgen),
                },
                "group_scores": {
                    "spray_quality": round(g_spray, 2),
                    "geometry": round(g_geom, 2),
                    "robustness": round(g_robust, 2),
                    "feasibility_cycle": round(g_feas, 2),
                    "speed_setup": round(g_speed, 2),
                    "maintainability": round(g_maint, 2),
                },
                "total_score_100": round(total, 2),
            }
        return out

    baseline_scores = score_all(w)
    ranked = sorted(baseline_scores.items(), key=lambda kv: kv[1]["total_score_100"], reverse=True)
    baseline_winner = ranked[0][0] if ranked else None

    # Sensitivity check (+-10 percentage points per group)
    sensitivity = []
    for group_key in w:
        for delta in (-0.10, 0.10):
            tweaked = dict(w)
            tweaked[group_key] = max(0.01, tweaked[group_key] + delta)
            s_tot = sum(tweaked.values())
            tweaked = {k: v / s_tot for k, v in tweaked.items()}
            res = score_all(tweaked)
            top = max(res.items(), key=lambda kv: kv[1]["total_score_100"])[0]
            sensitivity.append({
                "group": group_key,
                "delta": delta,
                "winner": top,
                "changed": top != baseline_winner,
            })

    # Paired Wilcoxon tests on E_geo and E_T across common samples
    wilcoxon_tests = {}
    if per_sample_records:
        names = list(per_sample_records.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                m1, m2 = names[i], names[j]
                pair_key = f"{m1}_vs_{m2}"
                wilcoxon_tests[pair_key] = {}
                for metric in ("e_geo_mean_mm", "e_t_rms_percent"):
                    v1 = np.asarray([r[metric] for r in per_sample_records[m1]], dtype=np.float64)
                    v2 = np.asarray([r[metric] for r in per_sample_records[m2]], dtype=np.float64)
                    n_common = min(len(v1), len(v2))
                    if n_common >= 5:
                        diff = v1[:n_common] - v2[:n_common]
                        if np.all(np.abs(diff) < 1e-9):
                            stat, p_val = 0.0, 1.0
                        else:
                            stat, p_val = wilcoxon(v1[:n_common], v2[:n_common])
                        wilcoxon_tests[pair_key][metric] = {
                            "statistic": float(stat),
                            "p_value": float(p_val),
                            "significant_alpha_0_05": bool(p_val < 0.05),
                        }

    return {
        "weights": w,
        "scores": baseline_scores,
        "ranking": [name for name, _ in ranked],
        "winner": baseline_winner,
        "sensitivity_checks": sensitivity,
        "rank_stable_under_10pct_shift": all(not item["changed"] for item in sensitivity),
        "wilcoxon_tests": wilcoxon_tests,
    }
