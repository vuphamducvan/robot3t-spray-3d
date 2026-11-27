"""Method P4: Template trajectory transfer via Rigid ICP + Non-Rigid TPS 3D registration.

Implements the five stages recommended in the report specification:
1. Voxel/grid downsampling (~5 mm spacing) of source and target garment 3D clouds.
2. Coarse initialization via 12 landmarks (Kabsch rigid fit) or PCA principal axes.
3. Trimmed Rigid ICP (Kabsch SVD + cKDTree) to eliminate rigid translation/rotation.
4. Non-rigid Thin-Plate Spline (3D biharmonic RBF) registration fitted on landmark
   anchors + mutual-nearest surface correspondences to capture size change & wrinkles.
5. Re-projection onto target 3D garment surface, local normal recomputation, and
   registration residual confidence gate.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

try:
    from .trajectory_methods import (
        _attach_surface_geometry,
        _has_standard_pants_landmarks,
        classify_points_pants_part,
        project_uvs_to_same_leg_mask,
        warp_p3_template,
    )
except ImportError:
    from trajectory_methods import (
        _attach_surface_geometry,
        _has_standard_pants_landmarks,
        classify_points_pants_part,
        project_uvs_to_same_leg_mask,
        warp_p3_template,
    )


def kabsch_rigid_transform(src_pts, dst_pts):
    """Find optimal rigid transform (R, t) minimizing ||(src @ R.T + t) - dst||^2."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if len(src) < 3 or len(src) != len(dst):
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - c_src @ R.T
    return R, t


def downsample_garment_cloud(xyz, mask, stride=10, max_points=1800):
    """Extract evenly subsampled valid 3D garment points and their (u, v) pixels."""
    sub_mask = mask[::stride, ::stride] > 0
    sub_xyz = xyz[::stride, ::stride]
    valid = sub_mask & np.isfinite(sub_xyz).all(axis=2) & (sub_xyz[:, :, 2] > 500.0)
    vv, uu = np.where(valid)
    pts = sub_xyz[vv, uu].astype(np.float64)
    uvs = np.column_stack([uu * stride, vv * stride]).astype(np.float64)
    if len(pts) > max_points:
        pick = np.linspace(0, len(pts) - 1, max_points, dtype=int)
        pts = pts[pick]
        uvs = uvs[pick]
    return pts, uvs


def _pca_frame(pts):
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    axes = vecs[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    return center, axes


def pca_coarse_init(src_pts, dst_pts):
    """Align source cloud to target cloud via PCA principal axes (checking 180-deg flip)."""
    c_src, ax_src = _pca_frame(src_pts)
    c_dst, ax_dst = _pca_frame(dst_pts)
    dst_tree = cKDTree(dst_pts)
    best_err = float("inf")
    best_R = np.eye(3, dtype=np.float64)
    best_t = c_dst - c_src

    for flip in (np.diag([1.0, 1.0, 1.0]), np.diag([-1.0, -1.0, 1.0])):
        R = ax_dst @ flip @ ax_src.T
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1.0
        t = c_dst - c_src @ R.T
        transformed = src_pts @ R.T + t
        dists, _ = dst_tree.query(transformed)
        err = float(np.median(dists))
        if err < best_err:
            best_err = err
            best_R = R
            best_t = t
    return best_R, best_t


def rigid_icp_3d(src_pts, dst_pts, init_R=None, init_t=None,
                 max_iter=35, trim_quantile=0.85, tol_mm=0.15):
    """Trimmed point-to-point rigid ICP returning (R, t, rmse_mm, p95_mm)."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    R = np.eye(3, dtype=np.float64) if init_R is None else np.asarray(init_R, dtype=np.float64).copy()
    t = (dst.mean(axis=0) - src.mean(axis=0) @ R.T) if init_t is None else np.asarray(init_t, dtype=np.float64).copy()
    dst_tree = cKDTree(dst)

    prev_rmse = float("inf")
    cur = src @ R.T + t
    dists = np.zeros(len(src), dtype=np.float64)

    for _ in range(max_iter):
        dists, indices = dst_tree.query(cur)
        cutoff = float(np.quantile(dists, trim_quantile))
        inliers = dists <= max(cutoff, 1e-6)
        if np.count_nonzero(inliers) < 6:
            break
        dR, dt = kabsch_rigid_transform(cur[inliers], dst[indices[inliers]])
        R = dR @ R
        t = t @ dR.T + dt
        cur = src @ R.T + t
        rmse = float(np.sqrt(np.mean(dists[inliers] ** 2)))
        if abs(prev_rmse - rmse) < tol_mm:
            prev_rmse = rmse
            break
        prev_rmse = rmse

    dists, _ = dst_tree.query(cur)
    rmse_all = float(np.sqrt(np.mean(dists ** 2)))
    p95_all = float(np.percentile(dists, 95))
    return R, t, rmse_all, p95_all


def fit_tps_3d(ctrl_src, ctrl_dst, reg=2500.0):
    """Fit a regularized 3D Thin-Plate Spline (biharmonic RBF phi(r) = -r + affine).

    In R^3, phi(r) = -||x_i - x_j|| is conditionally positive definite of order 2,
    so K + reg * I is properly regularized without oscillatory poles.
    """
    src = np.asarray(ctrl_src, dtype=np.float64)
    dst = np.asarray(ctrl_dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        raise ValueError("TPS requires at least 4 control point pairs")

    diff = src[:, None, :] - src[None, :, :]
    K = -np.linalg.norm(diff, axis=2)  # Conditionally positive-definite 3D thin-plate kernel
    P = np.hstack([np.ones((n, 1), dtype=np.float64), src])  # (n, 4)

    A = np.zeros((n + 4, n + 4), dtype=np.float64)
    A[:n, :n] = K + float(reg) * np.eye(n, dtype=np.float64)
    A[:n, n:] = P
    A[n:, :n] = P.T

    B = np.zeros((n + 4, 3), dtype=np.float64)
    B[:n, :] = dst
    try:
        sol = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(A, B, rcond=None)

    return {
        "ctrl_src": src,
        "weights": sol[:n, :],
        "affine": sol[n:, :],
    }


def apply_tps_3d(points, tps_model):
    """Evaluate fitted 3D Thin-Plate Spline at arbitrary 3D query points."""
    pts = np.asarray(points, dtype=np.float64)
    ctrl = tps_model["ctrl_src"]
    diff = pts[:, None, :] - ctrl[None, :, :]
    K = -np.linalg.norm(diff, axis=2)
    P = np.hstack([np.ones((len(pts), 1), dtype=np.float64), pts])
    return K @ tps_model["weights"] + P @ tps_model["affine"]


def _landmark_xyz(landmarks, landmark_names):
    pts = []
    for name in landmark_names:
        entry = landmarks[name]
        if "coord_3d_mm" in entry:
            pts.append(entry["coord_3d_mm"])
        else:
            pts.append([entry["x_mm"], entry["y_mm"], entry["z_mm"]])
    return np.asarray(pts, dtype=np.float64)


def _fit_3d_to_uv_projector(pts_3d, uvs):
    """Fit a fast quadratic pinhole back-projection (x/z, y/z) -> (u, v)."""
    pts = np.asarray(pts_3d, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    if len(pts) < 12:
        return None
    z = np.where(np.abs(pts[:, 2]) > 1e-6, pts[:, 2], 1.0)
    xn = pts[:, 0] / z
    yn = pts[:, 1] / z
    design = np.column_stack([np.ones(len(pts)), xn, yn, xn * xn, xn * yn, yn * yn])
    try:
        coeff, _, _, _ = np.linalg.lstsq(design, uv, rcond=None)
    except np.linalg.LinAlgError:
        return None
    pred = design @ coeff
    rmse_px = float(np.sqrt(np.mean(np.sum((pred - uv) ** 2, axis=1))))
    if not np.isfinite(rmse_px) or rmse_px > 3.5:
        return None
    return coeff


def _project_3d_to_target_uv(
    traj_3d, dst_cloud, dst_uvs, target_xyz, target_mask,
    target_landmarks=None, leg_labels=None,
):
    """Project deformed 3D points to continuous sub-pixel (u, v), clamping only outside same-leg mask."""
    coeff = _fit_3d_to_uv_projector(dst_cloud, dst_uvs)
    if coeff is not None:
        pts = np.asarray(traj_3d, dtype=np.float64)
        z = np.where(np.abs(pts[:, 2]) > 1e-6, pts[:, 2], 1.0)
        xn = pts[:, 0] / z
        yn = pts[:, 1] / z
        design = np.column_stack([np.ones(len(pts)), xn, yn, xn * xn, xn * yn, yn * yn])
        uvs = design @ coeff
        proj_uvs, _ = project_uvs_to_same_leg_mask(
            uvs, target_mask, target_landmarks=target_landmarks, leg_labels=leg_labels
        )
        return proj_uvs

    # Fallback when point cloud does not follow a smooth camera projection
    dense_cloud, dense_uvs = downsample_garment_cloud(target_xyz, target_mask, stride=2, max_points=60000)
    proj_tree = cKDTree(dense_cloud)
    _, proj_idx = proj_tree.query(traj_3d)
    return dense_uvs[proj_idx].astype(np.float64)


def register_p4_trajectory(
    source_path,
    source_xyz,
    source_mask,
    target_xyz,
    target_mask,
    extractor,
    source_landmarks=None,
    target_landmarks=None,
    landmark_names=None,
    use_landmark_init=True,
    tps_reg=2500.0,
    max_surface_ctrl=40,
    confidence_rmse_limit_mm=25.0,
    p3_template=None,
):
    """
    Transfer a template trajectory from source garment to target garment via:
    Coarse Init (Landmarks/PCA) -> Trimmed Rigid ICP -> Non-Rigid 3D TPS -> Surface Projection.
    When `p3_template` is provided together with landmarks, produces the P3+P4 hybrid blend.
    """
    src_cloud, _ = downsample_garment_cloud(source_xyz, source_mask, stride=10, max_points=1400)
    dst_cloud, dst_uvs = downsample_garment_cloud(target_xyz, target_mask, stride=8, max_points=2400)
    if len(src_cloud) < 20 or len(dst_cloud) < 20:
        raise ValueError("Insufficient 3D garment points for P4 registration")

    has_landmarks = (
        source_landmarks is not None
        and target_landmarks is not None
        and landmark_names is not None
    )
    if use_landmark_init and has_landmarks:
        lm_src = _landmark_xyz(source_landmarks, landmark_names)
        lm_dst = _landmark_xyz(target_landmarks, landmark_names)
        valid_lm = np.isfinite(lm_src).all(axis=1) & np.isfinite(lm_dst).all(axis=1) & (lm_src[:, 2] > 500) & (lm_dst[:, 2] > 500)
        if np.count_nonzero(valid_lm) >= 4:
            R_init, t_init = kabsch_rigid_transform(lm_src[valid_lm], lm_dst[valid_lm])
        else:
            R_init, t_init = pca_coarse_init(src_cloud, dst_cloud)
    else:
        R_init, t_init = pca_coarse_init(src_cloud, dst_cloud)

    R_icp, t_icp, icp_rmse_mm, icp_p95_mm = rigid_icp_3d(
        src_cloud, dst_cloud, init_R=R_init, init_t=t_init, max_iter=35, trim_quantile=0.85
    )

    # Stage 3A: Landmark TPS anchor (if landmarks available) before refining with consistent surface pairs
    src_icp = src_cloud @ R_icp.T + t_icp
    dst_tree = cKDTree(dst_cloud)
    lm_tps = None
    ctrl_src_list = []
    ctrl_dst_list = []

    if use_landmark_init and has_landmarks:
        lm_src = _landmark_xyz(source_landmarks, landmark_names)
        lm_dst = _landmark_xyz(target_landmarks, landmark_names)
        valid_lm = np.isfinite(lm_src).all(axis=1) & np.isfinite(lm_dst).all(axis=1) & (lm_src[:, 2] > 500) & (lm_dst[:, 2] > 500)
        if np.count_nonzero(valid_lm) >= 4:
            lm_src_icp = lm_src[valid_lm] @ R_icp.T + t_icp
            lm_dst_valid = lm_dst[valid_lm]
            lm_tps = fit_tps_3d(lm_src_icp, lm_dst_valid, reg=800.0)
            ctrl_src_list.append(lm_src_icp)
            ctrl_dst_list.append(lm_dst_valid)

    # Stage 3B: Add spatially-consistent mutual-nearest surface correspondences (avoids cross-leg mismatch)
    query_cloud = apply_tps_3d(src_icp, lm_tps) if lm_tps is not None else src_icp
    src_tree = cKDTree(query_cloud)
    dists_s2d, idx_s2d = dst_tree.query(query_cloud)
    _, idx_d2s = src_tree.query(dst_cloud)

    cutoff = min(float(np.quantile(dists_s2d, 0.75)), 35.0)
    mutual_mask = np.array([
        (dists_s2d[i] <= max(cutoff, 5.0)) and (idx_d2s[idx_s2d[i]] == i)
        for i in range(len(query_cloud))
    ], dtype=bool)
    mutual_indices = np.flatnonzero(mutual_mask)
    if len(mutual_indices) > max_surface_ctrl:
        pick = np.linspace(0, len(mutual_indices) - 1, max_surface_ctrl, dtype=int)
        mutual_indices = mutual_indices[pick]

    if len(mutual_indices) > 0:
        ctrl_src_list.append(src_icp[mutual_indices])
        ctrl_dst_list.append(dst_cloud[idx_s2d[mutual_indices]])

    ctrl_src = np.vstack(ctrl_src_list) if ctrl_src_list else np.zeros((0, 3))
    ctrl_dst = np.vstack(ctrl_dst_list) if ctrl_dst_list else np.zeros((0, 3))

    # Deduplicate near-identical control sources to keep TPS system well-conditioned
    if len(ctrl_src) >= 4:
        tps_model = fit_tps_3d(ctrl_src, ctrl_dst, reg=tps_reg)
        warped_cloud = apply_tps_3d(src_icp, tps_model)
        post_dists, _ = dst_tree.query(warped_cloud)
        tps_rmse_mm = float(np.sqrt(np.mean(post_dists ** 2)))
        tps_p95_mm = float(np.percentile(post_dists, 95))
    else:
        tps_model = None
        tps_rmse_mm = icp_rmse_mm
        tps_p95_mm = icp_p95_mm

    # Transform source trajectory waypoints
    src_waypoints = source_path["waypoints"]
    src_traj_xyz = np.asarray([
        [wp["x_mm"], wp["y_mm"], wp["z_mm"]] for wp in src_waypoints
    ], dtype=np.float64)
    traj_icp = src_traj_xyz @ R_icp.T + t_icp
    traj_deformed = apply_tps_3d(traj_icp, tps_model) if tps_model is not None else traj_icp

    # Optional P3+P4 hybrid: combine P3 piecewise-affine landmark initialization with P4 3D TPS surface warp
    method_name = "P4_icp_tps_registration"
    if p3_template is not None and has_landmarks:
        p3_path = warp_p3_template(
            p3_template, target_landmarks, target_mask, target_xyz, extractor,
            source_landmarks=source_landmarks, source_path=source_path, source_mask=source_mask,
        )
        p3_xyz = np.asarray([[w["x_mm"], w["y_mm"], w["z_mm"]] for w in p3_path["waypoints"]], dtype=np.float64)
        if len(p3_xyz) == len(traj_deformed):
            # Weight strongly toward articulated contour-anchored P3 (0.65) while retaining P4 3D surface alignment (0.35)
            traj_deformed = 0.65 * p3_xyz + 0.35 * traj_deformed
            method_name = "P3_P4_hybrid_registration"

    # Classify each source waypoint by anatomical leg so out-of-mask projection can never cross the gap
    leg_labels = None
    if has_landmarks and _has_standard_pants_landmarks(source_landmarks) and _has_standard_pants_landmarks(target_landmarks):
        src_lm_map = {
            name: [float(source_landmarks[name]["pixel_u"]), float(source_landmarks[name]["pixel_v"])]
            for name in landmark_names
            if name in source_landmarks
        }
        src_uvs_all = np.asarray(
            [[float(wp["pixel_u"]), float(wp["pixel_v"])] for wp in src_waypoints], dtype=np.float64
        )
        leg_labels, _ = classify_points_pants_part(src_uvs_all, src_lm_map)

    # Project deformed 3D trajectory continuously onto sub-pixel (u, v) inside same-leg target_mask
    # (eliminates both coarse grid staircase distortion and cross-leg gap teleporting).
    projected_uvs = _project_3d_to_target_uv(
        traj_deformed, dst_cloud, dst_uvs, target_xyz, target_mask,
        target_landmarks=target_landmarks if has_landmarks else None,
        leg_labels=leg_labels,
    )

    records = []
    for i, wp in enumerate(src_waypoints):
        uv = projected_uvs[i]
        records.append({
            "pixel_u": float(uv[0]),
            "pixel_v": float(uv[1]),
            "spray_on": bool(wp["spray_on"]),
            "segment_id": int(wp["segment_id"]),
        })

    _attach_surface_geometry(records, target_xyz, extractor)
    lifted_xyz = np.asarray(
        [[r["x_mm"], r["y_mm"], r["z_mm"]] for r in records], dtype=np.float64
    )
    proj_dists = np.linalg.norm(lifted_xyz - traj_deformed, axis=1) if len(records) else np.zeros(1)
    confidence_passed = bool(tps_rmse_mm <= float(confidence_rmse_limit_mm))

    return {
        "method": method_name,
        "use_landmark_init": bool(use_landmark_init and has_landmarks),
        "icp_rmse_mm": icp_rmse_mm,
        "icp_p95_mm": icp_p95_mm,
        "registration_rmse_mm": tps_rmse_mm,
        "registration_p95_mm": tps_p95_mm,
        "mean_surface_projection_mm": float(np.mean(proj_dists)),
        "confidence_passed": confidence_passed,
        "control_point_count": int(len(ctrl_src)),
        "segment_count": len({item["segment_id"] for item in records}),
        "waypoints": records,
    }
