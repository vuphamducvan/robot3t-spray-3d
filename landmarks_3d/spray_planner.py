"""Core geometry for mouse-drawn spray paths and forbidden zones."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .trajectory_methods import estimate_mm_per_pixel, render_trajectory_preview, save_path_bundle
except ImportError:
    from trajectory_methods import estimate_mm_per_pixel, render_trajectory_preview, save_path_bundle


def resample_polyline(points, spacing_px):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points
    delta = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, delta > 1e-6]
    points = points[keep]
    if len(points) < 2:
        return points
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    samples = np.arange(0.0, arc[-1], max(float(spacing_px), 0.5))
    if not len(samples) or samples[-1] < arc[-1]:
        samples = np.r_[samples, arc[-1]]
    return np.column_stack([
        np.interp(samples, arc, points[:, axis]) for axis in range(2)
    ])


def smooth_polyline_2d(points, iterations=1, alpha=0.22, corner_deg=48.0):
    """Smooth curves gently while preserving endpoints and sharp letter corners."""
    pts = np.asarray(points, dtype=np.float64).copy()
    if len(pts) < 4 or iterations <= 0:
        return pts
    cos_thresh = float(np.cos(np.deg2rad(corner_deg)))
    for _ in range(int(iterations)):
        nxt = pts.copy()
        for i in range(1, len(pts) - 1):
            v1 = pts[i] - pts[i - 1]
            v2 = pts[i + 1] - pts[i]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cos_ang = float(np.dot(v1, v2) / (n1 * n2))
            if cos_ang < cos_thresh:
                continue  # Sharp corner (e.g., bottom of 'V', corners of '2'/'4')
            mid = 0.5 * (pts[i - 1] + pts[i + 1])
            nxt[i] = (1.0 - alpha) * pts[i] + alpha * mid
        pts = nxt
    return pts


def fit_similarity_2d(src_pts, dst_pts, min_scale=0.45, max_scale=2.2):
    """Closed-form orientation-preserving 2D isotropic similarity (s, R, t), det(R)=+1."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if len(src) < 2 or len(src) != len(dst):
        return 1.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    p = src - c_src
    q = dst - c_dst
    denom = float(np.sum(p[:, 0] ** 2 + p[:, 1] ** 2))
    if denom < 100.0:
        return 1.0, np.eye(2, dtype=np.float64), c_dst - c_src, False
    alpha = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1]) / denom)
    beta = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / denom)
    scale = float(np.hypot(alpha, beta))
    if scale < 1e-6:
        return 1.0, np.eye(2, dtype=np.float64), c_dst - c_src, False
    cos_t = alpha / scale
    sin_t = beta / scale
    scale = float(np.clip(scale, min_scale, max_scale))
    R = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    t = c_dst - scale * (c_src @ R.T)
    return scale, R, t, True


def _cluster_segments_2d(seg_points_map, cluster_radius_px=130.0):
    """Group nearby strokes (e.g., letters of a word/logo) into connected clusters."""
    seg_ids = sorted(seg_points_map.keys())
    n = len(seg_ids)
    if n <= 1:
        return [seg_ids] if n == 1 else []

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rad_sq = float(cluster_radius_px) ** 2
    for i in range(n):
        pi = seg_points_map[seg_ids[i]]
        for j in range(i + 1, n):
            pj = seg_points_map[seg_ids[j]]
            # Quick bounding-box reject before pairwise distance
            if (
                pi[:, 0].max() + cluster_radius_px < pj[:, 0].min()
                or pj[:, 0].max() + cluster_radius_px < pi[:, 0].min()
                or pi[:, 1].max() + cluster_radius_px < pj[:, 1].min()
                or pj[:, 1].max() + cluster_radius_px < pi[:, 1].min()
            ):
                continue
            diff = pi[:, None, :] - pj[None, :, :]
            min_d2 = float(np.min(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2))
            if min_d2 <= rad_sq:
                union(i, j)

    groups = {}
    for idx, sid in enumerate(seg_ids):
        groups.setdefault(find(idx), []).append(sid)
    return [sorted(v) for v in groups.values()]


def _push_points_inside_safe_margin(pts, target_mask, min_inset_px, dist_map, grad_x, grad_y, mask_tree, mask_pixels_vu):
    """Smoothly nudge points that sit on or too close to the silhouette cliff inward onto the top cloth."""
    h, w = target_mask.shape
    out = np.asarray(pts, dtype=np.float64).copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, float(w - 1))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(h - 1))

    if mask_tree is not None:
        uu = np.round(out[:, 0]).astype(int)
        vv = np.round(out[:, 1]).astype(int)
        outside = np.flatnonzero(target_mask[vv, uu] == 0)
        if len(outside) > 0:
            _, near = mask_tree.query(out[outside])
            out[outside] = mask_pixels_vu[near][:, ::-1].astype(np.float64)

    if min_inset_px <= 0.5:
        return out

    max_steps = int(np.ceil(min_inset_px * 1.8)) + 2
    for i in range(len(out)):
        u, v = out[i, 0], out[i, 1]
        for _ in range(max_steps):
            iu = int(np.clip(round(u), 0, w - 1))
            iv = int(np.clip(round(v), 0, h - 1))
            d = float(dist_map[iv, iu])
            if d >= min_inset_px:
                break
            gx = float(grad_x[iv, iu])
            gy = float(grad_y[iv, iu])
            gn = float(np.hypot(gx, gy))
            if gn < 1e-6:
                break
            step = min(1.5, max(0.5, min_inset_px - d))
            nu = float(np.clip(u + (gx / gn) * step, 0.0, float(w - 1)))
            nv = float(np.clip(v + (gy / gn) * step, 0.0, float(h - 1)))
            if float(dist_map[int(round(nv)), int(round(nu))]) < d - 1e-3:
                break
            u, v = nu, nv
        out[i, 0] = u
        out[i, 1] = v
    return out


def _filter_segment_z_spikes(records, max_jump_mm=10.0, window=7):
    """Reject isolated 3D depth-cliff spikes along each spray segment using rolling median."""
    seg_indices = {}
    for idx, rec in enumerate(records):
        if rec.get("spray_on", True):
            seg_indices.setdefault(int(rec["segment_id"]), []).append(idx)

    half = max(1, int(window) // 2)
    for sid, idxs in seg_indices.items():
        if len(idxs) < 5:
            continue
        zs = np.array([float(records[i]["z_mm"]) for i in idxs], dtype=np.float64)
        padded = np.pad(zs, (half, half), mode="edge")
        med = np.array([
            float(np.median(padded[k:k + 2 * half + 1])) for k in range(len(zs))
        ], dtype=np.float64)
        bad = np.abs(zs - med) > float(max_jump_mm)
        if np.any(bad):
            zs[bad] = med[bad]
            for i, z_new in zip(idxs, zs):
                records[i]["z_mm"] = float(z_new)
        # Keep the spray_on=False arrival waypoint synced with first spray_on=True point
        first_idx = idxs[0]
        if first_idx > 0 and not records[first_idx - 1].get("spray_on", True) and int(records[first_idx - 1]["segment_id"]) == sid:
            records[first_idx - 1]["z_mm"] = records[first_idx]["z_mm"]
    return records


def enforce_shape_preserving_transfer(
    source_path,
    warped_path,
    target_mask,
    target_xyz,
    extractor,
    cluster_radius_px=130.0,
    smooth_curves=True,
    image_bgr=None,
    source_mask=None,
):
    """Regularize a P3/P4/P3+P4 warped path cleanly for both logos/text AND long garment stripes.

    - Compact motifs / text / logos (stroke span <= 240 px): per-cluster 2D isotropic similarity
      so proportions, angles, and spacing stay identical to original handwriting.
    - Long garment-following stripes / seam lines (stroke span > 240 px): smooth non-rigid
      anatomical warp (follows leg taper & bend) + corner-preserving smoothing.
    - Both modes enforce a safe inward edge margin (anti-cliff) and 3D Z-spike rejection.
    """
    from scipy.spatial import cKDTree

    src_wps = source_path.get("waypoints", [])
    dst_wps = warped_path.get("waypoints", [])
    if len(src_wps) != len(dst_wps) or not src_wps:
        return warped_path

    src_segs = {}
    dst_segs = {}
    for sw, dw in zip(src_wps, dst_wps):
        if not sw.get("spray_on", True):
            continue
        sid = int(sw.get("segment_id", 0))
        src_segs.setdefault(sid, []).append([float(sw["pixel_u"]), float(sw["pixel_v"])])
        dst_segs.setdefault(sid, []).append([float(dw["pixel_u"]), float(dw["pixel_v"])])

    src_segs = {k: np.asarray(v, dtype=np.float64) for k, v in src_segs.items() if len(v) >= 2}
    dst_segs = {k: np.asarray(v, dtype=np.float64) for k, v in dst_segs.items() if k in src_segs}
    if not src_segs:
        return warped_path

    all_src = np.vstack([src_segs[k] for k in sorted(src_segs)])
    all_dst = np.vstack([dst_segs[k] for k in sorted(src_segs)])
    g_scale, g_R, _, _ = fit_similarity_2d(all_src, all_dst)

    # Partition long garment-following stripes (> 240 px) BEFORE clustering compact letters/logos
    # so long stripes can never chain-merge with nearby words/logos and disable their similarity fit.
    long_sids = []
    compact_segs = {}
    for sid, pts in src_segs.items():
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if span > 240.0:
            long_sids.append(sid)
        else:
            compact_segs[sid] = pts

    compact_radius = min(float(cluster_radius_px), 75.0)
    clusters = [[sid] for sid in sorted(long_sids)] + _cluster_segments_2d(
        compact_segs, cluster_radius_px=compact_radius
    )
    h, w = target_mask.shape
    mask_pixels_vu = np.column_stack(np.where(target_mask > 0))
    mask_tree = cKDTree(mask_pixels_vu[:, ::-1]) if len(mask_pixels_vu) > 0 else None

    # Distance transform & inward gradient for smooth anti-cliff edge margin
    dist_map = cv2.distanceTransform((target_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    grad_x = cv2.Sobel(dist_map, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(dist_map, cv2.CV_32F, 0, 1, ksize=3)
    src_dist_map = (
        cv2.distanceTransform((source_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        if source_mask is not None and source_mask.shape == target_mask.shape
        else None
    )
    base_safe_inset_px = min(14.0, float(min(h, w)) * 0.015) if min(h, w) >= 400 else 0.0

    transformed_segs = {}
    similarity_cluster_count = 0
    nonrigid_stripe_count = 0

    for cluster in clusters:
        max_stroke_span = max(
            float(np.linalg.norm(src_segs[sid].max(axis=0) - src_segs[sid].min(axis=0)))
            for sid in cluster
        )
        is_long_stripe = max_stroke_span > 240.0

        if is_long_stripe:
            nonrigid_stripe_count += len(cluster)
            for sid in cluster:
                pts = dst_segs[sid].copy()
                seg_inset = base_safe_inset_px
                if src_dist_map is not None and base_safe_inset_px > 0.0:
                    su = np.clip(np.round(src_segs[sid][:, 0]).astype(int), 0, w - 1)
                    sv = np.clip(np.round(src_segs[sid][:, 1]).astype(int), 0, h - 1)
                    src_p20 = float(np.percentile(src_dist_map[sv, su], 20))
                    seg_inset = float(np.clip(src_p20 * 0.75, 10.0, 18.0))
                pts = _push_points_inside_safe_margin(
                    pts, target_mask, seg_inset, dist_map, grad_x, grad_y, mask_tree, mask_pixels_vu
                )
                if smooth_curves:
                    pts = smooth_polyline_2d(pts, iterations=2, alpha=0.28, corner_deg=48.0)
                    pts = _push_points_inside_safe_margin(
                        pts, target_mask, seg_inset * 0.85, dist_map, grad_x, grad_y, mask_tree, mask_pixels_vu
                    )
                transformed_segs[sid] = pts
            continue

        similarity_cluster_count += 1
        c_src = np.vstack([src_segs[sid] for sid in cluster])
        c_dst = np.vstack([dst_segs[sid] for sid in cluster])
        scale, R, t, ok = fit_similarity_2d(c_src, c_dst)
        if not ok:
            scale, R = g_scale, g_R
            t = c_dst.mean(axis=0) - scale * (c_src.mean(axis=0) @ R.T)

        cluster_pts = {
            sid: scale * (src_segs[sid] @ R.T) + t
            for sid in cluster
        }

        # Keep whole compact word/logo cleanly inside garment mask with safe cliff margin
        motif_margin = max(0.0, base_safe_inset_px * 0.65)
        if mask_tree is not None:
            stacked = np.vstack([cluster_pts[sid] for sid in cluster])
            for _ in range(3):
                uu = np.clip(np.round(stacked[:, 0]).astype(int), 0, w - 1)
                vv = np.clip(np.round(stacked[:, 1]).astype(int), 0, h - 1)
                out_mask = dist_map[vv, uu] < max(1.0, motif_margin)
                if not np.any(out_mask):
                    break
                out_pts = stacked[out_mask]
                if np.any(target_mask[vv[out_mask], uu[out_mask]] == 0):
                    _, near_idx = mask_tree.query(out_pts)
                    near_uv = mask_pixels_vu[near_idx][:, ::-1].astype(np.float64)
                    shift = np.mean(near_uv - out_pts, axis=0) * 1.15
                else:
                    gxs = grad_x[vv[out_mask], uu[out_mask]]
                    gys = grad_y[vv[out_mask], uu[out_mask]]
                    gns = np.maximum(np.hypot(gxs, gys), 1e-6)
                    need = np.maximum(0.0, motif_margin - dist_map[vv[out_mask], uu[out_mask]])
                    shift = np.mean(np.column_stack([(gxs / gns) * need, (gys / gns) * need]), axis=0)
                for sid in cluster:
                    cluster_pts[sid] = cluster_pts[sid] + shift
                stacked = stacked + shift

            uu = np.clip(np.round(stacked[:, 0]).astype(int), 0, w - 1)
            vv = np.clip(np.round(stacked[:, 1]).astype(int), 0, h - 1)
            if np.any(target_mask[vv, uu] == 0):
                center = stacked.mean(axis=0)
                for trim in (0.94, 0.88, 0.82):
                    cand = center + trim * (stacked - center)
                    cu = np.clip(np.round(cand[:, 0]).astype(int), 0, w - 1)
                    cv = np.clip(np.round(cand[:, 1]).astype(int), 0, h - 1)
                    if np.count_nonzero(target_mask[cv, cu] == 0) < np.count_nonzero(target_mask[vv, uu] == 0):
                        for sid in cluster:
                            cluster_pts[sid] = center + trim * (cluster_pts[sid] - center)
                        stacked = cand
                        uu, vv = cu, cv
                        if not np.any(target_mask[vv, uu] == 0):
                            break

        for sid in cluster:
            pts = cluster_pts[sid]
            if smooth_curves:
                pts = smooth_polyline_2d(pts, iterations=1, alpha=0.22, corner_deg=48.0)
            pts = _push_points_inside_safe_margin(
                pts, target_mask, motif_margin, dist_map, grad_x, grad_y, mask_tree, mask_pixels_vu
            )
            transformed_segs[sid] = pts

    rgb = image_bgr[:, :, ::-1] if image_bgr is not None else None
    records = []
    for new_seg_id, sid in enumerate(sorted(transformed_segs.keys())):
        pts = transformed_segs[sid]
        sequence = [(pts[0], False)] + [(pt, True) for pt in pts]
        for pt, spray_on in sequence:
            u = int(np.clip(round(float(pt[0])), 0, w - 1))
            v = int(np.clip(round(float(pt[1])), 0, h - 1))
            try:
                surface = np.asarray(extractor.get_valid_3d_point(target_xyz, u, v, rgb=rgb), dtype=np.float64)
            except TypeError:
                surface = np.asarray(extractor.get_valid_3d_point(target_xyz, u, v), dtype=np.float64)
            if not np.isfinite(surface).all() or surface[2] <= 500.0:
                continue
            try:
                normal = np.asarray(extractor.estimate_normal(target_xyz, u, v, rgb=rgb), dtype=np.float64)
            except TypeError:
                normal = np.asarray(extractor.estimate_normal(target_xyz, u, v), dtype=np.float64)
            records.append({
                "pixel_u": u,
                "pixel_v": v,
                "spray_on": bool(spray_on),
                "segment_id": new_seg_id,
                "x_mm": float(surface[0]),
                "y_mm": float(surface[1]),
                "z_mm": float(surface[2]),
                "normal_x": float(normal[0]),
                "normal_y": float(normal[1]),
                "normal_z": float(normal[2]),
            })

    if not records:
        return warped_path
    _filter_segment_z_spikes(records, max_jump_mm=10.0, window=7)
    for idx, rec in enumerate(records):
        rec["index"] = idx

    updated = dict(warped_path)
    updated["waypoints"] = records
    updated["segment_count"] = len(transformed_segs)
    updated["shape_preserving_similarity"] = similarity_cluster_count > 0
    updated["similarity_cluster_count"] = similarity_cluster_count
    updated["nonrigid_stripe_count"] = nonrigid_stripe_count
    return updated


def _split_valid_runs(points, garment_mask, forbidden_mask):
    h, w = garment_mask.shape
    runs, current = [], []
    for u_float, v_float in points:
        u = int(np.clip(round(u_float), 0, w - 1))
        v = int(np.clip(round(v_float), 0, h - 1))
        valid = garment_mask[v, u] > 0 and forbidden_mask[v, u] == 0
        if valid:
            current.append((u, v))
        elif len(current) >= 2:
            runs.append(current)
            current = []
        else:
            current = []
    if len(current) >= 2:
        runs.append(current)
    return runs


def build_drawn_spray_path(strokes, forbidden_mask, garment_mask, xyz, extractor,
                           waypoint_spacing_mm=5.0, image_bgr=None):
    """Clip mouse strokes, split around forbidden zones and lift them to 3D."""
    if forbidden_mask is None:
        forbidden_mask = np.zeros_like(garment_mask, dtype=np.uint8)
    if forbidden_mask.shape != garment_mask.shape:
        raise ValueError("Forbidden mask and garment mask must have identical dimensions")
    rgb = image_bgr[:, :, ::-1] if image_bgr is not None else None
    mm_per_px = estimate_mm_per_pixel(xyz, garment_mask)
    spacing_px = max(1.0, float(waypoint_spacing_mm) / max(mm_per_px, 1e-6))
    segments = []
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        dense = resample_polyline(stroke, max(1.0, spacing_px * 0.35))
        for run in _split_valid_runs(dense, garment_mask, forbidden_mask):
            sampled = resample_polyline(run, spacing_px)
            if len(sampled) >= 2:
                segments.append(sampled)
    if not segments:
        raise ValueError("Không còn nét phun hợp lệ sau khi áp dụng mask vải và vùng cấm")

    records = []
    for segment_id, segment in enumerate(segments):
        # An explicit spray-off arrival prevents a line from home or from the
        # preceding segment being painted accidentally.
        sequence = [(segment[0], False)] + [(point, True) for point in segment]
        for point, spray_on in sequence:
            u, v = int(round(point[0])), int(round(point[1]))
            try:
                surface = np.asarray(extractor.get_valid_3d_point(xyz, u, v, rgb=rgb), dtype=np.float64)
            except TypeError:
                surface = np.asarray(extractor.get_valid_3d_point(xyz, u, v), dtype=np.float64)
            if not np.isfinite(surface).all() or surface[2] <= 500.0:
                continue
            try:
                normal = np.asarray(extractor.estimate_normal(xyz, u, v, rgb=rgb), dtype=np.float64)
            except TypeError:
                normal = np.asarray(extractor.estimate_normal(xyz, u, v), dtype=np.float64)
            records.append({
                "pixel_u": u,
                "pixel_v": v,
                "spray_on": bool(spray_on),
                "segment_id": segment_id,
                "x_mm": float(surface[0]),
                "y_mm": float(surface[1]),
                "z_mm": float(surface[2]),
                "normal_x": float(normal[0]),
                "normal_y": float(normal[1]),
                "normal_z": float(normal[2]),
            })
    if not records:
        raise ValueError("Không lấy được tọa độ 3D hợp lệ cho đường đã vẽ")
    for index, record in enumerate(records):
        record["index"] = index
    return {
        "schema": "robot3t-mouse-spray-path-v1",
        "method": "manual_2d_strokes_clipped_by_forbidden_mask_lifted_to_3d",
        "estimated_mm_per_pixel": mm_per_px,
        "waypoint_spacing_mm": float(waypoint_spacing_mm),
        "segment_count": len(segments),
        "forbidden_pixel_count": int(np.count_nonzero(forbidden_mask)),
        "waypoints": records,
    }


def export_drawn_plan(path, image_bgr, garment_mask, forbidden_mask,
                      output_dir, stem, extra=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if extra:
        for key in ("sample_id", "source_ply"):
            if extra.get(key):
                for point in path["waypoints"]:
                    point[key] = str(extra[key])
    preview = render_trajectory_preview(
        image_bgr, garment_mask, path, "Mouse path: spray / forbidden-zone clipping"
    )
    if np.any(forbidden_mask):
        red = np.zeros_like(preview)
        red[forbidden_mask > 0] = (0, 0, 255)
        preview = cv2.addWeighted(preview, 1.0, red, 0.38, 0)
    csv_path, json_path, preview_path = save_path_bundle(
        path, output_dir, stem, preview=preview, extra=extra
    )
    forbidden_path = output_dir / f"{stem}_forbidden_mask.png"
    cv2.imwrite(str(forbidden_path), forbidden_mask)
    plan_path = output_dir / f"{stem}_plan.json"
    payload = {
        "schema": "robot3t-interactive-spray-plan-v1",
        "camera_path_csv": str(csv_path.resolve()),
        "path_metadata_json": str(json_path.resolve()),
        "preview": str(preview_path.resolve()) if preview_path else None,
        "forbidden_mask": str(forbidden_path.resolve()),
        "physical_robot_execution_allowed": False,
    }
    if extra:
        payload.update(extra)
    plan_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "csv": csv_path,
        "metadata": json_path,
        "preview": preview_path,
        "forbidden_mask": forbidden_path,
        "plan": plan_path,
    }


def filter_path_by_forbidden_mask(path_bundle, garment_mask, forbidden_mask):
    """Remove waypoints inside forbidden_mask or outside garment_mask, cleanly splitting segments."""
    if forbidden_mask is None or not np.any(forbidden_mask):
        return path_bundle

    h, w = garment_mask.shape
    raw_wps = path_bundle.get("waypoints", [])
    # Group contiguous spray_on runs within each original segment_id
    clean_runs = []
    cur_run = []
    prev_seg = None

    for wp in raw_wps:
        seg = int(wp.get("segment_id", 0))
        if not wp.get("spray_on", True):
            if len(cur_run) >= 2:
                clean_runs.append(cur_run)
            cur_run = []
            prev_seg = seg
            continue
        if prev_seg is not None and seg != prev_seg:
            if len(cur_run) >= 2:
                clean_runs.append(cur_run)
            cur_run = []
        prev_seg = seg

        u = int(np.clip(round(float(wp["pixel_u"])), 0, w - 1))
        v = int(np.clip(round(float(wp["pixel_v"])), 0, h - 1))
        if garment_mask[v, u] > 0 and forbidden_mask[v, u] == 0:
            cur_run.append(dict(wp))
        else:
            if len(cur_run) >= 2:
                clean_runs.append(cur_run)
            cur_run = []

    if len(cur_run) >= 2:
        clean_runs.append(cur_run)

    if not clean_runs:
        raise ValueError("Không còn đoạn phun hợp lệ nào sau khi trừ vùng cấm màu đỏ.")

    records = []
    for new_seg_id, run in enumerate(clean_runs):
        arrival = dict(run[0])
        arrival["spray_on"] = False
        arrival["segment_id"] = new_seg_id
        records.append(arrival)
        for wp in run:
            item = dict(wp)
            item["spray_on"] = True
            item["segment_id"] = new_seg_id
            records.append(item)

    for i, rec in enumerate(records):
        rec["index"] = i

    updated = dict(path_bundle)
    updated["waypoints"] = records
    updated["segment_count"] = len(clean_runs)
    updated["forbidden_pixel_count"] = int(np.count_nonzero(forbidden_mask))
    return updated


def apply_camera_standoff_to_path(path_bundle, standoff_mm=0.0, along_vertical=False):
    """Shift camera-frame waypoints upward off the fabric along camera surface normal (or vertical -Z for P1)."""
    d = float(standoff_mm)
    if abs(d) < 1e-6:
        return path_bundle
    updated = dict(path_bundle)
    shifted = []
    for wp in path_bundle.get("waypoints", []):
        item = dict(wp)
        if along_vertical:
            n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            n = np.array([
                float(wp.get("normal_x", 0.0)),
                float(wp.get("normal_y", 0.0)),
                float(wp.get("normal_z", -1.0)),
            ], dtype=np.float64)
            n_len = float(np.linalg.norm(n))
            if n_len < 1e-9 or not np.isfinite(n).all():
                n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            else:
                n /= n_len
            if n[2] > 0.0:
                n = -n  # In Zivid camera frame, -Z points up toward the camera (off the cloth)
        item["x_mm"] = float(wp["x_mm"]) + d * float(n[0])
        item["y_mm"] = float(wp["y_mm"]) + d * float(n[1])
        item["z_mm"] = float(wp["z_mm"]) + d * float(n[2])
        item["normal_x"] = float(n[0])
        item["normal_y"] = float(n[1])
        item["normal_z"] = float(n[2])
        shifted.append(item)
    updated["waypoints"] = shifted
    updated["standoff_mm"] = d
    return updated


def path_bundle_to_2d_strokes(path_bundle):
    """Convert a path bundle's spray_on segments into 2D (u, v) strokes for canvas preview."""
    strokes = []
    cur = []
    prev_seg = None
    for wp in path_bundle.get("waypoints", []):
        seg = int(wp.get("segment_id", 0))
        if not wp.get("spray_on", True):
            if len(cur) >= 2:
                strokes.append(cur)
            cur = []
            prev_seg = seg
            continue
        if prev_seg is not None and seg != prev_seg:
            if len(cur) >= 2:
                strokes.append(cur)
            cur = []
        prev_seg = seg
        cur.append((int(round(float(wp["pixel_u"]))), int(round(float(wp["pixel_v"])))))
    if len(cur) >= 2:
        strokes.append(cur)
    return strokes


def save_drawn_template(template_path, sample_name, source_ply, landmarks, landmark_names, source_path):
    """Persist a user-drawn spray path + 12 landmarks + P3 barycentric template for reuse on new garments."""
    try:
        from .trajectory_methods import create_p3_template
    except ImportError:
        from trajectory_methods import create_p3_template

    p3_tpl = create_p3_template(landmarks, landmark_names, source_path)
    payload = {
        "schema": "robot3t-drawn-template-v1",
        "source_sample_id": str(sample_name),
        "source_ply": str(Path(source_ply).resolve()),
        "landmark_names": list(landmark_names),
        "source_landmarks": landmarks,
        "source_path": source_path,
        "p3_template": p3_tpl,
    }
    template_path = Path(template_path)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def load_drawn_template(template_path):
    template_path = Path(template_path)
    if not template_path.is_file():
        return None
    return json.loads(template_path.read_text(encoding="utf-8"))


def apply_method_to_garment(
    method_key,
    target_mask,
    target_xyz,
    target_landmarks,
    extractor,
    forbidden_mask=None,
    template_payload=None,
    spacing_mm=25.0,
    waypoint_spacing_mm=8.0,
    preserve_shape=True,
    smooth_curves=True,
    image_bgr=None,
):
    """Generate or transfer a spray trajectory onto the target garment using P1, P3, P4, or P3_P4."""
    try:
        from .trajectory_methods import generate_p1_zigzag, warp_p3_template
        from .p4_registration import register_p4_trajectory
    except ImportError:
        from trajectory_methods import generate_p1_zigzag, warp_p3_template
        from p4_registration import register_p4_trajectory

    src_mask = None
    if method_key == "P1":
        eff_mask = target_mask.copy()
        if forbidden_mask is not None and np.any(forbidden_mask):
            eff_mask[forbidden_mask > 0] = 0
        path = generate_p1_zigzag(
            eff_mask, target_xyz, extractor,
            spacing_mm=spacing_mm, inset_mm=6.0, waypoint_mm=waypoint_spacing_mm,
        )
        path["recommended_orientation_mode"] = "fixed_down"
        return path
    elif method_key == "P3":
        if not template_payload:
            raise ValueError("Chưa có Mẫu chuẩn! Hãy vẽ trên 1 chiếc quần rồi bấm 'LƯU NÉT VẼ LÀM MẪU CHUẨN' trước.")
        src_ply_str = template_payload.get("source_ply")
        if src_ply_str and Path(src_ply_str).is_file() and hasattr(extractor, "detector"):
            try:
                src_xyz, src_bgr, _ = extractor.detector.load_ply(str(src_ply_str))
                src_plane = extractor.detector.fit_dominant_plane(src_xyz)
                src_mask, _ = extractor.detector.segment_pants(src_xyz, src_bgr, src_plane)
            except Exception:
                src_mask = None
        path = warp_p3_template(
            template_payload["p3_template"], target_landmarks, target_mask, target_xyz, extractor,
            source_landmarks=template_payload.get("source_landmarks"),
            source_path=template_payload.get("source_path"),
            source_mask=src_mask,
        )
    elif method_key in ("P4", "P3_P4"):
        if not template_payload:
            raise ValueError("Chưa có Mẫu chuẩn! Hãy vẽ trên 1 chiếc quần rồi bấm 'LƯU NÉT VẼ LÀM MẪU CHUẨN' trước.")
        src_ply = Path(template_payload["source_ply"])
        if not src_ply.is_file():
            raise FileNotFoundError(f"Không tìm thấy PLY của mẫu chuẩn: {src_ply}")
        src_xyz, src_bgr, _ = extractor.detector.load_ply(str(src_ply))
        src_plane = extractor.detector.fit_dominant_plane(src_xyz)
        src_mask, _ = extractor.detector.segment_pants(src_xyz, src_bgr, src_plane)
        path = register_p4_trajectory(
            template_payload["source_path"],
            src_xyz, src_mask,
            target_xyz, target_mask,
            extractor,
            source_landmarks=template_payload["source_landmarks"],
            target_landmarks=target_landmarks,
            landmark_names=template_payload["landmark_names"],
            use_landmark_init=True,
            p3_template=template_payload["p3_template"] if method_key == "P3_P4" else None,
        )
    else:
        raise ValueError(f"Không hỗ trợ phương pháp: {method_key}")

    if method_key in ("P3", "P4", "P3_P4") and preserve_shape and template_payload:
        path = enforce_shape_preserving_transfer(
            template_payload["source_path"],
            path,
            target_mask,
            target_xyz,
            extractor,
            smooth_curves=smooth_curves,
            image_bgr=image_bgr,
            source_mask=src_mask,
        )

    return filter_path_by_forbidden_mask(path, target_mask, forbidden_mask)

