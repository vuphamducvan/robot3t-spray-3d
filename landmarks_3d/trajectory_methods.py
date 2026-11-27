"""P1 zigzag coverage and P3 landmark-template trajectory utilities.

The two methods intentionally share the same mask, organized point cloud and
CSV schema so they can be compared on exactly the same garment sample.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay, cKDTree


def _landmark_uv(landmarks, names):
    return np.asarray(
        [[landmarks[name]["pixel_u"], landmarks[name]["pixel_v"]] for name in names],
        dtype=np.float64,
    )


def estimate_mm_per_pixel(xyz, mask, sample_step=20):
    """Estimate local camera scale from valid adjacent organized-cloud pixels."""
    valid = (mask > 0) & np.isfinite(xyz[:, :, 2]) & (xyz[:, :, 2] > 500.0)
    distances = []
    for dy, dx in ((0, 1), (1, 0)):
        a = xyz[::sample_step, ::sample_step]
        va = valid[::sample_step, ::sample_step]
        b = xyz[dy::sample_step, dx::sample_step]
        vb = valid[dy::sample_step, dx::sample_step]
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        good = va[:h, :w] & vb[:h, :w]
        if np.any(good):
            values = np.linalg.norm(a[:h, :w][good] - b[:h, :w][good], axis=1)
            values = values[(values > 0.01) & (values < 5.0)]
            if len(values):
                distances.append(values)
    if not distances:
        return 0.5
    return float(np.median(np.concatenate(distances)))


def _principal_axis(mask):
    points = cv2.findNonZero(mask)
    if points is None or len(points) < 3:
        raise ValueError("Mask does not contain enough garment pixels")
    # OpenCV 4 commonly returns (N, 1, 2); OpenCV 5 may return (N, 2).
    pts = np.asarray(points).reshape(-1, 2).astype(np.float64)
    center = pts.mean(axis=0)
    covariance = np.cov((pts - center).T)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, int(np.argmax(values))]
    if axis[0] < 0:
        axis = -axis
    return center, axis


def _contiguous_runs(indices):
    if len(indices) == 0:
        return []
    split_at = np.flatnonzero(np.diff(indices) > 1) + 1
    return [run for run in np.split(indices, split_at) if len(run)]


def generate_p1_zigzag(mask, xyz, extractor, spacing_mm=25.0,
                       inset_mm=5.0, waypoint_mm=8.0):
    """Generate an inset PCA-aligned boustrophedon path inside a garment mask.

    Concave scanlines may contain multiple runs. Each run receives its own
    segment id and a spray-off transition, so the gun is never considered on
    while crossing the crotch/background gap.
    """
    mm_per_px = estimate_mm_per_pixel(xyz, mask)
    spacing_px = max(2, int(round(spacing_mm / mm_per_px)))
    waypoint_px = max(1, int(round(waypoint_mm / mm_per_px)))
    inset_px = max(0, int(round(inset_mm / mm_per_px)))

    work_mask = mask.copy()
    if inset_px:
        kernel_size = 2 * inset_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(work_mask, kernel)
        if cv2.countNonZero(eroded) > 1000:
            work_mask = eroded

    center, axis = _principal_axis(work_mask)
    angle_deg = math.degrees(math.atan2(axis[1], axis[0]))
    rotation = cv2.getRotationMatrix2D(tuple(center), angle_deg, 1.0)
    inverse_rotation = cv2.invertAffineTransform(rotation)
    h, w = work_mask.shape
    rotated = cv2.warpAffine(
        work_mask, rotation, (w, h), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    yy, _ = np.where(rotated > 0)
    if len(yy) == 0:
        raise ValueError("Inset mask became empty")
    y_min, y_max = int(yy.min()), int(yy.max())
    rows = list(range(y_min, y_max + 1, spacing_px))
    if rows[-1] != y_max:
        rows.append(y_max)

    records = []
    segment_id = 0
    reverse = False
    for row_y in rows:
        runs = _contiguous_runs(np.flatnonzero(rotated[row_y] > 0))
        valid_runs = [run for run in runs if len(run) >= max(3, inset_px)]
        if reverse:
            valid_runs = list(reversed(valid_runs))
        for run in valid_runs:
            x0, x1 = int(run[0]), int(run[-1])
            if reverse:
                samples = list(range(x1, x0 - 1, -waypoint_px))
                if samples[-1] != x0:
                    samples.append(x0)
            else:
                samples = list(range(x0, x1 + 1, waypoint_px))
                if samples[-1] != x1:
                    samples.append(x1)
            rotated_points = np.column_stack(
                [samples, np.full(len(samples), row_y, dtype=np.float64)]
            )
            original = cv2.transform(
                rotated_points.reshape(-1, 1, 2), inverse_rotation
            ).reshape(-1, 2)
            original[:, 0] = np.clip(original[:, 0], 0, w - 1)
            original[:, 1] = np.clip(original[:, 1], 0, h - 1)

            if records:
                records.append({
                    "pixel_u": float(original[0, 0]),
                    "pixel_v": float(original[0, 1]),
                    "spray_on": False,
                    "segment_id": segment_id,
                })
            for point in original:
                records.append({
                    "pixel_u": float(point[0]),
                    "pixel_v": float(point[1]),
                    "spray_on": True,
                    "segment_id": segment_id,
                })
            segment_id += 1
        # Alternate scanline direction once per row so 2-leg rows stay true boustrophedon zigzag
        if valid_runs:
            reverse = not reverse

    _attach_surface_geometry(records, xyz, extractor)
    return {
        "method": "P1_zigzag_boustrophedon",
        "spacing_mm": float(spacing_mm),
        "inset_mm": float(inset_mm),
        "waypoint_mm": float(waypoint_mm),
        "estimated_mm_per_pixel": mm_per_px,
        "principal_axis_uv": [float(axis[0]), float(axis[1])],
        "segment_count": segment_id,
        "waypoints": records,
    }


TORSO_LANDMARKS = ("waist_left", "waist_center", "waist_right", "crotch")
LEFT_LEG_LANDMARKS = ("thigh_left", "knee_left", "cuff_left_outer", "cuff_left_inner")
RIGHT_LEG_LANDMARKS = ("thigh_right", "knee_right", "cuff_right_outer", "cuff_right_inner")


def _point_to_segments_distance(pts, seg_starts, seg_ends):
    """Vectorized minimum Euclidean distance from pts (M, 2) to 2D line segments."""
    pts = np.asarray(pts, dtype=np.float64)
    min_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    for a, b in zip(seg_starts, seg_ends):
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-9:
            d2 = np.sum((pts - a) ** 2, axis=1)
        else:
            t = np.clip(((pts - a) @ ab) / ab_len2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            d2 = np.sum((pts - proj) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def _has_standard_pants_landmarks(landmark_names_or_dict):
    keys = set(landmark_names_or_dict.keys()) if isinstance(landmark_names_or_dict, dict) else set(landmark_names_or_dict)
    needed = set(TORSO_LANDMARKS) | set(LEFT_LEG_LANDMARKS) | set(RIGHT_LEG_LANDMARKS)
    return needed.issubset(keys)


def classify_points_pants_part(pts_uv, landmarks_uv_map):
    """Classify 2D points on pants into left leg (+1), right leg (-1), or torso (0),
    and return continuous left-leg blending weight w_left in [0, 1].
    """
    pts = np.asarray(pts_uv, dtype=np.float64)
    crotch = np.asarray(landmarks_uv_map["crotch"], dtype=np.float64)
    waist_c = np.asarray(landmarks_uv_map["waist_center"], dtype=np.float64)
    thigh_l = np.asarray(landmarks_uv_map["thigh_left"], dtype=np.float64)
    knee_l = np.asarray(landmarks_uv_map["knee_left"], dtype=np.float64)
    cuff_l = 0.5 * (
        np.asarray(landmarks_uv_map["cuff_left_outer"], dtype=np.float64)
        + np.asarray(landmarks_uv_map["cuff_left_inner"], dtype=np.float64)
    )
    thigh_r = np.asarray(landmarks_uv_map["thigh_right"], dtype=np.float64)
    knee_r = np.asarray(landmarks_uv_map["knee_right"], dtype=np.float64)
    cuff_r = 0.5 * (
        np.asarray(landmarks_uv_map["cuff_right_outer"], dtype=np.float64)
        + np.asarray(landmarks_uv_map["cuff_right_inner"], dtype=np.float64)
    )

    d_left = _point_to_segments_distance(pts, [thigh_l, knee_l], [knee_l, cuff_l])
    d_right = _point_to_segments_distance(pts, [thigh_r, knee_r], [knee_r, cuff_r])

    torso_vec = waist_c - crotch
    torso_len = max(float(np.linalg.norm(torso_vec)), 1.0)
    torso_unit = torso_vec / torso_len
    # Positive along waist_center direction = torso/hip; negative = down the legs
    torso_proj = (pts - crotch) @ torso_unit

    smooth_w = (d_right ** 2) / (d_left ** 2 + d_right ** 2 + 1e-6)
    # Below crotch (on the legs): hard-separate left vs right leg so bent/spread legs never crosstalk
    blend_alpha = np.clip((torso_proj + 15.0) / 70.0, 0.0, 1.0)
    hard_left = (d_left <= d_right).astype(np.float64)
    w_left = (1.0 - blend_alpha) * hard_left + blend_alpha * smooth_w

    labels = np.where(
        torso_proj > 35.0,
        0,
        np.where(d_left <= d_right, 1, -1),
    )
    return labels, w_left


def project_uvs_to_same_leg_mask(uvs, target_mask, target_landmarks=None, leg_labels=None):
    """Snap only out-of-mask points to the nearest valid cloth pixel on the SAME anatomical leg."""
    pts = np.asarray(uvs, dtype=np.float64).copy()
    h, w = target_mask.shape
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h - 1))
    outside = [
        i for i, (uf, vf) in enumerate(pts)
        if target_mask[int(round(vf)), int(round(uf))] == 0
    ]
    if not outside:
        return pts, 0

    pixels_vu = np.column_stack(np.where(target_mask > 0))
    if len(pixels_vu) == 0:
        return pts, len(outside)
    pixels_uv = pixels_vu[:, ::-1].astype(np.float64)

    use_split = (
        target_landmarks is not None
        and leg_labels is not None
        and _has_standard_pants_landmarks(target_landmarks)
    )
    if not use_split:
        tree = cKDTree(pixels_uv)
        _, nearest = tree.query(pts[outside])
        pts[outside] = pixels_uv[nearest]
        return pts, len(outside)

    tgt_lm_map = {
        name: [float(target_landmarks[name]["pixel_u"]), float(target_landmarks[name]["pixel_v"])]
        for name in (set(TORSO_LANDMARKS) | set(LEFT_LEG_LANDMARKS) | set(RIGHT_LEG_LANDMARKS))
    }
    pix_labels, _ = classify_points_pants_part(pixels_uv, tgt_lm_map)
    left_uv = pixels_uv[pix_labels >= 0]
    right_uv = pixels_uv[pix_labels <= 0]
    full_tree = cKDTree(pixels_uv)
    left_tree = cKDTree(left_uv) if len(left_uv) > 0 else full_tree
    right_tree = cKDTree(right_uv) if len(right_uv) > 0 else full_tree

    for idx in outside:
        lbl = int(leg_labels[idx])
        if lbl > 0 and len(left_uv) > 0:
            _, ni = left_tree.query(pts[idx])
            pts[idx] = left_uv[ni]
        elif lbl < 0 and len(right_uv) > 0:
            _, ni = right_tree.query(pts[idx])
            pts[idx] = right_uv[ni]
        else:
            _, ni = full_tree.query(pts[idx])
            pts[idx] = pixels_uv[ni]
    return pts, len(outside)


def _tps_2d_kernel(r_sq):
    """2D Thin-Plate Spline biharmonic kernel U(r) = r^2 * log(r^2)."""
    out = np.zeros_like(r_sq, dtype=np.float64)
    nz = r_sq > 1e-12
    out[nz] = r_sq[nz] * np.log(r_sq[nz])
    return out


def fit_tps_2d(src_uv, dst_uv, reg=1e-3):
    """Fit an exact-affine, C1-smooth 2D Thin-Plate Spline mapping src_uv -> dst_uv."""
    src = np.asarray(src_uv, dtype=np.float64)
    dst = np.asarray(dst_uv, dtype=np.float64)
    n = len(src)
    if n < 3 or len(dst) != n:
        return None
    # Normalize coordinates for rock-solid numerical conditioning
    scale = max(float(np.std(src)), 1.0)
    center = src.mean(axis=0)
    sn = (src - center) / scale
    diff = sn[:, None, :] - sn[None, :, :]
    r_sq = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
    K = _tps_2d_kernel(r_sq) + float(reg) * np.eye(n, dtype=np.float64)
    P = np.column_stack([np.ones(n, dtype=np.float64), sn])
    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = K
    A[:n, n:] = P
    A[n:, :n] = P.T
    rhs = np.zeros((n + 3, 2), dtype=np.float64)
    rhs[:n] = dst
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
    return {
        "center": center,
        "scale": scale,
        "ctrl_norm": sn,
        "weights": sol[:n],
        "affine": sol[n:],
    }


def apply_tps_2d(pts_uv, model):
    """Evaluate fitted 2D Thin-Plate Spline at query points pts_uv (M, 2)."""
    pts = np.asarray(pts_uv, dtype=np.float64)
    qn = (pts - model["center"]) / model["scale"]
    diff = qn[:, None, :] - model["ctrl_norm"][None, :, :]
    r_sq = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
    U = _tps_2d_kernel(r_sq)
    P = np.column_stack([np.ones(len(qn), dtype=np.float64), qn])
    return U @ model["weights"] + P @ model["affine"]


def create_p3_template(source_landmarks, landmark_names, source_path):
    """Encode path points with both smooth 2D TPS anchor coords and barycentric mesh coords."""
    vertices = _landmark_uv(source_landmarks, landmark_names)
    triangulation = Delaunay(vertices)
    simplex_centers = vertices[triangulation.simplices].mean(axis=1)
    simplex_tree = cKDTree(simplex_centers)
    encoded = []
    for point in source_path["waypoints"]:
        uv = np.asarray([point["pixel_u"], point["pixel_v"]], dtype=np.float64)
        simplex = int(triangulation.find_simplex(uv))
        if simplex < 0:
            _, simplex = simplex_tree.query(uv)
            simplex = int(simplex)
        transform = triangulation.transform[simplex]
        first = np.dot(transform[:2], uv - transform[2])
        bary = np.r_[first, 1.0 - first.sum()]
        vertex_indices = triangulation.simplices[simplex]
        encoded.append({
            "pixel_u": float(uv[0]),
            "pixel_v": float(uv[1]),
            "vertices": [landmark_names[int(i)] for i in vertex_indices],
            "weights": [float(value) for value in bary],
            "spray_on": bool(point["spray_on"]),
            "segment_id": int(point["segment_id"]),
        })
    if not encoded:
        raise ValueError("No source path points fell inside the landmark triangulation")
    return {
        "schema": "pants-landmark-template-p3-v1",
        "landmark_names": list(landmark_names),
        "source_landmarks_uv": {
            name: [float(source_landmarks[name]["pixel_u"]), float(source_landmarks[name]["pixel_v"])]
            for name in landmark_names
        },
        "source_method": source_path["method"],
        "waypoints": encoded,
    }


def _ray_to_mask_edge(origin, direction, mask, max_dist=260):
    """March from an interior leg point along `direction` until leaving `mask`, returning boundary (u, v)."""
    h, w = mask.shape
    d = np.asarray(direction, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        return None
    d /= dn
    p0 = np.asarray(origin, dtype=np.float64)
    last_in = None
    seen_in = False
    for step in range(0, int(max_dist) + 1):
        p = p0 + d * float(step)
        u = int(round(p[0]))
        v = int(round(p[1]))
        if u < 0 or u >= w or v < 0 or v >= h:
            break
        if mask[v, u] > 0:
            last_in = p
            seen_in = True
        elif seen_in:
            break
    return last_in


def _extract_leg_contour_anchors(mask, lm_uv_map, side):
    """Extract 6 silhouette boundary anchors (outer/inner at shin, knee, thigh) for one leg."""
    if mask is None:
        return {}
    other = "right" if side == "left" else "left"
    cuff_mid = 0.5 * (
        np.asarray(lm_uv_map[f"cuff_{side}_outer"], dtype=np.float64)
        + np.asarray(lm_uv_map[f"cuff_{side}_inner"], dtype=np.float64)
    )
    knee = np.asarray(lm_uv_map[f"knee_{side}"], dtype=np.float64)
    thigh = np.asarray(lm_uv_map[f"thigh_{side}"], dtype=np.float64)
    waist = np.asarray(lm_uv_map[f"waist_{side}"], dtype=np.float64)
    other_knee = np.asarray(lm_uv_map[f"knee_{other}"], dtype=np.float64)
    other_thigh = np.asarray(lm_uv_map[f"thigh_{other}"], dtype=np.float64)

    shin = 0.5 * (cuff_mid + knee)
    stations = [
        ("shin", shin, knee - cuff_mid, knee - other_knee),
        ("knee", knee, thigh - cuff_mid, knee - other_knee),
        ("thigh", thigh, waist - knee, thigh - other_thigh),
    ]
    anchors = {}
    for label, center, tangent, outward_ref in stations:
        tn = float(np.linalg.norm(tangent))
        if tn < 1e-6:
            continue
        t = tangent / tn
        normal = np.array([-t[1], t[0]], dtype=np.float64)
        if float(np.dot(normal, outward_ref)) < 0.0:
            normal = -normal
        p_out = _ray_to_mask_edge(center, normal, mask, max_dist=240)
        p_in = _ray_to_mask_edge(center, -normal, mask, max_dist=240)
        if p_out is not None:
            anchors[f"{label}_{side}_outer"] = p_out
        if p_in is not None:
            # Cap thigh inner ray so it cannot pierce into the torso past the crotch width
            if label == "thigh" and float(np.linalg.norm(p_in - center)) > 1.8 * float(np.linalg.norm(p_out - center) if p_out is not None else 120.0):
                continue
            anchors[f"{label}_{side}_inner"] = p_in
    return anchors


def warp_p3_template(template, target_landmarks, target_mask, xyz, extractor,
                     source_landmarks=None, source_path=None, source_mask=None):
    """Articulated split-leg 2D TPS landmark+contour warp onto target (tracks curved legs & prevents cross-leg pull)."""
    landmark_names = template.get("landmark_names", [])
    src_lm_uv = None
    src_lm_map = None
    src_pts_uv = None

    if "source_landmarks_uv" in template and template["waypoints"] and "pixel_u" in template["waypoints"][0]:
        src_lm_map = {name: template["source_landmarks_uv"][name] for name in landmark_names}
        src_lm_uv = np.asarray([src_lm_map[name] for name in landmark_names], dtype=np.float64)
        src_pts_uv = np.asarray(
            [[w["pixel_u"], w["pixel_v"]] for w in template["waypoints"]], dtype=np.float64
        )
    elif source_landmarks is not None and source_path is not None and len(source_path.get("waypoints", [])) == len(template["waypoints"]):
        src_lm_map = {
            name: [float(source_landmarks[name]["pixel_u"]), float(source_landmarks[name]["pixel_v"])]
            for name in landmark_names
        }
        src_lm_uv = np.asarray([src_lm_map[name] for name in landmark_names], dtype=np.float64)
        src_pts_uv = np.asarray(
            [[w["pixel_u"], w["pixel_v"]] for w in source_path["waypoints"]], dtype=np.float64
        )

    leg_labels = None
    warped_uv = None
    if src_lm_uv is not None and src_pts_uv is not None and len(landmark_names) >= 3:
        if _has_standard_pants_landmarks(landmark_names) and _has_standard_pants_landmarks(target_landmarks):
            # Articulated split-leg TPS: left leg & right leg warp independently around the shared torso/crotch
            tgt_lm_map = {
                name: [float(target_landmarks[name]["pixel_u"]), float(target_landmarks[name]["pixel_v"])]
                for name in landmark_names
                if name in target_landmarks
            }
            left_names = list(TORSO_LANDMARKS) + list(LEFT_LEG_LANDMARKS)
            right_names = list(TORSO_LANDMARKS) + list(RIGHT_LEG_LANDMARKS)
            left_src = [np.asarray(src_lm_map[n], dtype=np.float64) for n in left_names]
            left_dst = [np.asarray(tgt_lm_map[n], dtype=np.float64) for n in left_names]
            right_src = [np.asarray(src_lm_map[n], dtype=np.float64) for n in right_names]
            right_dst = [np.asarray(tgt_lm_map[n], dtype=np.float64) for n in right_names]

            # Add automatic outer/inner leg silhouette contour anchors when both masks are available
            if source_mask is not None and target_mask is not None:
                for side, s_list, d_list in (("left", left_src, left_dst), ("right", right_src, right_dst)):
                    src_anc = _extract_leg_contour_anchors(source_mask, src_lm_map, side)
                    tgt_anc = _extract_leg_contour_anchors(target_mask, tgt_lm_map, side)
                    for k in sorted(set(src_anc.keys()) & set(tgt_anc.keys())):
                        s_list.append(src_anc[k])
                        d_list.append(tgt_anc[k])

            tps_left = fit_tps_2d(np.asarray(left_src), np.asarray(left_dst), reg=2e-3)
            tps_right = fit_tps_2d(np.asarray(right_src), np.asarray(right_dst), reg=2e-3)
            if tps_left is not None and tps_right is not None:
                leg_labels, w_left = classify_points_pants_part(src_pts_uv, src_lm_map)
                uv_left = apply_tps_2d(src_pts_uv, tps_left)
                uv_right = apply_tps_2d(src_pts_uv, tps_right)
                warped_uv = w_left[:, None] * uv_left + (1.0 - w_left[:, None]) * uv_right

        if warped_uv is None:
            dst_lm_uv = _landmark_uv(target_landmarks, landmark_names)
            tps_model = fit_tps_2d(src_lm_uv, dst_lm_uv, reg=1e-3)
            if tps_model is not None:
                warped_uv = apply_tps_2d(src_pts_uv, tps_model)

    records = []
    if warped_uv is not None:
        raw_uv = warped_uv
    else:
        raw_uv = np.zeros((len(template["waypoints"]), 2), dtype=np.float64)
        for i, encoded in enumerate(template["waypoints"]):
            target_vertices = _landmark_uv(target_landmarks, encoded["vertices"])
            weights = np.asarray(encoded["weights"], dtype=np.float64)
            raw_uv[i] = np.sum(target_vertices * weights[:, None], axis=0)

    # Project out-of-mask points ONLY onto the SAME anatomical leg (impossible to teleport across air gap)
    proj_uv, outside_count = project_uvs_to_same_leg_mask(
        raw_uv, target_mask, target_landmarks=target_landmarks, leg_labels=leg_labels
    )
    for encoded, uv in zip(template["waypoints"], proj_uv):
        records.append({
            "pixel_u": float(uv[0]),
            "pixel_v": float(uv[1]),
            "spray_on": bool(encoded["spray_on"]),
            "segment_id": int(encoded["segment_id"]),
        })

    _attach_surface_geometry(records, xyz, extractor)
    return {
        "method": "P3_landmark_piecewise_affine",
        "template_schema": template["schema"],
        "projected_outside_count": int(outside_count),
        "segment_count": len({item["segment_id"] for item in records}),
        "waypoints": records,
    }


def _attach_surface_geometry(records, xyz, extractor):
    for index, point in enumerate(records):
        u = int(round(point["pixel_u"]))
        v = int(round(point["pixel_v"]))
        point_3d = extractor.get_valid_3d_point(xyz, u, v)
        normal = extractor.estimate_normal(xyz, u, v)
        point["index"] = index
        point["pixel_u"] = u
        point["pixel_v"] = v
        point["x_mm"] = float(point_3d[0])
        point["y_mm"] = float(point_3d[1])
        point["z_mm"] = float(point_3d[2])
        point["normal_x"] = float(normal[0])
        point["normal_y"] = float(normal[1])
        point["normal_z"] = float(normal[2])


def render_trajectory_preview(bgr, mask, path, title):
    preview = bgr.copy()
    tint = np.zeros_like(preview)
    tint[mask > 0] = (70, 130, 70)
    preview = cv2.addWeighted(preview, 0.85, tint, 0.35, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (255, 255, 255), 2)
    points = path["waypoints"]
    for a, b in zip(points, points[1:]):
        p1 = (int(a["pixel_u"]), int(a["pixel_v"]))
        p2 = (int(b["pixel_u"]), int(b["pixel_v"]))
        same_segment = a["segment_id"] == b["segment_id"]
        spray_on = bool(a["spray_on"] and b["spray_on"] and same_segment)
        cv2.line(preview, p1, p2, (0, 255, 255) if spray_on else (0, 80, 255), 2)
    for point in points[::max(1, len(points) // 100)]:
        cv2.circle(preview, (point["pixel_u"], point["pixel_v"]), 3,
                   (0, 255, 0) if point["spray_on"] else (0, 0, 255), -1)
    cv2.rectangle(preview, (18, 18), (540, 82), (20, 20, 20), -1)
    cv2.putText(preview, title, (30, 47), cv2.FONT_HERSHEY_SIMPLEX,
                0.72, (0, 255, 255), 2, cv2.LINE_AA)
    legend = "yellow: spray ON | orange: transfer OFF"
    cv2.putText(preview, legend, (30, 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return preview


def path_length_mm(path, spray_only=False):
    total = 0.0
    points = path["waypoints"]
    for a, b in zip(points, points[1:]):
        if spray_only and not (
            a["spray_on"] and b["spray_on"] and a["segment_id"] == b["segment_id"]
        ):
            continue
        pa = np.asarray([a["x_mm"], a["y_mm"], a["z_mm"]])
        pb = np.asarray([b["x_mm"], b["y_mm"], b["z_mm"]])
        total += float(np.linalg.norm(pb - pa))
    return total


def save_path_bundle(path, output_dir, stem, preview=None, extra=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}.csv"
    fields = [
        "index", "segment_id", "spray_on", "pixel_u", "pixel_v",
        "x_mm", "y_mm", "z_mm", "normal_x", "normal_y", "normal_z",
    ]
    for optional in ("sample_id", "source_ply"):
        if path["waypoints"] and optional in path["waypoints"][0]:
            fields.append(optional)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in path["waypoints"]:
            writer.writerow({key: row[key] for key in fields})

    metadata = {key: value for key, value in path.items() if key != "waypoints"}
    metadata.update({
        "waypoint_count": len(path["waypoints"]),
        "total_path_length_mm": path_length_mm(path),
        "spray_on_path_length_mm": path_length_mm(path, spray_only=True),
        "csv": str(csv_path),
    })
    if extra:
        metadata.update(extra)
    json_path = output_dir / f"{stem}.json"
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    preview_path = None
    if preview is not None:
        preview_path = output_dir / f"{stem}_preview.png"
        cv2.imwrite(str(preview_path), preview)
    return csv_path, json_path, preview_path

