"""Predict 12 pants landmarks from an organized PLY with a trained YOLO-Pose model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from extractor import PantsLandmarks3D


def snap_to_mask(point, mask, mask_points=None):
    """Keep a prediction on the garment so its 3D lookup cannot hit the table."""
    height, width = mask.shape
    u = int(np.clip(round(float(point[0])), 0, width - 1))
    v = int(np.clip(round(float(point[1])), 0, height - 1))
    if mask[v, u] > 0:
        return u, v, 0.0
    if mask_points is None:
        mask_points = cv2.findNonZero(mask)
    if mask_points is None:
        return u, v, 0.0
    candidates = np.asarray(mask_points).reshape(-1, 2).astype(np.float32)
    delta = candidates - np.asarray([u, v], dtype=np.float32)
    index = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
    snapped = candidates[index]
    return int(snapped[0]), int(snapped[1]), float(np.linalg.norm(delta[index]))


def refine_landmarks_to_contour(landmarks, mask, xyz, plane, extractor, max_radius_px=42.0):
    """Snap outer corner landmarks (waist corners, cuffs, crotch) onto nearby garment contour extrema."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return landmarks
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(contour) < 20:
        return landmarks

    # Compute local turning curvature along the contour (stride 12 px) to locate corners & crotch concavity
    stride = 12
    prev_pts = np.roll(contour, stride, axis=0)
    next_pts = np.roll(contour, -stride, axis=0)
    v1 = contour - prev_pts
    v2 = next_pts - contour
    n1 = np.linalg.norm(v1, axis=1) + 1e-6
    n2 = np.linalg.norm(v2, axis=1) + 1e-6
    cos_turn = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
    corner_score = 1.0 - cos_turn  # higher = sharper bend (corner or crotch V-notch)

    boundary_names = {
        "waist_left", "waist_right", "crotch",
        "cuff_left_outer", "cuff_left_inner", "cuff_right_inner", "cuff_right_outer",
    }
    refined = {}
    h, w = mask.shape
    for name, data in landmarks.items():
        entry = dict(data)
        if name in boundary_names:
            u0, v0 = float(data["pixel_u"]), float(data["pixel_v"])
            dists = np.linalg.norm(contour - np.array([u0, v0]), axis=1)
            local = np.flatnonzero(dists <= float(max_radius_px))
            if len(local) > 0:
                # Balance proximity to YOLO prediction and contour corner sharpness
                scores = corner_score[local] - 0.018 * dists[local]
                best = local[int(np.argmax(scores))]
                nu = int(np.clip(round(contour[best, 0]), 0, w - 1))
                nv = int(np.clip(round(contour[best, 1]), 0, h - 1))
                p3d = np.asarray(extractor.get_valid_3d_point(xyz, nu, nv), dtype=float)
                if p3d.shape == (3,) and np.isfinite(p3d).all() and p3d[2] > 500.0:
                    table_z = plane["a"] * p3d[0] + plane["b"] * p3d[1] + plane["c"]
                    entry["pixel_u"] = nu
                    entry["pixel_v"] = nv
                    entry["coord_3d_mm"] = [round(float(val), 3) for val in p3d]
                    entry["height_above_table_mm"] = round(float(table_z - p3d[2]), 3)
                    entry["normal_vector"] = [
                        round(float(val), 6) for val in extractor.estimate_normal(xyz, nu, nv)
                    ]
                    entry["contour_refined_px"] = round(float(dists[best]), 2)
        refined[name] = entry
    return refined


def predict_landmarks(model, extractor, xyz, bgr, mask, plane, *, imgsz=640,
                      conf=0.10, device="0", refine_contour=False):
    result = model.predict(
        source=bgr, imgsz=imgsz, conf=conf, device=device, verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        raise RuntimeError("YOLO-Pose did not detect a garment")

    detection_index = int(np.argmax(result.boxes.conf.detach().cpu().numpy()))
    points = result.keypoints.xy[detection_index].detach().cpu().numpy()
    if len(points) != len(extractor.LANDMARK_NAMES):
        raise RuntimeError(
            f"Model returned {len(points)} keypoints; expected "
            f"{len(extractor.LANDMARK_NAMES)}"
        )
    if result.keypoints.conf is None:
        confidences = np.ones(len(points), dtype=np.float32)
    else:
        confidences = result.keypoints.conf[detection_index].detach().cpu().numpy()

    mask_points = cv2.findNonZero(mask)
    landmarks = {}
    snap_distances = []
    for index, name in enumerate(extractor.LANDMARK_NAMES):
        raw_u, raw_v = map(float, points[index])
        u, v, snap_px = snap_to_mask((raw_u, raw_v), mask, mask_points)
        point_3d = np.asarray(extractor.get_valid_3d_point(xyz, u, v), dtype=float)
        if point_3d.shape != (3,) or not np.all(np.isfinite(point_3d)):
            raise RuntimeError(f"No valid 3D point for {name} at ({u}, {v})")
        table_z = plane["a"] * point_3d[0] + plane["b"] * point_3d[1] + plane["c"]
        landmarks[name] = {
            "pixel_u": u,
            "pixel_v": v,
            "raw_pixel_u": round(raw_u, 3),
            "raw_pixel_v": round(raw_v, 3),
            "keypoint_confidence": round(float(confidences[index]), 6),
            "snapped_to_mask_px": round(snap_px, 3),
            "coord_3d_mm": [round(float(value), 3) for value in point_3d],
            "height_above_table_mm": round(float(table_z - point_3d[2]), 3),
            "normal_vector": [
                round(float(value), 6)
                for value in extractor.estimate_normal(xyz, u, v)
            ],
        }
        snap_distances.append(snap_px)

    if refine_contour:
        landmarks = refine_landmarks_to_contour(landmarks, mask, xyz, plane, extractor)

    quality = {
        "box_confidence": round(float(result.boxes.conf[detection_index]), 6),
        "mean_keypoint_confidence": round(float(np.mean(confidences)), 6),
        "minimum_keypoint_confidence": round(float(np.min(confidences)), 6),
        "mean_snap_to_mask_px": round(float(np.mean(snap_distances)), 3),
        "maximum_snap_to_mask_px": round(float(np.max(snap_distances)), 3),
        "review_required": True,
        "status": "experimental_model_requires_human_review",
    }
    return landmarks, quality


def render_prediction(extractor, bgr, mask, landmarks, quality):
    overlay = extractor.render_landmarks_overlay(bgr, mask, landmarks)
    cv2.rectangle(overlay, (20, 118), (570, 164), (20, 20, 20), -1)
    cv2.putText(
        overlay,
        f"AI-P3 EXPERIMENTAL | mean kpt conf {quality['mean_keypoint_confidence']:.2f}",
        (30, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay, "Human review required before robot use", (30, 158),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 255), 1, cv2.LINE_AA,
    )
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    extractor = PantsLandmarks3D()
    xyz, bgr, _ = extractor.detector.load_ply(str(args.ply))
    plane = extractor.detector.fit_dominant_plane(xyz)
    mask, _ = extractor.detector.segment_pants(xyz, bgr, plane)
    model = YOLO(str(args.model))
    landmarks, quality = predict_landmarks(
        model, extractor, xyz, bgr, mask, plane,
        imgsz=args.imgsz, conf=args.conf, device=args.device,
    )

    stem = args.ply.stem
    overlay_path = args.output / f"{stem}_pose_prediction.png"
    json_path = args.output / f"{stem}_pose_prediction.json"
    yolo_path = args.output / f"{stem}_pose_prediction.txt"
    cv2.imwrite(
        str(overlay_path),
        render_prediction(extractor, bgr, mask, landmarks, quality),
    )
    extractor.export_yolo_pose_label(
        landmarks, str(yolo_path), img_w=bgr.shape[1], img_h=bgr.shape[0],
    )
    payload = {
        "schema": "robot3t-yolo-pose-3d-v1",
        "source_ply": str(args.ply.resolve()),
        "model": str(args.model.resolve()),
        "plane_equation": {
            "a": float(plane["a"]), "b": float(plane["b"]),
            "c": float(plane["c"]),
            "normal": [float(value) for value in plane["normal"]],
        },
        "landmark_order": list(extractor.LANDMARK_NAMES),
        "landmarks_count": len(landmarks),
        "landmarks": landmarks,
        "skeleton_edges": extractor.SKELETON_EDGES,
        "quality": quality,
        "outputs": {
            "overlay": str(overlay_path.resolve()),
            "yolo_pose": str(yolo_path.resolve()),
        },
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "landmarks": len(landmarks),
        "quality": quality,
        "json": str(json_path.resolve()),
        "overlay": str(overlay_path.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
