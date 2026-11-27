"""Measure YOLO-Pose landmark error in pixels and organized-cloud 3D millimeters."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from extractor import PantsLandmarks3D
from predict_pose_3d import snap_to_mask


def read_manifest(path, split):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def read_ground_truth(label_path, width, height):
    values = [float(value) for value in Path(label_path).read_text().split()]
    if len(values) != 5 + 12 * 3:
        raise ValueError(f"Expected one box and 12 keypoints in {label_path}")
    box = np.asarray(values[1:5], dtype=np.float64)
    keypoints = np.asarray(values[5:], dtype=np.float64).reshape(12, 3)
    keypoints[:, 0] *= width
    keypoints[:, 1] *= height
    box_pixels = box * np.asarray([width, height, width, height], dtype=np.float64)
    return keypoints, box_pixels


def safe_3d(extractor, xyz, uv):
    u = int(np.clip(round(float(uv[0])), 0, xyz.shape[1] - 1))
    v = int(np.clip(round(float(uv[1])), 0, xyz.shape[0] - 1))
    point = np.asarray(extractor.get_valid_3d_point(xyz, u, v), dtype=np.float64)
    return point if point.shape == (3,) and np.all(np.isfinite(point)) else None


def draw_overlay(image, names, edges, gt, pred, conf, summary):
    canvas = image.copy()
    for first, second in edges:
        i, j = names.index(first), names.index(second)
        cv2.line(canvas, tuple(np.rint(gt[i, :2]).astype(int)),
                 tuple(np.rint(gt[j, :2]).astype(int)), (60, 220, 60), 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(np.rint(pred[i]).astype(int)),
                 tuple(np.rint(pred[j]).astype(int)), (0, 180, 255), 2, cv2.LINE_AA)
    for index, name in enumerate(names):
        gt_point = tuple(np.rint(gt[index, :2]).astype(int))
        pred_point = tuple(np.rint(pred[index]).astype(int))
        cv2.line(canvas, gt_point, pred_point, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, gt_point, 7, (40, 220, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, pred_point, 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{index}:{conf[index]:.2f}",
                    (pred_point[0] + 7, pred_point[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (15, 15), (650, 92), (15, 15, 15), -1)
    cv2.putText(canvas, "GT green | prediction red | error yellow", (28, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, summary, (28, 75), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def percentile(values, value):
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.10)
    args = parser.parse_args()

    records = read_manifest(args.manifest, args.split)
    if not records:
        parser.error(f"No {args.split} rows in {args.manifest}")
    args.output.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.output / "overlays"
    overlay_dir.mkdir(exist_ok=True)

    extractor = PantsLandmarks3D()
    names = list(extractor.LANDMARK_NAMES)
    model = YOLO(str(args.model))
    detail_rows = []
    sample_rows = []
    missed = []
    start = time.perf_counter()
    for record in records:
        image = cv2.imread(record["image"])
        if image is None:
            raise RuntimeError(f"Could not read {record['image']}")
        height, width = image.shape[:2]
        ground_truth, box = read_ground_truth(record["label"], width, height)
        result = model.predict(
            source=image, imgsz=args.imgsz, conf=args.conf,
            device=args.device, verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            missed.append(record["sample"])
            continue
        box_index = int(np.argmax(result.boxes.conf.detach().cpu().numpy()))
        prediction = result.keypoints.xy[box_index].detach().cpu().numpy()
        if result.keypoints.conf is None:
            keypoint_conf = np.ones(len(names), dtype=np.float64)
        else:
            keypoint_conf = result.keypoints.conf[box_index].detach().cpu().numpy()

        xyz, _, _ = extractor.detector.load_ply(record["source_ply"])
        plane = extractor.detector.fit_dominant_plane(xyz)
        mask, _ = extractor.detector.segment_pants(xyz, image, plane)
        mask_points = cv2.findNonZero(mask)
        snapped_prediction = np.asarray([
            snap_to_mask(point, mask, mask_points)[:2] for point in prediction
        ], dtype=np.float64)
        snap_distances = np.linalg.norm(snapped_prediction - prediction, axis=1)
        pixel_errors = np.linalg.norm(prediction - ground_truth[:, :2], axis=1)
        constrained_pixel_errors = np.linalg.norm(
            snapped_prediction - ground_truth[:, :2], axis=1
        )
        diagonal = float(np.hypot(box[2], box[3]))
        errors_3d = []
        constrained_errors_3d = []
        for index, name in enumerate(names):
            gt_3d = safe_3d(extractor, xyz, ground_truth[index, :2])
            pred_3d = safe_3d(extractor, xyz, prediction[index])
            constrained_3d = safe_3d(extractor, xyz, snapped_prediction[index])
            error_3d = float(np.linalg.norm(pred_3d - gt_3d)) if (
                gt_3d is not None and pred_3d is not None
            ) else float("nan")
            constrained_error_3d = float(np.linalg.norm(constrained_3d - gt_3d)) if (
                gt_3d is not None and constrained_3d is not None
            ) else float("nan")
            errors_3d.append(error_3d)
            constrained_errors_3d.append(constrained_error_3d)
            detail_rows.append({
                "sample": record["sample"],
                "landmark_index": index,
                "landmark": name,
                "gt_u": float(ground_truth[index, 0]),
                "gt_v": float(ground_truth[index, 1]),
                "pred_u": float(prediction[index, 0]),
                "pred_v": float(prediction[index, 1]),
                "snapped_u": float(snapped_prediction[index, 0]),
                "snapped_v": float(snapped_prediction[index, 1]),
                "snap_to_mask_px": float(snap_distances[index]),
                "confidence": float(keypoint_conf[index]),
                "error_px": float(pixel_errors[index]),
                "constrained_error_px": float(constrained_pixel_errors[index]),
                "error_normalized_bbox_diagonal": float(pixel_errors[index] / diagonal),
                "error_3d_mm": error_3d,
                "constrained_error_3d_mm": constrained_error_3d,
            })
        finite_3d = np.asarray(errors_3d)[np.isfinite(errors_3d)]
        finite_constrained_3d = np.asarray(constrained_errors_3d)
        finite_constrained_3d = finite_constrained_3d[np.isfinite(finite_constrained_3d)]
        sample_rows.append({
            "sample": record["sample"],
            "mean_error_px": float(np.mean(pixel_errors)),
            "max_error_px": float(np.max(pixel_errors)),
            "mean_error_3d_mm": float(np.mean(finite_3d)) if len(finite_3d) else float("nan"),
            "mean_constrained_error_px": float(np.mean(constrained_pixel_errors)),
            "mean_constrained_error_3d_mm": (
                float(np.mean(finite_constrained_3d))
                if len(finite_constrained_3d) else float("nan")
            ),
            "mean_keypoint_confidence": float(np.mean(keypoint_conf)),
            "box_confidence": float(result.boxes.conf[box_index].item()),
        })
        summary = (
            f"{record['sample']} | mean {np.mean(pixel_errors):.1f}px | "
            f"3D {sample_rows[-1]['mean_error_3d_mm']:.1f}mm"
        )
        overlay = draw_overlay(
            image, names, extractor.SKELETON_EDGES, ground_truth,
            prediction, keypoint_conf, summary,
        )
        cv2.imwrite(str(overlay_dir / f"{record['sample']}_pose_error.png"), overlay)

    elapsed = time.perf_counter() - start
    if not detail_rows:
        raise RuntimeError("No successful pose detections")
    pixel = np.asarray([row["error_px"] for row in detail_rows])
    constrained_pixel = np.asarray([
        row["constrained_error_px"] for row in detail_rows
    ])
    normalized = np.asarray([row["error_normalized_bbox_diagonal"] for row in detail_rows])
    error_3d = np.asarray([row["error_3d_mm"] for row in detail_rows])
    error_3d = error_3d[np.isfinite(error_3d)]
    constrained_error_3d = np.asarray([
        row["constrained_error_3d_mm"] for row in detail_rows
    ])
    constrained_error_3d = constrained_error_3d[np.isfinite(constrained_error_3d)]
    confidence = np.asarray([row["confidence"] for row in detail_rows])
    per_landmark = {}
    grouped = defaultdict(list)
    for row in detail_rows:
        grouped[row["landmark"]].append(row)
    for name in names:
        rows = grouped[name]
        per_landmark[name] = {
            "mean_error_px": float(np.mean([row["error_px"] for row in rows])),
            "p90_error_px": percentile([row["error_px"] for row in rows], 90),
            "mean_error_3d_mm": float(np.nanmean([row["error_3d_mm"] for row in rows])),
            "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        }

    report = {
        "schema": "robot3t-pants-pose-evaluation-v1",
        "model": str(args.model.resolve()),
        "split": args.split,
        "sample_count": len(records),
        "detected_samples": len(sample_rows),
        "missed_samples": missed,
        "detection_rate_percent": 100.0 * len(sample_rows) / len(records),
        "keypoint_observation_count": len(detail_rows),
        "mean_error_px": float(pixel.mean()),
        "median_error_px": float(np.median(pixel)),
        "p90_error_px": percentile(pixel, 90),
        "max_error_px": float(pixel.max()),
        "mean_normalized_error_percent_bbox_diagonal": float(normalized.mean() * 100.0),
        "pck_20px_percent": float(np.mean(pixel <= 20.0) * 100.0),
        "pck_40px_percent": float(np.mean(pixel <= 40.0) * 100.0),
        "mean_error_3d_mm": float(error_3d.mean()),
        "median_error_3d_mm": float(np.median(error_3d)),
        "p90_error_3d_mm": percentile(error_3d, 90),
        "constrained_to_mask": {
            "mean_error_px": float(constrained_pixel.mean()),
            "median_error_px": float(np.median(constrained_pixel)),
            "p90_error_px": percentile(constrained_pixel, 90),
            "pck_20px_percent": float(np.mean(constrained_pixel <= 20.0) * 100.0),
            "pck_40px_percent": float(np.mean(constrained_pixel <= 40.0) * 100.0),
            "mean_error_3d_mm": float(constrained_error_3d.mean()),
            "median_error_3d_mm": float(np.median(constrained_error_3d)),
            "p90_error_3d_mm": percentile(constrained_error_3d, 90),
        },
        "mean_keypoint_confidence": float(confidence.mean()),
        "elapsed_seconds": elapsed,
        "mean_end_to_end_ms_per_sample": 1000.0 * elapsed / len(records),
        "per_landmark": per_landmark,
    }
    report_path = args.output / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    for path, rows in ((args.output / "keypoint_errors.csv", detail_rows),
                       (args.output / "sample_errors.csv", sample_rows)):
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
