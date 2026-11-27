"""Create non-destructive YOLO-Pose prelabels for unlabeled organized PLY files."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO

from extractor import PantsLandmarks3D
from predict_pose_3d import predict_landmarks, render_prediction


def numeric_id(path):
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else 10**9


def output_paths(output_dir, stem):
    sample_dir = output_dir / stem
    return {
        "dir": sample_dir,
        "json": sample_dir / f"{stem}_landmarks_3d.json",
        "pose": sample_dir / f"{stem}_yolo_pose.txt",
        "overlay": sample_dir / f"{stem}_landmarks_overlay.png",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ply-dir", type=Path,
                        default=Path(r"D:\Download\dataset\_3D"))
    parser.add_argument("--output", type=Path,
                        default=Path("output_landmarks/gui_labels"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--limit", type=int,
                        help="Maximum new prelabels to create (for testing)")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")
    ply_files = sorted(args.ply_dir.glob("*.ply"), key=numeric_id)
    if not ply_files:
        parser.error(f"No PLY files found in {args.ply_dir}")
    args.output.mkdir(parents=True, exist_ok=True)

    extractor = PantsLandmarks3D()
    model = YOLO(str(args.model))
    created = []
    skipped_existing = []
    failed = []
    for ply_path in ply_files:
        paths = output_paths(args.output, ply_path.stem)
        # Manual and previous labels are immutable in batch mode.
        if paths["json"].is_file():
            skipped_existing.append(ply_path.stem)
            continue
        if args.limit is not None and len(created) >= args.limit:
            break
        try:
            xyz, bgr, _ = extractor.detector.load_ply(str(ply_path))
            plane = extractor.detector.fit_dominant_plane(xyz)
            mask, _ = extractor.detector.segment_pants(xyz, bgr, plane)
            landmarks, quality = predict_landmarks(
                model, extractor, xyz, bgr, mask, plane,
                imgsz=args.imgsz, conf=args.conf, device=args.device,
            )
            paths["dir"].mkdir(parents=True, exist_ok=True)
            extractor.export_yolo_pose_label(
                landmarks, str(paths["pose"]), bgr.shape[1], bgr.shape[0],
            )
            cv2.imwrite(
                str(paths["overlay"]),
                render_prediction(extractor, bgr, mask, landmarks, quality),
            )
            payload = {
                "schema": "robot3t-pants-landmarks-p3-v1",
                "source_ply": str(ply_path.resolve()),
                "annotation_source": "yolo_pose_prelabel",
                "review_status": "needs_review",
                "review_required": True,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "model": str(args.model.resolve()),
                "model_quality": quality,
                "plane_equation": {
                    "a": float(plane["a"]), "b": float(plane["b"]),
                    "c": float(plane["c"]),
                    "normal": [float(value) for value in plane["normal"]],
                },
                "landmarks_count": len(landmarks),
                "landmark_order": list(extractor.LANDMARK_NAMES),
                "landmarks": landmarks,
                "skeleton_edges": extractor.SKELETON_EDGES,
            }
            # JSON is written last; its presence marks a complete prelabel.
            paths["json"].write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            created.append({
                "sample": ply_path.stem,
                "json": str(paths["json"].resolve()),
                "mean_keypoint_confidence": quality["mean_keypoint_confidence"],
                "maximum_snap_to_mask_px": quality["maximum_snap_to_mask_px"],
            })
            print(f"[CREATED] {ply_path.stem}")
        except Exception as exc:
            failed.append({"sample": ply_path.stem, "error": str(exc)})
            print(f"[FAILED] {ply_path.stem}: {exc}")

    report = {
        "schema": "robot3t-pose-prelabel-batch-v1",
        "model": str(args.model.resolve()),
        "ply_dir": str(args.ply_dir.resolve()),
        "output": str(args.output.resolve()),
        "ply_count": len(ply_files),
        "created_count": len(created),
        "skipped_existing_count": len(skipped_existing),
        "failed_count": len(failed),
        "created": created,
        "skipped_existing": skipped_existing,
        "failed": failed,
        "safety": "Existing JSON labels were never overwritten",
    }
    report_path = args.output / "_auto_prelabel_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
