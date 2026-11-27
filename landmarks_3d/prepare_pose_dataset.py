"""Build a YOLO26 pose dataset from reviewed 12-landmark JSON files and PLY RGB."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from extractor import PantsLandmarks3D


def numeric_id(stem):
    digits = "".join(character for character in stem if character.isdigit())
    return int(digits) if digits else 10**9


def deterministic_split(stem, val_fraction, seed):
    digest = hashlib.sha256(f"{seed}:{stem}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    return "val" if value < val_fraction else "train"


def validate_landmarks(payload, names, width, height, json_path):
    landmarks = payload.get("landmarks")
    if not isinstance(landmarks, dict):
        raise ValueError(f"Missing landmarks object: {json_path}")
    missing = [name for name in names if name not in landmarks]
    if missing:
        raise ValueError(f"Missing landmarks {missing}: {json_path}")

    checked = {}
    for name in names:
        item = landmarks[name]
        u = int(item["pixel_u"])
        v = int(item["pixel_v"])
        xyz = np.asarray(item["coord_3d_mm"], dtype=np.float64)
        normal = np.asarray(item["normal_vector"], dtype=np.float64)
        if not (0 <= u < width and 0 <= v < height):
            raise ValueError(f"{name} is outside {width}x{height}: {json_path}")
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            raise ValueError(f"Invalid 3D coordinate for {name}: {json_path}")
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError(f"Invalid normal for {name}: {json_path}")
        normal_length = float(np.linalg.norm(normal))
        if not 0.5 <= normal_length <= 1.5:
            raise ValueError(f"Invalid normal length for {name}: {json_path}")
        checked[name] = (u, v)
    return checked


def pose_label_line(landmarks, names, width, height, padding_fraction=0.025):
    points = np.asarray([landmarks[name] for name in names], dtype=np.float64)
    x_min = max(0.0, float(points[:, 0].min()) - padding_fraction * width)
    x_max = min(float(width - 1), float(points[:, 0].max()) + padding_fraction * width)
    y_min = max(0.0, float(points[:, 1].min()) - padding_fraction * height)
    y_max = min(float(height - 1), float(points[:, 1].max()) + padding_fraction * height)
    center_x = (x_min + x_max) / (2.0 * width)
    center_y = (y_min + y_max) / (2.0 * height)
    box_width = (x_max - x_min) / width
    box_height = (y_max - y_min) / height
    values = ["0", f"{center_x:.6f}", f"{center_y:.6f}",
              f"{box_width:.6f}", f"{box_height:.6f}"]
    for u, v in points:
        values.extend((f"{u / width:.6f}", f"{v / height:.6f}", "2"))
    return " ".join(values) + "\n", (x_min, y_min, x_max, y_max)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply-dir", type=Path, default=Path(r"D:\Download\dataset\_3D"))
    parser.add_argument("--labels-dir", type=Path,
                        default=Path("output_landmarks/gui_labels"))
    parser.add_argument("--output", type=Path,
                        default=Path("landmarks_3d/datasets/pants_pose_12"))
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--split-manifest", type=Path,
                        help="CSV containing sample and fixed split columns")
    parser.add_argument("--include-unreviewed", action="store_true",
                        help="Include AI prelabels marked needs_review (unsafe by default)")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output already exists and is not empty: {args.output}")
    if not 0.05 <= args.val_fraction <= 0.50:
        parser.error("--val-fraction must be between 0.05 and 0.50")

    extractor = PantsLandmarks3D()
    names = list(extractor.LANDMARK_NAMES)
    json_files = sorted(
        args.labels_dir.glob("pcl_*/*_landmarks_3d.json"),
        key=lambda path: numeric_id(path.parent.name),
    )
    if not json_files:
        parser.error(f"No reviewed landmark JSON files found in {args.labels_dir}")

    split_lookup = None
    enabled_splits = ("train", "val")
    if args.split_manifest:
        with args.split_manifest.open(newline="", encoding="utf-8-sig") as stream:
            split_lookup = {
                row["sample"]: row["split"] for row in csv.DictReader(stream)
            }
        enabled_splits = ("train", "val", "test")
    for split in enabled_splits:
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = []
    errors = []
    skipped_unreviewed = []
    split_counts = {split: 0 for split in enabled_splits}
    for json_path in json_files:
        stem = json_path.parent.name
        ply_path = args.ply_dir / f"{stem}.ply"
        if not ply_path.is_file():
            errors.append(f"Missing PLY for {stem}: {ply_path}")
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if (payload.get("review_status") == "needs_review"
                    and not args.include_unreviewed):
                skipped_unreviewed.append(stem)
                continue
            xyz, bgr, _ = extractor.detector.load_ply(str(ply_path))
            height, width = bgr.shape[:2]
            landmarks = validate_landmarks(payload, names, width, height, json_path)
            if split_lookup is None:
                split = deterministic_split(stem, args.val_fraction, args.seed)
            else:
                if stem not in split_lookup:
                    raise ValueError(f"Sample missing from split manifest: {stem}")
                split = split_lookup[stem]
                if split not in enabled_splits:
                    raise ValueError(f"Invalid split '{split}' for {stem}")
            image_path = args.output / "images" / split / f"{stem}.png"
            label_path = args.output / "labels" / split / f"{stem}.txt"
            if not cv2.imwrite(str(image_path), bgr):
                raise RuntimeError(f"Could not write image {image_path}")
            line, bbox = pose_label_line(landmarks, names, width, height)
            label_path.write_text(line, encoding="utf-8")
            split_counts[split] += 1
            records.append({
                "sample": stem,
                "split": split,
                "source_ply": str(ply_path.resolve()),
                "source_json": str(json_path.resolve()),
                "image": str(image_path.resolve()),
                "label": str(label_path.resolve()),
                "width": width,
                "height": height,
                "keypoint_count": len(landmarks),
                "bbox_x1": round(bbox[0], 2),
                "bbox_y1": round(bbox[1], 2),
                "bbox_x2": round(bbox[2], 2),
                "bbox_y2": round(bbox[3], 2),
            })
        except Exception as exc:
            errors.append(f"{stem}: {exc}")

    if errors:
        error_path = args.output / "validation_errors.txt"
        error_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
        raise RuntimeError(f"Dataset validation failed; see {error_path}")
    if min(split_counts.values()) < 2:
        raise RuntimeError(f"Split is too small: {split_counts}")
    if split_lookup is not None:
        unused = sorted(set(split_lookup) - {record["sample"] for record in records})
        if unused:
            raise RuntimeError(f"Split manifest has samples without labels: {unused}")

    # Horizontal flip swaps anatomical left/right while keeping center/crotch.
    flip_idx = [2, 1, 0, 3, 5, 4, 7, 6, 11, 10, 9, 8]
    data_yaml = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pants"},
        "kpt_shape": [len(names), 3],
        "flip_idx": flip_idx,
        "landmark_names": names,
    }
    if "test" in enabled_splits:
        data_yaml["test"] = "images/test"
    yaml_path = args.output / "pants_pose_12.yaml"
    yaml_path.write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    manifest_path = args.output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    report = {
        "schema": "robot3t-pants-pose-dataset-v1",
        "sample_count": len(records),
        "train_count": split_counts["train"],
        "val_count": split_counts["val"],
        "landmark_count": len(names),
        "landmark_names": names,
        "flip_idx": flip_idx,
        "all_labels_valid": True,
        "skipped_unreviewed_count": len(skipped_unreviewed),
        "skipped_unreviewed": skipped_unreviewed,
        "image_source": "RGB embedded in organized Zivid PLY",
        "split_method": (
            f"fixed manifest: {args.split_manifest.resolve()}"
            if args.split_manifest else f"sha256(seed={args.seed}, sample_id)"
        ),
        "dataset_yaml": str(yaml_path.resolve()),
        "manifest": str(manifest_path.resolve()),
    }
    if "test" in split_counts:
        report["test_count"] = split_counts["test"]
    report_path = args.output / "validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
