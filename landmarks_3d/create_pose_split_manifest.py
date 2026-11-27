"""Create a fixed chronological train/val/test split and landmark review queue."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def numeric_id(stem):
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else 10**9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--ply-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=25)
    parser.add_argument("--test-count", type=int, default=25)
    args = parser.parse_args()

    ply_paths = sorted(args.ply_dir.glob("pcl_*.ply"), key=lambda p: numeric_id(p.stem))
    expected = args.train_count + args.val_count + args.test_count
    if len(ply_paths) != expected:
        parser.error(f"Expected {expected} PLY files, found {len(ply_paths)}")

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for ply_path in ply_paths:
        sample_id = numeric_id(ply_path.stem)
        image_path = args.image_dir / f"image_{sample_id}.png"
        json_path = args.labels_dir / ply_path.stem / f"{ply_path.stem}_landmarks_3d.json"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing landmark JSON: {json_path}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        quality = payload.get("model_quality", {})
        rows.append({
            "sample": ply_path.stem,
            "sample_id": sample_id,
            "split": "",
            "review_status": payload.get("review_status", "human_reviewed"),
            "annotation_source": payload.get("annotation_source", "legacy_human_label"),
            "mean_keypoint_confidence": quality.get("mean_keypoint_confidence", ""),
            "maximum_snap_to_mask_px": quality.get("maximum_snap_to_mask_px", ""),
            "image": str(image_path.resolve()),
            "ply": str(ply_path.resolve()),
            "json": str(json_path.resolve()),
        })

    reviewed = [row for row in rows if row["review_status"] != "needs_review"]
    unreviewed = [row for row in rows if row["review_status"] == "needs_review"]
    train_from_unreviewed = args.train_count - len(reviewed)
    if train_from_unreviewed < 0:
        parser.error(
            f"Reviewed labels ({len(reviewed)}) exceed train count ({args.train_count})"
        )
    expected_unreviewed = train_from_unreviewed + args.val_count + args.test_count
    if len(unreviewed) != expected_unreviewed:
        parser.error(
            f"Need {expected_unreviewed} unreviewed labels for requested split, "
            f"found {len(unreviewed)}"
        )
    for row in reviewed:
        row["split"] = "train"
    for index, row in enumerate(unreviewed):
        if index < train_from_unreviewed:
            row["split"] = "train"
        elif index < train_from_unreviewed + args.val_count:
            row["split"] = "val"
        else:
            row["split"] = "test"
    rows.sort(key=lambda row: int(row["sample_id"]))

    manifest_path = args.output / "pose_250_split.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    split_priority = {"val": 0, "test": 1, "train": 2}
    review_rows = [row for row in rows if row["review_status"] == "needs_review"]
    review_rows.sort(key=lambda row: (
        split_priority[row["split"]],
        -float(row["maximum_snap_to_mask_px"] or 0.0),
        int(row["sample_id"]),
    ))
    queue_path = args.output / "review_queue.csv"
    with queue_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(review_rows)

    split_counts = {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "val", "test")
    }
    review_counts = {
        split: sum(
            row["split"] == split and row["review_status"] == "needs_review"
            for row in rows
        )
        for split in ("train", "val", "test")
    }
    report = {
        "schema": "robot3t-pose-split-v1",
        "split_strategy": (
            "all legacy human-reviewed labels in train; remaining chronological "
            "AI-prelabels fill train, then independent val and test"
        ),
        "total_count": len(rows),
        "split_counts": split_counts,
        "human_reviewed_count": sum(
            row["review_status"] != "needs_review" for row in rows
        ),
        "needs_review_count": len(review_rows),
        "needs_review_by_split": review_counts,
        "manifest": str(manifest_path.resolve()),
        "review_queue": str(queue_path.resolve()),
        "review_order": "validation, test, train; worst mask snap first",
        "training_rule": "Do not train until every selected row is human_reviewed",
    }
    report_path = args.output / "pose_250_split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
