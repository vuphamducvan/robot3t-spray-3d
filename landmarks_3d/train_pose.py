"""Train the 12-keypoint pants pose baseline on a small GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path("landmarks_3d/datasets/pants_pose_12/pants_pose_12.yaml"))
    parser.add_argument("--model", default="yolo26n-pose.pt")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", type=Path, default=Path("landmarks_3d/runs"))
    parser.add_argument("--name", default="pants_landmarks_yolo26n_pose")
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access the GPU")

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=False,
        patience=args.patience,
        pretrained=True,
        optimizer="auto",
        amp=True,
        cache=False,
        plots=True,
        seed=20261109,
        deterministic=True,
        close_mosaic=10,
        fliplr=0.5,
    )
    save_dir = Path(results.save_dir)
    summary = {
        "save_dir": str(save_dir),
        "best_weights": str(save_dir / "weights" / "best.pt"),
        "last_weights": str(save_dir / "weights" / "last.pt"),
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
    }
    summary_path = save_dir / "robot3t_training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
