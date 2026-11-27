"""Run report methods P1 and P3 on organized Zivid PLY samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from extractor import PantsLandmarks3D
from predict_pose_3d import predict_landmarks
from trajectory_methods import (
    create_p3_template,
    generate_p1_zigzag,
    render_trajectory_preview,
    save_path_bundle,
    warp_p3_template,
)


def load_sample(extractor, ply_path, pose_model=None, pose_args=None):
    xyz, bgr, _ = extractor.detector.load_ply(str(ply_path))
    plane = extractor.detector.fit_dominant_plane(xyz)
    mask, height = extractor.detector.segment_pants(xyz, bgr, plane)
    if pose_model is None:
        landmarks = extractor.extract_landmarks(xyz, bgr, mask, height, plane)
    else:
        landmarks, _ = predict_landmarks(
            pose_model, extractor, xyz, bgr, mask, plane, **pose_args
        )
    if not landmarks:
        raise RuntimeError(f"Could not extract 12 landmarks from {ply_path}")
    return xyz, bgr, mask, plane, landmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-ply", type=Path, required=True,
                        help="Reference garment used to build the P3 template")
    parser.add_argument("--target-ply", type=Path,
                        help="Target garment for P3 warp; defaults to reference")
    parser.add_argument("--output", type=Path, default=Path("output_landmarks/methods"))
    parser.add_argument("--spacing-mm", type=float, default=25.0)
    parser.add_argument("--inset-mm", type=float, default=5.0)
    parser.add_argument("--waypoint-mm", type=float, default=8.0)
    parser.add_argument("--pose-model", type=Path,
                        help="Optional YOLO-Pose best.pt for learned P3 landmarks")
    parser.add_argument("--pose-imgsz", type=int, default=640)
    parser.add_argument("--pose-conf", type=float, default=0.10)
    parser.add_argument("--pose-device", default="0")
    args = parser.parse_args()

    target_ply = args.target_ply or args.reference_ply
    extractor = PantsLandmarks3D()
    pose_model = YOLO(str(args.pose_model)) if args.pose_model else None
    pose_args = {
        "imgsz": args.pose_imgsz,
        "conf": args.pose_conf,
        "device": args.pose_device,
    }
    ref_xyz, ref_bgr, ref_mask, _, ref_landmarks = load_sample(
        extractor, args.reference_ply, pose_model, pose_args
    )
    p1 = generate_p1_zigzag(
        ref_mask, ref_xyz, extractor, args.spacing_mm, args.inset_mm, args.waypoint_mm
    )
    p1_preview = render_trajectory_preview(ref_bgr, ref_mask, p1, "P1 - Zigzag / Boustrophedon")
    save_path_bundle(p1, args.output, "p1_reference", p1_preview, {
        "source_ply": str(args.reference_ply.resolve()),
    })

    template = create_p3_template(
        ref_landmarks, extractor.LANDMARK_NAMES, p1
    )
    template_path = args.output / "p3_landmark_template.json"
    args.output.mkdir(parents=True, exist_ok=True)
    template_path.write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if target_ply.resolve() == args.reference_ply.resolve():
        target_xyz, target_bgr, target_mask = ref_xyz, ref_bgr, ref_mask
        target_landmarks = ref_landmarks
    else:
        target_xyz, target_bgr, target_mask, _, target_landmarks = load_sample(
            extractor, target_ply, pose_model, pose_args
        )
    p3 = warp_p3_template(
        template, target_landmarks, target_mask, target_xyz, extractor
    )
    p3_preview = render_trajectory_preview(
        target_bgr, target_mask, p3, "P3 - Landmark template / Piecewise affine"
    )
    save_path_bundle(p3, args.output, "p3_target", p3_preview, {
        "reference_ply": str(args.reference_ply.resolve()),
        "target_ply": str(target_ply.resolve()),
        "template": str(template_path.resolve()),
    })

    landmark_preview = extractor.render_landmarks_overlay(
        target_bgr, target_mask, target_landmarks
    )
    cv2.imwrite(str(args.output / "p3_target_landmarks.png"), landmark_preview)
    print(json.dumps({
        "reference": str(args.reference_ply),
        "target": str(target_ply),
        "p1_waypoints": len(p1["waypoints"]),
        "p3_waypoints": len(p3["waypoints"]),
        "p3_projected_outside": p3["projected_outside_count"],
        "landmark_source": "yolo_pose" if pose_model else "geometry",
        "pose_model": str(args.pose_model.resolve()) if args.pose_model else None,
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
