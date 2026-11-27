"""Export the complete garment outline in the Zivid camera frame (millimetres).

The isolated garment mesh in this project is stored in Unity World metres.  The
scene contains the exact camera-to-Unity and robot-Global transforms used when
that mesh was created.  This tool extracts a closed outline from the mesh,
re-expresses every outline point in the original camera frame, and writes an
auditable CSV for the normal camera -> robot conversion pipeline.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from .coordinate_frames import apply_points, unity_scene_transform_mm, unity_transform_id
    from .solve_ik_cr10a import load_unity_scene_frames
except ImportError:  # Cho phép chạy trực tiếp file này bằng Python.
    from coordinate_frames import apply_points, unity_scene_transform_mm, unity_transform_id
    from solve_ik_cr10a import load_unity_scene_frames


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_obj_vertices(path: Path) -> np.ndarray:
    vertices = []
    with path.open("r", encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            if line.startswith("v "):
                fields = line.split()
                vertices.append((float(fields[1]), float(fields[2]), float(fields[3])))
    result = np.asarray(vertices, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 100:
        raise ValueError("OBJ must contain at least 100 finite XYZ vertices.")
    if not np.isfinite(result).all():
        raise ValueError("OBJ contains NaN or infinity.")
    return result


def extract_outline(vertices: np.ndarray, spacing_m: float):
    """Extract the largest external XZ contour and sample the upper surface."""
    resolution = 0.002
    x_min, x_max = vertices[:, 0].min(), vertices[:, 0].max()
    z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()
    width = int(np.ceil((x_max - x_min) / resolution)) + 20
    height = int(np.ceil((z_max - z_min) / resolution)) + 20
    px = np.rint((vertices[:, 0] - x_min) / resolution + 10).astype(np.int32)
    py = np.rint((vertices[:, 2] - z_min) / resolution + 10).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[py, px] = 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No external garment contour was found.")
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    contour_xz = np.column_stack((
        x_min + (contour[:, 0] - 10) * resolution,
        z_min + (contour[:, 1] - 10) * resolution,
    ))
    closed = np.vstack((contour_xz, contour_xz[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    perimeter = float(cumulative[-1])
    count = max(3, int(round(perimeter / spacing_m)))
    # Include the endpoint so the commanded trajectory closes exactly.
    distances = np.linspace(0.0, perimeter, count + 1, endpoint=True)
    surface_xz = vertices[:, (0, 2)]
    radius_sq = 0.008 ** 2
    samples = []
    heights = []
    # Sample unique contour points first.  The closing duplicate is appended
    # after circular height smoothing.
    for distance in distances[:-1]:
        wrapped = distance
        segment = min(np.searchsorted(cumulative, wrapped, side="right") - 1,
                      len(lengths) - 1)
        fraction = (wrapped - cumulative[segment]) / max(lengths[segment], 1e-12)
        xz = closed[segment] * (1.0 - fraction) + closed[segment + 1] * fraction
        delta = surface_xz - xz
        distance_sq = np.einsum("ij,ij->i", delta, delta)
        nearby = np.flatnonzero(distance_sq <= radius_sq)
        if len(nearby) == 0:
            nearby = np.asarray([int(np.argmin(distance_sq))])
        # Use the contour XZ itself.  A robust upper-surface percentile avoids
        # snapping sideways to arbitrary mesh vertices and rejects isolated
        # height spikes near folded boundaries.
        heights.append(float(np.percentile(vertices[nearby, 1], 85.0)))
        samples.append((xz[0], 0.0, xz[1]))
    samples = np.asarray(samples, dtype=np.float64)
    heights = np.asarray(heights, dtype=np.float64)

    def circular_median(values, width):
        half = width // 2
        padded = np.r_[values[-half:], values, values[:half]]
        return np.asarray([np.median(padded[i:i + width]) for i in range(len(values))])

    heights = circular_median(heights, 9)
    # A short circular mean removes millimetre-scale point-cloud noise while
    # retaining the slowly varying 2.5D cloth height.
    half = 2
    padded = np.r_[heights[-half:], heights, heights[:half]]
    heights = np.convolve(padded, np.ones(5) / 5.0, mode="valid")
    samples[:, 1] = heights
    samples = np.vstack((samples, samples[0]))
    return samples, distances, mask, perimeter, (x_min, z_min, resolution)


def write_preview(path: Path, mask, world_points, raster):
    x_min, z_min, resolution = raster
    canvas = np.zeros((*mask.shape, 3), dtype=np.uint8)
    canvas[mask > 0] = (90, 90, 90)
    pixels = np.column_stack((
        np.rint((world_points[:, 0] - x_min) / resolution + 10).astype(int),
        np.rint((world_points[:, 2] - z_min) / resolution + 10).astype(int),
    )).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pixels], True, (0, 0, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write preview: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--spacing-mm", type=float, default=5.0)
    args = parser.parse_args(argv)
    meta_path = args.out.with_suffix(".meta.json")
    for path in (args.out, meta_path, args.preview):
        if path.exists():
            parser.error(f"Refusing to overwrite {path}; rename the old output first.")
    if not 1.0 <= args.spacing_mm <= 25.0:
        parser.error("--spacing-mm must be between 1 and 25 mm.")

    vertices = read_obj_vertices(args.mesh)
    world_points_m, distance_m, mask, perimeter_m, raster = extract_outline(
        vertices, args.spacing_mm / 1000.0)
    camera_origin_m, _, global_to_world_m, _ = load_unity_scene_frames(str(args.scene))
    camera_to_global_mm = unity_scene_transform_mm(camera_origin_m, global_to_world_m)
    world_to_global_m = np.linalg.inv(global_to_world_m)
    global_points_mm = (
        np.c_[world_points_m, np.ones(len(world_points_m))] @ world_to_global_m.T
    )[:, :3] * 1000.0
    global_to_camera_mm = np.linalg.inv(camera_to_global_mm)
    camera_points_mm = apply_points(
        global_points_mm, global_to_camera_mm, allow_reflection=True)
    reconstructed = apply_points(
        camera_points_mm, camera_to_global_mm, allow_reflection=True)
    round_trip_error = np.linalg.norm(reconstructed - global_points_mm, axis=1)
    # The garment is laid on the table.  A fixed camera -Z normal gives a
    # stable downward spray direction after conversion to robot Global +Z.
    camera_normal = np.array([0.0, 0.0, -1.0])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(camera_points_mm, axis=0), axis=1))]
    fields = [
        "index", "distance_mm", "arc_length_mm", "x_mm", "y_mm", "z_mm",
        "normal_x", "normal_y", "normal_z", "frame_id", "unit",
        "coordinate_scope", "point_role", "path_closed",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (point, source_distance, actual_distance) in enumerate(
                zip(camera_points_mm, distance_m * 1000.0, arc)):
            writer.writerow({
                "index": index,
                "distance_mm": f"{source_distance:.9f}",
                "arc_length_mm": f"{actual_distance:.9f}",
                "x_mm": f"{point[0]:.9f}",
                "y_mm": f"{point[1]:.9f}",
                "z_mm": f"{point[2]:.9f}",
                "normal_x": f"{camera_normal[0]:.12f}",
                "normal_y": f"{camera_normal[1]:.12f}",
                "normal_z": f"{camera_normal[2]:.12f}",
                "frame_id": "camera_zivid", "unit": "mm",
                "coordinate_scope": "derived_from_isolated_unity_world_mesh",
                "point_role": "surface_point_no_standoff_offset",
                "path_closed": "true",
            })
    write_preview(args.preview, mask, world_points_m, raster)
    metadata = {
        "schema": "cr10a.full-pants-camera-outline.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_mesh": str(args.mesh.resolve()),
        "source_mesh_sha256": sha256(args.mesh),
        "scene": str(args.scene.resolve()),
        "scene_sha256": sha256(args.scene),
        "frame_id": "camera_zivid", "unit": "mm",
        "point_count": int(len(camera_points_mm)),
        "unique_contour_samples": int(len(camera_points_mm) - 1),
        "path_closed_by_repeated_first_point": True,
        "nominal_spacing_mm": float(args.spacing_mm),
        "contour_perimeter_mm": perimeter_m * 1000.0,
        "actual_closed_arc_length_mm": float(arc[-1]),
        "normal_strategy": "fixed_camera_minus_Z_for_flat_2_5D_garment",
        "camera_to_unity_global_transform_id": unity_transform_id(camera_to_global_mm),
        "maximum_round_trip_error_mm": float(round_trip_error.max()),
        "provenance_note": (
            "The isolated mesh is stored in Unity World metres from the captured cloud. "
            "Points are re-expressed in camera_zivid mm using the inverse audited scene mapping."
        ),
        "physical_robot_calibration": False,
        "robot_execution_authorized": False,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
