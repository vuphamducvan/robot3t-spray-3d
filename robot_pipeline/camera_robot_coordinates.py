"""Offline tools for this project's camera, Unity Global and physical base frames."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np

try:
    from .coordinate_frames import (
        apply_normals, apply_points, error_statistics, fit_rigid_transform,
        points_array, unity_scene_transform_mm, unity_transform_id, validate_transform,
    )
except ImportError:  # Cho phép chạy trực tiếp file này bằng Python.
    from coordinate_frames import (
        apply_normals, apply_points, error_statistics, fit_rigid_transform,
        points_array, unity_scene_transform_mm, unity_transform_id, validate_transform,
    )

ROOT = Path(__file__).resolve().parent
SCHEMA = "cr10a.camera-coordinates.v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_new(*paths):
    for path in paths:
        if Path(path).exists():
            raise ValueError(f"Refusing to overwrite {path}; choose a new output name.")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no data rows: {path}")
    return names, rows


def numeric_columns(rows, columns):
    result = []
    for line_number, row in enumerate(rows, 2):
        try:
            result.append([float(row[c]) for c in columns])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CSV row {line_number}: fill numeric columns {columns}.") from exc
    return points_array(result, ",".join(columns))


def load_record(path, *, allow_synthetic=False):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record.get("unit") != "mm":
        raise ValueError("Transform must use this schema and unit=mm.")
    if record.get("source_frame") != "camera_zivid":
        raise ValueError("Transform source_frame must be camera_zivid.")
    scope = record.get("scope")
    frames = {"unity_scene_only": "unity_robot_global",
              "physical_point_pairs": "robot_base",
              "synthetic_math_only": "synthetic_robot_base"}
    if scope not in frames or record.get("target_frame") != frames[scope]:
        raise ValueError("Transform scope/target_frame is inconsistent.")
    if scope == "synthetic_math_only" and not allow_synthetic:
        raise ValueError("Synthetic transform refused. Only math tests may use --allow-synthetic.")
    matrix = validate_transform(record["matrix"], allow_reflection=scope == "unity_scene_only")
    return record, matrix


def check_cloud_object_identity(scene_text):
    """The existing loader stores world vertices as local vertices under this object."""
    docs = re.split(r"(?=^--- !u!)", scene_text, flags=re.MULTILINE)
    loaders = [d for d in docs if "Assembly-CSharp::PLYDirectLoader" in d]
    if len(loaders) != 1:
        raise ValueError("Expected exactly one PLYDirectLoader in the scene.")
    object_match = re.search(r"m_GameObject: \{fileID: (\d+)\}", loaders[0])
    transform = next(
        (d for d in docs if re.match(r"--- !u!4 &", d)
         and f"m_GameObject: {{fileID: {object_match[1]}}}" in d), None)
    if transform is None:
        raise ValueError("Could not find the point-cloud object's Transform.")
    expected = {
        "m_LocalPosition": (0., 0., 0.),
        "m_LocalScale": (1., 1., 1.),
        "m_LocalRotation": (0., 0., 0., 1.),
    }
    for key, values in expected.items():
        match = re.search(rf"^  {key}: \{{([^}}]+)\}}", transform, re.MULTILINE)
        if match is None:
            raise ValueError(f"Missing {key} on point-cloud object.")
        actual = [float(t.split(":")[1]) for t in match[1].split(",")]
        if not np.allclose(actual, values, atol=1e-7, rtol=0):
            raise ValueError("Point-cloud object must be at world origin, identity rotation, "
                             "unit scale for the existing Python/Unity mapping.")
    if "m_Father: {fileID: 0}" not in transform:
        raise ValueError("Point-cloud object has a parent; existing mapping assumes a world root.")
    if not re.search(r"^  alignWithCameraRig: 1\s*$", loaders[0], re.MULTILINE):
        raise ValueError("Expected alignWithCameraRig enabled, matching the existing raw PLY mapping.")


def command_audit(args):
    out = args.out.resolve()
    ensure_new(out)
    scene = args.scene.resolve()
    scene_text = scene.read_text(encoding="utf-8")
    check_cloud_object_identity(scene_text)
    script = ROOT / "solve_ik_cr10a.py"
    spec = importlib.util.spec_from_file_location("project_ik_for_scene_audit", script)
    if spec is None or spec.loader is None:
        raise ValueError("Could not import the project's scene reader.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    origin, cloud, global_matrix, _ = module.load_unity_scene_frames(str(scene))
    matrix = unity_scene_transform_mm(origin, global_matrix)
    record = {
        "schema": SCHEMA, "scope": "unity_scene_only",
        "source_frame": "camera_zivid", "target_frame": "unity_robot_global",
        "unit": "mm", "transform_id": unity_transform_id(matrix),
        "matrix": matrix.tolist(), "created_at": utc_now(),
        "scene": str(scene), "scene_sha256": sha256(scene),
        "camera_origin_unity_m": origin.tolist(),
        "global_to_unity_world_m": global_matrix.tolist(),
        "cloud_path_from_scene": cloud,
        "linear_determinant": float(np.linalg.det(matrix[:3, :3])),
        "validation_status": "scene_consistency_only_not_measured_calibration",
        "robot_execution_authorized": False,
    }
    write_json(out, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def command_fit(args):
    ensure_new(args.out)
    names, rows = read_csv(args.pairs)
    required = ["point_id", "split", "camera_x_mm", "camera_y_mm", "camera_z_mm",
                "robot_x_mm", "robot_y_mm", "robot_z_mm"]
    if not set(required).issubset(names):
        raise ValueError("Point-pair CSV needs columns: " + ",".join(required))
    ids = [r["point_id"].strip() for r in rows]
    if any(not s for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("point_id must be nonempty and unique across fit and test.")
    groups = [r["split"].strip().lower() for r in rows]
    if any(g not in {"fit", "test"} for g in groups):
        raise ValueError("Every split must be fit or test.")
    fit = np.array([g == "fit" for g in groups])
    test = ~fit
    if fit.sum() < 3 or test.sum() < 3:
        raise ValueError("Need at least three fit and three held-out test points.")
    source = numeric_columns(rows, ["camera_x_mm", "camera_y_mm", "camera_z_mm"])
    target = numeric_columns(rows, ["robot_x_mm", "robot_y_mm", "robot_z_mm"])
    matrix, geometry = fit_rigid_transform(source[fit], target[fit])
    prediction = apply_points(source, matrix)
    measured = args.data_kind == "measured"
    record = {
        "schema": SCHEMA,
        "scope": "physical_point_pairs" if measured else "synthetic_math_only",
        "source_frame": "camera_zivid",
        "target_frame": "robot_base" if measured else "synthetic_robot_base",
        "unit": "mm", "transform_id": args.calibration_id,
        "matrix": matrix.tolist(), "created_at": utc_now(),
        "method": "Kabsch_3D_correspondences_no_scale_no_outlier_removal",
        "camera_id": args.camera_id, "robot_id": args.robot_id,
        "pairs_sha256": sha256(args.pairs), "data_kind": args.data_kind,
        "fit_point_ids": [pid for pid, flag in zip(ids, fit) if flag],
        "test_point_ids": [pid for pid, flag in zip(ids, test) if flag],
        "fit": error_statistics(prediction[fit], target[fit]),
        "test": error_statistics(prediction[test], target[test]),
        "geometry": geometry,
        "validation_status": "held_out_measurements_need_engineering_review" if measured
            else "synthetic_math_check_only",
        "robot_execution_authorized": False,
    }
    write_json(args.out, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def command_apply(args):
    sidecar = args.out.with_suffix(".meta.json")
    ensure_new(args.out, sidecar)
    if args.input_frame != "camera_zivid" or args.input_unit != "mm":
        raise ValueError("This converter requires camera_zivid coordinates in mm.")
    record, matrix = load_record(args.transform, allow_synthetic=args.allow_synthetic)
    names, rows = read_csv(args.input)
    for row in rows:
        if row.get("frame_id", "camera_zivid") != "camera_zivid":
            raise ValueError("CSV frame_id is not camera_zivid; refusing a second transform.")
        if row.get("unit", "mm") != "mm":
            raise ValueError("CSV unit is not mm; do not guess its scale.")
    points = numeric_columns(rows, ["x_mm", "y_mm", "z_mm"])
    normals_present = [c in names for c in ["normal_x", "normal_y", "normal_z"]]
    if any(normals_present) and not all(normals_present):
        raise ValueError("Provide all three normal columns or none of them.")
    normals = numeric_columns(rows, ["normal_x", "normal_y", "normal_z"]) if all(normals_present) else None
    allow_reflection = record["scope"] == "unity_scene_only"
    output_points = apply_points(points, matrix, allow_reflection=allow_reflection)
    output_normals = apply_normals(normals, matrix, allow_reflection=allow_reflection) if normals is not None else None
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(output_points, axis=0), axis=1))]
    fields = ["index", "distance_mm", "arc_length_mm", "x_mm", "y_mm", "z_mm"]
    if normals is not None:
        fields += ["normal_x", "normal_y", "normal_z"]
    fields += ["frame_id", "unit", "transform_id", "coordinate_scope", "point_role"]
    payload = []
    for i, (old, point) in enumerate(zip(rows, output_points)):
        source_distance = old.get("distance_mm", old.get("dist_mm", arc[i]))
        try:
            distance = float(source_distance)
            if not np.isfinite(distance):
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid distance_mm at row {i + 2}.") from exc
        row = {
            "index": old.get("index", i), "distance_mm": f"{distance:.9f}",
            "arc_length_mm": f"{arc[i]:.9f}",
            "x_mm": f"{point[0]:.9f}", "y_mm": f"{point[1]:.9f}", "z_mm": f"{point[2]:.9f}",
            "frame_id": record["target_frame"], "unit": "mm",
            "transform_id": record["transform_id"], "coordinate_scope": record["scope"],
            "point_role": "surface_point_no_tool_offset",
        }
        if output_normals is not None:
            row.update({k: f"{v:.12f}" for k, v in
                        zip(["normal_x", "normal_y", "normal_z"], output_normals[i])})
        payload.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(payload)
    pair_distance_delta = np.linalg.norm(np.diff(points, axis=0), axis=1) - np.diff(arc)
    meta = {
        "schema": SCHEMA, "created_at": utc_now(),
        "source_frame": "camera_zivid", "target_frame": record["target_frame"],
        "unit": "mm", "scope": record["scope"], "transform_id": record["transform_id"],
        "source_csv_sha256": sha256(args.input), "transform_sha256": sha256(args.transform),
        "output_csv_sha256": sha256(args.out), "point_count": len(rows),
        "normal_columns": normals is not None, "point_role": "surface_point_no_tool_offset",
        "maximum_adjacent_length_change_mm": float(np.max(np.abs(pair_distance_delta)))
            if len(pair_distance_delta) else 0.,
        "dropped_camera_fields": [c for c in names if c not in fields],
        "notes": "Camera quaternions and pen_top fields are not copied into the target frame. "
                 "distance_mm is the source progress label; arc_length_mm is recomputed.",
        "robot_execution_authorized": False,
    }
    write_json(sidecar, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def command_inspect_ply(args):
    """Read a declared organized raw binary PLY without discarding NaN or pixel order."""
    scalar_types = {
        "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
        "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
        "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    }
    with args.input.open("rb") as stream:
        header = []
        while True:
            raw = stream.readline()
            if not raw or len(header) > 10000:
                raise ValueError("PLY header is incomplete.")
            line = raw.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        offset = stream.tell()
    if header[0] != "ply" or "format binary_little_endian 1.0" not in header:
        raise ValueError("This inspector accepts binary_little_endian PLY 1.0 only.")
    count = None
    in_vertices = False
    fields = []
    for line in header:
        words = line.split()
        if words[:2] == ["element", "vertex"]:
            count = int(words[2])
            in_vertices = True
        elif words[:1] == ["element"]:
            in_vertices = False
        elif words[:1] == ["property"] and in_vertices:
            if len(words) != 3 or words[1] not in scalar_types:
                raise ValueError("Unsupported vertex property. Export scalar XYZ RGB from Zivid.")
            fields.append((words[2], scalar_types[words[1]]))
    if args.width <= 0 or args.height <= 0 or count != args.width * args.height:
        raise ValueError("Vertex count differs from width*height. A filtered/world mesh "
                         "cannot be indexed as an organized raw camera cloud.")
    if not 0 <= args.u < args.width or not 0 <= args.v < args.height:
        raise ValueError("Pixel is outside the declared original grid.")
    dtype = np.dtype(fields)
    if not {"x", "y", "z"}.issubset(dtype.names or []):
        raise ValueError("PLY has no x,y,z fields.")
    if args.input.stat().st_size < offset + count * dtype.itemsize:
        raise ValueError("PLY payload is shorter than its declared vertex data.")
    data = np.memmap(args.input, mode="r", dtype=dtype, offset=offset, shape=(count,))
    point = data[args.v * args.width + args.u]
    xyz = [float(point[c]) for c in ("x", "y", "z")]
    if not np.isfinite(xyz).all():
        raise ValueError("Selected XYZ is invalid. Re-measure the target; never replace NaN with zero.")
    print(json.dumps({
        "frame_id": args.input_frame, "unit": args.input_unit,
        "u_column": args.u, "v_row": args.v, "linear_index": args.v * args.width + args.u,
        "x_mm": xyz[0], "y_mm": xyz[1], "z_mm": xyz[2],
        "file_sha256": sha256(args.input),
        "frame_and_unit_basis": "Explicit operator declaration; PLY alone does not prove these.",
        "rgb": [int(point[c]) for c in ("red", "green", "blue")]
            if {"red", "green", "blue"}.issubset(dtype.names or []) else None,
    }, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit-unity", help="Export the CURRENT Unity scene mapping, not physical calibration.")
    audit.add_argument("--scene", type=Path, required=True)
    audit.add_argument("--out", type=Path, required=True)
    audit.set_defaults(func=command_audit)
    fit = sub.add_parser("fit", help="Fit camera(mm) -> robot base(mm) from matching point pairs.")
    fit.add_argument("--pairs", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--calibration-id", required=True)
    fit.add_argument("--camera-id", required=True)
    fit.add_argument("--robot-id", required=True)
    fit.add_argument("--data-kind", choices=["measured", "synthetic"], required=True)
    fit.set_defaults(func=command_fit)
    apply = sub.add_parser("apply", help="Convert points and normals; no orientation, TCP offset or robot motion.")
    apply.add_argument("--input", type=Path, required=True)
    apply.add_argument("--transform", type=Path, required=True)
    apply.add_argument("--out", type=Path, required=True)
    apply.add_argument("--input-frame", choices=["camera_zivid"], required=True)
    apply.add_argument("--input-unit", choices=["mm"], required=True)
    apply.add_argument("--allow-synthetic", action="store_true")
    apply.set_defaults(func=command_apply)
    ply = sub.add_parser("inspect-ply", help="Read XYZ at an ORIGINAL raw camera pixel in an organized PLY.")
    ply.add_argument("--input", type=Path, required=True)
    ply.add_argument("--width", type=int, required=True)
    ply.add_argument("--height", type=int, required=True)
    ply.add_argument("--u", type=int, required=True)
    ply.add_argument("--v", type=int, required=True)
    ply.add_argument("--input-frame", choices=["camera_zivid"], required=True)
    ply.add_argument("--input-unit", choices=["mm"], required=True)
    ply.set_defaults(func=command_inspect_ply)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
