"""Coordinate math only. No robot communication and no motion authorization."""
from __future__ import annotations

import hashlib
import numpy as np


CAMERA_TO_UNITY_BASIS = np.array(
    [[1., 0., 0.], [0., 0., -1.], [0., -1., 0.]], dtype=np.float64
)


def points_array(points, name="points"):
    value = np.asarray(points, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or len(value) == 0:
        raise ValueError(f"{name} must be a nonempty N x 3 array.")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or infinity; fix the source measurement.")
    return value


def validate_transform(matrix, *, allow_reflection=False):
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Transform must be a finite 4 x 4 matrix.")
    if not np.allclose(value[3], [0., 0., 0., 1.], atol=1e-9, rtol=0):
        raise ValueError("The last row must be [0, 0, 0, 1].")
    linear = value[:3, :3]
    if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("The linear part includes scale/shear. Rigid frames require unit scale.")
    determinant = float(np.linalg.det(linear))
    valid = np.isclose(determinant, 1., atol=1e-6)
    if allow_reflection:
        valid = valid or np.isclose(determinant, -1., atol=1e-6)
    if not valid:
        raise ValueError(
            f"det={determinant:.9g}. A physical right-handed camera-to-base rotation "
            "requires det=+1; Unity basis conversion must be labeled separately."
        )
    return value


def apply_points(points, matrix, *, allow_reflection=False):
    matrix = validate_transform(matrix, allow_reflection=allow_reflection)
    points = points_array(points)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def apply_normals(normals, matrix, *, allow_reflection=False):
    matrix = validate_transform(matrix, allow_reflection=allow_reflection)
    normals = points_array(normals, "normals")
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("A normal has zero length.")
    # Normals use the linear part only. Never add translation to a direction.
    converted = normals @ matrix[:3, :3].T
    return converted / np.linalg.norm(converted, axis=1, keepdims=True)


def unity_scene_transform_mm(camera_origin_m, global_to_world_m):
    """C(mm) -> Unity robot Global(mm), using the supplied scene, not calibration."""
    global_matrix = validate_transform(global_to_world_m)
    origin = np.asarray(camera_origin_m, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("cameraOrigin must contain three finite metre coordinates.")
    camera_to_world_mm = np.eye(4)
    camera_to_world_mm[:3, :3] = CAMERA_TO_UNITY_BASIS
    camera_to_world_mm[:3, 3] = origin * 1000.
    global_to_world_mm = global_matrix.copy()
    global_to_world_mm[:3, 3] *= 1000.
    result = np.linalg.inv(global_to_world_mm) @ camera_to_world_mm
    return validate_transform(result, allow_reflection=True)


def unity_transform_id(matrix):
    """Identity follows coordinate geometry, not unrelated serialized scene UI."""
    matrix = validate_transform(matrix, allow_reflection=True)
    canonical = np.round(matrix, 9)
    canonical[canonical == 0.] = 0.  # Canonicalize negative zero.
    return "unity_" + hashlib.sha256(canonical.astype("<f8").tobytes()).hexdigest()[:12]


def error_statistics(predicted, measured):
    predicted = points_array(predicted, "predicted")
    measured = points_array(measured, "measured")
    if predicted.shape != measured.shape:
        raise ValueError("Point arrays must have the same shape.")
    errors = np.linalg.norm(predicted - measured, axis=1)
    return {
        "count": int(len(errors)),
        "mean_mm": float(errors.mean()),
        "rms_mm": float(np.sqrt(np.mean(errors ** 2))),
        "p95_mm": float(np.percentile(errors, 95)),
        "max_mm": float(errors.max()),
        "per_point_mm": errors.tolist(),
    }


def fit_rigid_transform(camera_points_mm, robot_points_mm):
    """Kabsch fit of matching 3D points. No scale fitting and no outlier removal."""
    source = points_array(camera_points_mm, "camera_points_mm")
    target = points_array(robot_points_mm, "robot_points_mm")
    if source.shape != target.shape or len(source) < 3:
        raise ValueError("At least three matching 3D point pairs are required.")
    a = source - source.mean(axis=0)
    b = target - target.mean(axis=0)
    geometry = {}
    for name, centered in [("camera", a), ("robot", b)]:
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] < 1e-9 or singular[1] < singular[0] * 1e-6:
            raise ValueError(f"{name} calibration points are coincident or nearly collinear.")
        geometry[name + "_spread_singular_values_mm"] = singular.tolist()
        geometry[name + "_approximately_planar"] = bool(singular[2] < singular[0] * 1e-3)

    i, j = np.triu_indices(len(source), k=1)
    da = np.linalg.norm(source[i] - source[j], axis=1)
    db = np.linalg.norm(target[i] - target[j], axis=1)
    eligible = (da > 1e-6) & (db > 1e-6)
    ratio = float(np.median(db[eligible] / da[eligible]))
    if ratio < 0.1 or ratio > 10.:
        raise ValueError(
            f"Median distance ratio robot/camera={ratio:.6g}. "
            "Check mm versus m and point identities; scale is never fitted automatically."
        )
    u, _, vt = np.linalg.svd(a.T @ b)
    unconstrained = vt.T @ u.T
    correction = np.eye(3)
    correction[2, 2] = 1. if np.linalg.det(unconstrained) >= 0 else -1.
    rotation = vt.T @ correction @ u.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = target.mean(axis=0) - rotation @ source.mean(axis=0)
    validate_transform(matrix)
    geometry["median_robot_to_camera_distance_ratio"] = ratio
    geometry["unconstrained_orthogonal_determinant"] = float(np.linalg.det(unconstrained))
    geometry["reflection_correction_applied"] = bool(np.linalg.det(unconstrained) < 0)
    geometry["rotation_determinant"] = float(np.linalg.det(rotation))
    geometry["orthogonality_frobenius_error"] = float(
        np.linalg.norm(rotation.T @ rotation - np.eye(3))
    )
    return matrix, geometry
