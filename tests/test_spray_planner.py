import json

import numpy as np

from landmarks_3d.size_classifier import RelativeSizeClassifier
from landmarks_3d.spray_planner import build_drawn_spray_path


NAMES = [
    "waist_left", "waist_center", "waist_right", "crotch",
    "thigh_left", "thigh_right", "knee_left", "knee_right",
    "cuff_left_outer", "cuff_left_inner", "cuff_right_inner", "cuff_right_outer",
]


def synthetic_landmarks(scale):
    base = {
        "waist_left": (200, -160, 1500), "waist_center": (200, 0, 1500),
        "waist_right": (200, 160, 1500), "crotch": (0, 0, 1500),
        "thigh_left": (-120, -90, 1500), "thigh_right": (-120, 90, 1500),
        "knee_left": (-350, -100, 1500), "knee_right": (-350, 100, 1500),
        "cuff_left_outer": (-650, -180, 1500), "cuff_left_inner": (-650, -80, 1500),
        "cuff_right_inner": (-650, 80, 1500), "cuff_right_outer": (-650, 180, 1500),
    }
    return {
        name: {"coord_3d_mm": (np.asarray(base[name], dtype=float) * [scale, scale, 1]).tolist()}
        for name in NAMES
    }


def test_relative_size_model_orders_three_groups(tmp_path):
    paths = []
    for index, scale in enumerate([0.82] * 5 + [1.0] * 5 + [1.18] * 5):
        path = tmp_path / f"sample_{index}.json"
        path.write_text(json.dumps({"landmarks": synthetic_landmarks(scale)}), encoding="utf-8")
        paths.append(path)
    model = RelativeSizeClassifier.fit(paths)
    assert model.classify(synthetic_landmarks(0.82))["size"] == "M"
    assert model.classify(synthetic_landmarks(1.0))["size"] == "L"
    assert model.classify(synthetic_landmarks(1.18))["size"] == "XL"
    assert model.thresholds[0] < model.thresholds[1]


class FakeExtractor:
    def get_valid_3d_point(self, xyz, u, v):
        return xyz[v, u]

    def estimate_normal(self, xyz, u, v):
        return [0.0, 0.0, -1.0]


def test_forbidden_zone_splits_drawn_path_and_turns_spray_off():
    h, w = 100, 100
    yy, xx = np.indices((h, w))
    xyz = np.dstack([xx.astype(float), yy.astype(float), np.full((h, w), 1000.0)])
    garment = np.zeros((h, w), dtype=np.uint8)
    garment[10:90, 10:90] = 255
    forbidden = np.zeros_like(garment)
    forbidden[10:90, 45:56] = 255
    strokes = [[(15, 50), (85, 50)]]
    path = build_drawn_spray_path(
        strokes, forbidden, garment, xyz, FakeExtractor(), waypoint_spacing_mm=5.0
    )
    assert path["segment_count"] == 2
    assert sum(not point["spray_on"] for point in path["waypoints"]) == 2
    assert all(not (45 <= point["pixel_u"] <= 55) for point in path["waypoints"])
    assert [point["index"] for point in path["waypoints"]] == list(range(len(path["waypoints"])))


def test_color_guided_linear_interpolation_fills_occluded_hole_without_table_pull():
    from landmarks_3d.extractor import PantsLandmarks3D

    h, w = 100, 120
    yy, xx = np.indices((h, w))
    # Jeans on left (cols 10..69, Z=1560mm, blue RGB), white table on right (cols 70..119, Z=1660mm)
    z = np.where(xx < 70, 1560.0, 1660.0)
    xyz = np.dstack([(xx - 60.0) * 0.5, (yy - 50.0) * 0.5, z]).astype(np.float64)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :70] = (90, 135, 145)   # denim jeans
    rgb[:, 70:] = (240, 240, 240)  # white table

    # Create a 30-px wide occluded hole on the right side of the jeans (cols 40..69, rows 25..75)
    xyz[25:75, 40:70, :] = np.nan

    extractor = PantsLandmarks3D()
    pt = extractor.get_valid_3d_point(xyz, 55, 50, rgb=rgb)
    assert np.isfinite(pt).all()
    # Must stay on the jeans surface (~1560 mm), NOT get pulled down to the 1660 mm table
    assert abs(pt[2] - 1560.0) < 3.0
    # X ray interpolation at u=55 should be close to (55 - 60) * 0.5 = -2.5 mm
    assert abs(pt[0] - (-2.5)) < 1.0


def test_drawn_template_save_and_p3_transfer_with_forbidden_zone_and_standoff(tmp_path):
    from landmarks_3d.spray_planner import (
        apply_camera_standoff_to_path,
        apply_method_to_garment,
        load_drawn_template,
        path_bundle_to_2d_strokes,
        save_drawn_template,
    )

    h, w = 120, 120
    yy, xx = np.indices((h, w))
    xyz = np.dstack([xx.astype(float), yy.astype(float), np.full((h, w), 1500.0)])
    garment = np.zeros((h, w), dtype=np.uint8)
    garment[10:110, 10:110] = 255

    # Source garment A landmarks (4 corners + center)
    lm_names = ["a", "b", "c", "d", "e"]
    lm_a = {
        "a": {"pixel_u": 15, "pixel_v": 15, "coord_3d_mm": [15, 15, 1500]},
        "b": {"pixel_u": 105, "pixel_v": 15, "coord_3d_mm": [105, 15, 1500]},
        "c": {"pixel_u": 105, "pixel_v": 105, "coord_3d_mm": [105, 105, 1500]},
        "d": {"pixel_u": 15, "pixel_v": 105, "coord_3d_mm": [15, 105, 1500]},
        "e": {"pixel_u": 60, "pixel_v": 60, "coord_3d_mm": [60, 60, 1500]},
    }
    # Target garment B shifted by +5 px in u
    lm_b = {
        k: {
            "pixel_u": v["pixel_u"] + 5,
            "pixel_v": v["pixel_v"],
            "coord_3d_mm": [v["pixel_u"] + 5, v["pixel_v"], 1500],
        }
        for k, v in lm_a.items()
    }

    strokes_a = [[(25, 60), (95, 60)]]
    source_path = build_drawn_spray_path(
        strokes_a, np.zeros_like(garment), garment, xyz, FakeExtractor(), waypoint_spacing_mm=5.0
    )
    tpl_file = tmp_path / "saved_drawn_template.json"
    save_drawn_template(tpl_file, "pcl_a", tmp_path / "pcl_a.ply", lm_a, lm_names, source_path)

    loaded = load_drawn_template(tpl_file)
    assert loaded is not None and loaded["source_sample_id"] == "pcl_a"

    # Transfer onto garment B with a forbidden band in the middle (u in 55..65)
    forbidden_b = np.zeros_like(garment)
    forbidden_b[10:110, 55:66] = 255
    warped = apply_method_to_garment(
        "P3", garment, xyz, lm_b, FakeExtractor(),
        forbidden_mask=forbidden_b, template_payload=loaded,
    )
    assert warped["segment_count"] == 2
    assert all(not (55 <= wp["pixel_u"] <= 65) for wp in warped["waypoints"])
    assert len(path_bundle_to_2d_strokes(warped)) == 2

    # Camera standoff moves Z upward (closer to camera: 1500 -> 1380 mm)
    shifted = apply_camera_standoff_to_path(warped, standoff_mm=120.0)
    assert all(abs(wp["z_mm"] - 1380.0) < 1e-6 for wp in shifted["waypoints"])


def test_shape_preserving_similarity_removes_nonuniform_shear():
    from landmarks_3d.spray_planner import (
        enforce_shape_preserving_transfer,
        fit_similarity_2d,
    )

    h, w = 200, 200
    yy, xx = np.indices((h, w))
    xyz = np.dstack([xx.astype(float), yy.astype(float), np.full((h, w), 1500.0)])
    garment = np.zeros((h, w), dtype=np.uint8)
    garment[10:190, 10:190] = 255

    # Exact square motif in source (aspect ratio = 1.0)
    sq = np.array([[60, 60], [100, 60], [100, 100], [60, 100], [60, 60]], dtype=np.float64)
    # Noisy + non-uniformly sheared target warp
    rng = np.random.default_rng(7)
    sheared = np.column_stack([
        sq[:, 0] * 1.15 + (sq[:, 1] - 80.0) * 0.25 + 10.0,
        sq[:, 1] * 0.85 + 8.0,
    ]) + rng.normal(0.0, 2.0, size=sq.shape)

    scale, R, t, ok = fit_similarity_2d(sq, sheared)
    assert ok
    assert abs(np.linalg.det(R) - 1.0) < 1e-6
    assert 0.8 <= scale <= 1.2

    src_path = {
        "segment_count": 1,
        "waypoints": [
            {"pixel_u": float(p[0]), "pixel_v": float(p[1]), "spray_on": True, "segment_id": 0}
            for p in sq
        ],
    }
    warp_path = {
        "method": "P3_P4_hybrid_registration",
        "segment_count": 1,
        "waypoints": [
            {"pixel_u": float(p[0]), "pixel_v": float(p[1]), "spray_on": True, "segment_id": 0}
            for p in sheared
        ],
    }
    clean = enforce_shape_preserving_transfer(
        src_path, warp_path, garment, xyz, FakeExtractor(), smooth_curves=False
    )
    assert clean["shape_preserving_similarity"] is True
    pts = np.array([[wp["pixel_u"], wp["pixel_v"]] for wp in clean["waypoints"] if wp["spray_on"]])
    # Side lengths of the restored square must remain equal (no non-uniform shear!)
    d_top = np.linalg.norm(pts[1] - pts[0])
    d_right = np.linalg.norm(pts[2] - pts[1])
    assert abs(d_top - d_right) <= 2.5




