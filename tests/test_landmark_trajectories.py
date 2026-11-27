import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
LANDMARKS = PROJECT / "landmarks_3d"
if str(LANDMARKS) not in sys.path:
    sys.path.insert(0, str(LANDMARKS))

from trajectory_methods import (  # noqa: E402
    create_p3_template,
    generate_p1_zigzag,
    warp_p3_template,
)


class DummyExtractor:
    @staticmethod
    def get_valid_3d_point(xyz, u, v, window=9):
        return xyz[v, u]

    @staticmethod
    def estimate_normal(xyz, u, v, window=5):
        return [0.0, 0.0, -1.0]


def organized_plane(height, width, scale=0.5):
    yy, xx = np.indices((height, width), dtype=np.float32)
    return np.dstack((xx * scale, yy * scale, np.full_like(xx, 1500.0)))


def test_p1_waypoints_stay_inside_concave_mask():
    mask = np.zeros((220, 360), np.uint8)
    cv2.rectangle(mask, (30, 30), (330, 190), 255, -1)
    triangle = np.asarray([[30, 95], [190, 110], [30, 125]], np.int32)
    cv2.fillPoly(mask, [triangle], 0)
    xyz = organized_plane(*mask.shape)

    path = generate_p1_zigzag(
        mask, xyz, DummyExtractor(), spacing_mm=10.0,
        inset_mm=2.0, waypoint_mm=5.0,
    )

    assert path["segment_count"] >= 2
    assert any(not point["spray_on"] for point in path["waypoints"])
    for point in path["waypoints"]:
        assert mask[point["pixel_v"], point["pixel_u"]] > 0
        assert point["normal_z"] == -1.0


def test_p3_barycentric_warp_follows_affine_landmark_change():
    names = ["a", "b", "c", "d"]
    source_uv = np.asarray([[30, 30], [170, 30], [30, 170], [170, 170]], np.float64)
    source = {
        name: {"pixel_u": int(uv[0]), "pixel_v": int(uv[1])}
        for name, uv in zip(names, source_uv)
    }
    points = np.asarray([[60, 60], [90, 70], [120, 100], [140, 140]], np.float64)
    source_path = {
        "method": "synthetic",
        "waypoints": [
            {"pixel_u": float(uv[0]), "pixel_v": float(uv[1]),
             "spray_on": True, "segment_id": 0}
            for uv in points
        ],
    }
    affine = np.asarray([[1.10, 0.08], [-0.05, 0.92]])
    shift = np.asarray([18.0, 12.0])
    target_uv = source_uv @ affine.T + shift
    target = {
        name: {"pixel_u": int(round(uv[0])), "pixel_v": int(round(uv[1]))}
        for name, uv in zip(names, target_uv)
    }
    mask = np.full((260, 280), 255, np.uint8)
    xyz = organized_plane(*mask.shape)

    template = create_p3_template(source, names, source_path)
    warped = warp_p3_template(template, target, mask, xyz, DummyExtractor())
    actual = np.asarray(
        [[point["pixel_u"], point["pixel_v"]] for point in warped["waypoints"]]
    )
    expected = points @ affine.T + shift

    assert len(actual) == len(points)
    assert np.max(np.abs(actual - expected)) <= 1.5
    assert warped["projected_outside_count"] == 0
