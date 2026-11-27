"""Numerical/offline regression checks, not hardware accuracy tests."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_pipeline.coordinate_frames import (
    apply_normals, apply_points, fit_rigid_transform,
    unity_scene_transform_mm, unity_transform_id, validate_transform,
)
from robot_pipeline.camera_robot_coordinates import main
from robot_pipeline import solve_ik_cr10a as project_ik


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.source = self.rng.uniform([-150, -180, 1450], [150, 180, 1600], (20, 3))
        a = np.radians(30.)
        self.matrix = np.eye(4)
        self.matrix[:3, :3] = np.array([
            [np.cos(a), np.sin(a), 0.],
            [np.sin(a), -np.cos(a), 0.],
            [0., 0., -1.]])
        self.matrix[:3, 3] = [650., 100., 1685.]
        self.target = apply_points(self.source, self.matrix)

    def test_recover_known_rigid_transform(self):
        matrix, _ = fit_rigid_transform(self.source[:12], self.target[:12])
        np.testing.assert_allclose(matrix, self.matrix, atol=1e-10)
        np.testing.assert_allclose(apply_points(self.source[12:], matrix), self.target[12:], atol=1e-10)

    def test_inverse_round_trip(self):
        np.testing.assert_allclose(
            apply_points(self.target, np.linalg.inv(self.matrix)), self.source, atol=1e-10)

    def test_rigid_distance_preservation(self):
        i, j = np.triu_indices(20, k=1)
        np.testing.assert_allclose(
            np.linalg.norm(self.source[i] - self.source[j], axis=1),
            np.linalg.norm(self.target[i] - self.target[j], axis=1), atol=1e-10)

    def test_normals_ignore_translation(self):
        normals = [[0, 0, -1], [1, 0, 0]]
        other = self.matrix.copy()
        other[:3, 3] = [9999, -1234, 2222]
        np.testing.assert_allclose(apply_normals(normals, self.matrix), apply_normals(normals, other))

    def test_reject_zero_normal(self):
        with self.assertRaises(ValueError):
            apply_normals([[0, 0, 0]], self.matrix)

    def test_reject_nan_points(self):
        with self.assertRaises(ValueError):
            apply_points([[1, np.nan, 2]], self.matrix)

    def test_reject_scale_and_shear(self):
        for value in [2., 1000.]:
            bad = self.matrix.copy()
            bad[0, :3] *= value
            with self.assertRaises(ValueError):
                validate_transform(bad)

    def test_reject_collinear_calibration(self):
        with self.assertRaises(ValueError):
            fit_rigid_transform([[0, 0, 0], [1, 0, 0], [2, 0, 0]],
                                [[0, 0, 0], [0, 1, 0], [0, 2, 0]])

    def test_reject_mm_m_mismatch(self):
        with self.assertRaises(ValueError):
            fit_rigid_transform(self.source, self.target / 1000.)

    def test_scene_example_and_reflection_boundary(self):
        global_m = np.array([[0, -1, 0, 0], [0, 0, 1, 0],
                             [-1, 0, 0, 1.1], [0, 0, 0, 1]], dtype=float)
        scene = unity_scene_transform_mm([0, 1.685, .335], global_m)
        np.testing.assert_allclose(scene, [[0, 1, 0, 765], [-1, 0, 0, 0],
                                          [0, 0, -1, 1685], [0, 0, 0, 1]], atol=1e-10)
        np.testing.assert_allclose(
            apply_points([[3.852, -44.367, 1555.019]], scene, allow_reflection=True),
            [[720.633, -3.852, 129.981]], atol=1e-10)
        with self.assertRaises(ValueError):
            validate_transform(scene)

    def test_coplanar_noncollinear_points_are_solvable(self):
        plane = self.source.copy()
        plane[:, 2] = 1500
        transformed = apply_points(plane, self.matrix)
        recovered, geometry = fit_rigid_transform(plane, transformed)
        np.testing.assert_allclose(recovered, self.matrix, atol=1e-9)
        self.assertTrue(geometry["camera_approximately_planar"])

    def test_scene_identity_follows_mapping_not_unrelated_scene_state(self):
        original = np.eye(4)
        same = original.copy()
        same[0, 1] = -0.
        self.assertEqual(unity_transform_id(original), unity_transform_id(same))
        changed = original.copy()
        changed[0, 3] = 1.
        self.assertNotEqual(unity_transform_id(original), unity_transform_id(changed))

    def write_pairs(self, path, *, duplicate=False, no_test=False):
        with path.open("w", newline="") as stream:
            fields = ["point_id", "split", "camera_x_mm", "camera_y_mm", "camera_z_mm",
                      "robot_x_mm", "robot_y_mm", "robot_z_mm"]
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i, (camera, target) in enumerate(zip(self.source, self.target)):
                writer.writerow([f"P{0 if duplicate else i:02d}",
                                 "fit" if i < 12 or no_test else "test", *camera, *target])

    def invoke(self, arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main([str(x) for x in arguments])

    def fit_args(self, pairs, out):
        return ["fit", "--pairs", pairs, "--out", out,
                "--calibration-id", "SYNTHETIC_TEST", "--camera-id", "SYNTHETIC",
                "--robot-id", "SYNTHETIC", "--data-kind", "synthetic"]

    def test_cli_fit_has_separate_held_out_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            pairs, out = base / "pairs.csv", base / "T.json"
            self.write_pairs(pairs)
            self.assertEqual(self.invoke(self.fit_args(pairs, out)), 0)
            record = json.loads(out.read_text())
            self.assertEqual(record["fit"]["count"], 12)
            self.assertEqual(record["test"]["count"], 8)
            self.assertLess(record["test"]["max_mm"], 1e-9)
            self.assertEqual(record["scope"], "synthetic_math_only")
            self.assertFalse(record["robot_execution_authorized"])

    def test_cli_rejects_duplicate_ids_and_test_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for duplicate, no_test in [(True, False), (False, True)]:
                pairs, out = base / "pairs.csv", base / "T.json"
                self.write_pairs(pairs, duplicate=duplicate, no_test=no_test)
                self.assertEqual(self.invoke(self.fit_args(pairs, out)), 2)
                self.assertFalse(out.exists())

    def test_cli_apply_refuses_synthetic_unless_requested_and_double_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            pairs, record = base / "pairs.csv", base / "T.json"
            self.write_pairs(pairs)
            self.assertEqual(self.invoke(self.fit_args(pairs, record)), 0)
            source, out = base / "source.csv", base / "out.csv"
            source.write_text("index,x_mm,y_mm,z_mm\n0,10,20,1500\n")
            args = ["apply", "--input", source, "--transform", record, "--out", out,
                    "--input-frame", "camera_zivid", "--input-unit", "mm"]
            self.assertEqual(self.invoke(args), 2)
            self.assertEqual(self.invoke(args + ["--allow-synthetic"]), 0)
            self.assertEqual(self.invoke(args + ["--allow-synthetic"]), 2)
            second = base / "second.csv"
            double = ["apply", "--input", out, "--transform", record, "--out", second,
                      "--input-frame", "camera_zivid", "--input-unit", "mm", "--allow-synthetic"]
            self.assertEqual(self.invoke(double), 2)
            self.assertFalse(second.exists())

    def test_cli_camera_quaternions_are_not_copied(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            pairs, record = base / "pairs.csv", base / "T.json"
            self.write_pairs(pairs)
            self.invoke(self.fit_args(pairs, record))
            source, out = base / "source.csv", base / "out.csv"
            source.write_text("index,x_mm,y_mm,z_mm,normal_x,normal_y,normal_z,qx,qy,qz,qw\n"
                              "0,10,20,1500,0,0,-1,0,0,0,1\n")
            args = ["apply", "--input", source, "--transform", record, "--out", out,
                    "--input-frame", "camera_zivid", "--input-unit", "mm", "--allow-synthetic"]
            self.assertEqual(self.invoke(args), 0)
            with out.open() as stream:
                reader = csv.DictReader(stream)
                row = next(reader)
                self.assertNotIn("qx", reader.fieldnames)
                self.assertAlmostEqual(float(row["normal_z"]), 1.)

    def test_organized_ply_pixel_order_with_extra_alpha(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.ply"
            header = ("ply\nformat binary_little_endian 1.0\nelement vertex 6\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property uchar alpha\nend_header\n").encode("ascii")
            data = np.zeros(6, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("alpha", "u1")])
            data["x"] = np.arange(6)
            data["z"] = 1500
            path.write_bytes(header + data.tobytes())
            args = ["inspect-ply", "--input", path, "--width", "3", "--height", "2",
                    "--u", "2", "--v", "1", "--input-frame", "camera_zivid", "--input-unit", "mm"]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                result = main([str(x) for x in args])
            self.assertEqual(result, 0)
            record = json.loads(stdout.getvalue())
            self.assertEqual(record["linear_index"], 5)
            self.assertEqual(record["x_mm"], 5.)
            args[args.index("--width") + 1] = "4"
            self.assertEqual(self.invoke(args), 2)

    def test_ik_bridge_rejects_physical_base_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            scene = base / "scene.unity"
            scene.write_text("fixture")
            source = base / "source.csv"
            source.write_text(
                "distance_mm,x_mm,y_mm,z_mm,normal_x,normal_y,normal_z,frame_id,unit\n"
                "0,10,20,1500,0,0,-1,robot_base,mm\n")
            out = base / "out.csv"
            scene_frames = (np.array([0., 1.685, .335]), "unused", np.eye(4), {})
            with mock.patch.object(project_ik, "load_unity_scene_frames", return_value=scene_frames):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    project_ik.test_trajectory_ik(str(source), str(out), str(scene), "camera_zivid")
            self.assertFalse(out.exists())

    def test_ik_bridge_rechecks_true_180_degree_orientation_error(self):
        inherited = project_ik.DobotCR10AKinematics

        class FakeSolver(inherited):
            def __init__(self, **unused):
                pass

            def inverse_kinematics(self, position, rotation, q_init=None):
                self.position, self.rotation = position, rotation
                return np.zeros(6), True, 0., 0.

            def forward_kinematics(self, unused):
                return self.position, self.rotation @ np.diag([1., -1., -1.]), np.eye(4)

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            scene = base / "scene.unity"
            scene.write_text("fixture")
            source = base / "source.csv"
            source.write_text(
                "distance_mm,x_mm,y_mm,z_mm,normal_x,normal_y,normal_z\n"
                "0,10,20,1500,0,0,-1\n")
            out = base / "out.csv"
            scene_frames = (np.array([0., 1.685, .335]), "unused", np.eye(4), {})
            with mock.patch.object(project_ik, "load_unity_scene_frames", return_value=scene_frames):
                with mock.patch.object(project_ik, "DobotCR10AKinematics", FakeSolver):
                    with contextlib.redirect_stdout(io.StringIO()):
                        project_ik.test_trajectory_ik(str(source), str(out), str(scene), "camera_zivid")
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
