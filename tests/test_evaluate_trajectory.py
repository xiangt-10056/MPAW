import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_trajectory import Trajectory, evaluate_pair, load_tum, sample


class EvaluateTrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.stamps = np.arange(0, 101, dtype=np.int64) * 100_000_000
        t = self.stamps.astype(float) * 1e-9
        p = np.column_stack((0.2 * t, np.sin(t), 0.03 * t * t))
        q = Rotation.from_euler("z", 0.02 * t).as_quat()
        self.reference = Trajectory(self.stamps, p, q).validate()
        transform = Rotation.from_euler("xyz", [0.2, -0.1, 0.4])
        self.estimate = Trajectory(self.stamps,
                                   transform.inv().apply(p - np.array([1.2, -0.7, 0.3])),
                                   (transform.inv() * Rotation.from_quat(q)).as_quat()).validate()

    def test_alignment_and_rpe_remove_global_frame_difference(self):
        result = evaluate_pair(self.estimate, self.reference, rpe_seconds=(1.0,),
                               max_interpolation_gap_s=0.2)
        self.assertLess(result["position_ate_rmse_m"], 1e-10)
        self.assertLess(result["orientation_ate_rmse_deg"], 1e-6)
        self.assertLess(result["rpe"]["1.0"]["translation_rmse_m"], 1e-10)
        self.assertGreater(result["rpe"]["1.0"]["pairs"], 80)

    def test_reference_grid_and_interpolation(self):
        query = np.array([50_000_000, 2_550_000_000], dtype=np.int64)
        position, rotation = sample(self.reference, query)
        self.assertTrue(np.isfinite(position).all())
        self.assertEqual(len(rotation), 2)
        result = evaluate_pair(self.estimate, self.reference, grid="reference",
                               rpe_seconds=(1.0,), max_interpolation_gap_s=0.2)
        self.assertEqual(result["common_samples"], len(self.stamps))

    def test_sensor_lever_arm_without_reference_attitude(self):
        lever = np.array([0.3, -0.04, 0.12])
        prism_position = self.estimate.position + Rotation.from_quat(
            self.estimate.quaternion_xyzw).apply(lever)
        prism_reference = Trajectory(self.stamps, prism_position,
                                     self.estimate.quaternion_xyzw.copy()).validate()
        result = evaluate_pair(self.estimate, prism_reference, position_only=True,
                               estimate_position_offset=lever)
        self.assertLess(result["position_ate_rmse_m"], 1e-10)
        self.assertNotIn("orientation_ate_rmse_deg", result)
        self.assertEqual(result["rpe"], {})

    def test_rejects_duplicate_timestamps(self):
        with self.assertRaises(ValueError):
            Trajectory(np.array([1, 1], dtype=np.int64), np.zeros((2, 3)),
                       np.tile([0.0, 0.0, 0.0, 1.0], (2, 1))).validate()

    def test_position_only_reference_can_have_unset_orientation(self):
        trajectory = Trajectory(np.array([1, 2], dtype=np.int64), np.zeros((2, 3)),
                                np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            trajectory.validate()
        trajectory.validate(allow_zero_quaternion=True)
        self.assertEqual(trajectory.quaternion_xyzw.tolist(),
                         [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

    def test_reads_tum_timestamp_and_pose(self):
        path = Path(self.id().replace("/", "_") + ".tum")
        try:
            path.write_text("# timestamp tx ty tz qx qy qz qw\n"
                            "1.000000001 0 0 0 0 0 0 1\n"
                            "2.000000002 1 0 0 0 0 0 1\n")
            trajectory = load_tum(path)
            self.assertEqual(trajectory.stamp_ns.tolist(), [1_000_000_001, 2_000_000_002])
            self.assertEqual(trajectory.position.tolist(), [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            path.write_text("1 0 0 0 0 0 0 0\n2 1 0 0 0 0 0 0\n")
            with self.assertRaises(ValueError):
                load_tum(path)
            position_only = load_tum(path, allow_zero_quaternion=True)
            self.assertEqual(position_only.quaternion_xyzw[:, 3].tolist(), [1.0, 1.0])
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
