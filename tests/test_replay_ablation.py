import tempfile
import unittest
from pathlib import Path

import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_ablation import settings


class ReplayAblationSettingsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(yaml.safe_dump({
            "common": {"lid_topic": "/points", "imu_topic": "/imu"},
            "mirror_ray": {"temporal": True, "weight": 0.3},
            "native_direction": {
                "mode": "schur", "budget": 400,
                "schur_minimum_retention": 0.9, "dense_guard": True,
            },
            "reflection_evidence_observe": True,
        }))

    def tearDown(self):
        self.temp.cleanup()

    def test_surface_evidence_override_is_recorded_in_launch_parameters(self):
        params = settings(self.config, "mpaw", self.root / "run", False, "context")
        self.assertEqual(params["mirror_ray"]["surface_evidence"], "context")
        self.assertEqual(params["native_direction"]["mode"], "schur")
        self.assertTrue(params["native_direction"]["dense_guard"])

    def test_no_budget_condition_disables_dense_guard(self):
        params = settings(self.config, "observe", self.root / "observe", False, "occlusion")
        self.assertEqual(params["mirror_ray"]["surface_evidence"], "occlusion")
        self.assertEqual(params["native_direction"]["mode"], "off")
        self.assertFalse(params["native_direction"]["dense_guard"])

    def test_rejects_unknown_surface_evidence(self):
        with self.assertRaises(ValueError):
            settings(self.config, "mpaw", self.root / "bad", False, "labels")


if __name__ == "__main__":
    unittest.main()
