import io
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_reflection_scores import PROPERTIES, RECORD, Scores, read_scan, score_scan
from sample_3dref import complete_members
from replay_ablation import ROOT, settings


def ply():
    fields = "".join(f"property float {p}\n" for p in PROPERTIES)
    return ("ply\nformat ascii 1.0\nelement vertex 2\n" + fields +
            "end_header\n1 2 3 0 0 0 53 26 2 5\n1 2 2 0 0 0 12 32 1 3\n").encode()


class PointScoreTest(unittest.TestCase):
    def test_separate_return_number_and_ring(self):
        data = read_scan(ply())
        np.testing.assert_array_equal(data[0], [1, 2, 3, 53, 26, 2, 5])
        with self.assertRaises(ValueError):
            read_scan(ply().replace(b"float ring", b"float return"))

    def test_bad_count_or_label(self):
        for raw in [ply().replace(b"vertex 2", b"vertex 3"), ply().replace(b"2 5\n", b"2 8\n")]:
            with self.assertRaises(ValueError):
                read_scan(raw)

    def test_only_validated_labels_and_exact_cutoff(self):
        scores = Scores([.55])
        scores.add(np.array([5, 5, 3, 0]), np.array([.55, .5499, .01, 1.]))
        result = scores.report()
        self.assertEqual(result["positive"], 2)
        self.assertEqual(result["negative"], 1)
        row = result["thresholds"]["0.55"]
        self.assertEqual((row["tp"], row["fp"], row["fn"], row["tn"]), (1, 0, 1, 1))
        self.assertEqual(result["average_precision_binned"], 1)
        self.assertEqual(result["roc_auc_binned"], 1)

    def test_ties_and_absent_class(self):
        scores = Scores([.5])
        scores.add(np.array([1, 3]), np.array([.75, .75]))
        self.assertIsNone(scores.report()["average_precision_binned"])
        scores.add(np.array([5]), np.array([.75]))
        self.assertAlmostEqual(scores.report()["average_precision_binned"], 1 / 3)
        self.assertEqual(scores.report()["roc_auc_binned"], .5)

    def test_alignment_and_sensor_checks(self):
        data = read_scan(ply())[:, :5]
        invalid = np.zeros(2, dtype=RECORD)
        proc = types.SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(
            struct.pack("<I", 2) + invalid.tobytes()))
        with self.assertRaises(ValueError):
            score_scan(proc, data, 6, 1, .5)
        with self.assertRaises(ValueError):
            score_scan(proc, data, 64, 1, .5)

    def test_only_complete_zip_members(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("hesai/1680000000.200000.ply", ply())
        data = stream.getvalue()
        self.assertEqual(list(complete_members(data, "seq2")),
                         [("hesai", "1680000000.200000.ply", ply())])
        self.assertEqual(list(complete_members(data[:75], "seq2")), [])

    def test_independent_budget_and_weight_switches(self):
        with tempfile.TemporaryDirectory() as temp:
            for key, mode, weight in [("observe", "off", 1.), ("budget", "schur", 1.),
                                      ("mirror", "off", .3), ("mpaw", "schur", .3)]:
                cfg = settings(ROOT / "config/mpaw.yaml", key, Path(temp), False)
                self.assertTrue(cfg["mirror_ray"]["temporal"])
                self.assertEqual(cfg["mirror_ray"]["weight"], weight)
                self.assertEqual(cfg["native_direction"]["mode"], mode)
                self.assertNotIn("audit", cfg["native_direction"])
                self.assertEqual(cfg["native_direction"]["schur_minimum_retention"],
                                 .9 if mode == "schur" else 0.)


if __name__ == "__main__":
    unittest.main()
