#!/usr/bin/env python3
"""Evaluate the compiled FAST-LIO preprocessor on raw, labeled 3DRef scans."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

PROPERTIES = ("x", "y", "z", "nx", "ny", "nz", "intensity", "ring", "return", "label")
LINES = {"hesai": 64, "ouster": 128, "livox": 6}
SCORES = ("score", "intensity", "jump", "occlusion", "context")
RECORD = np.dtype([("index", "<u4")] + [(k, "<f4") for k in SCORES])
BINS = 4096


def read_scan(raw):
    """Return ordered XYZ, intensity, ring, return number and semantic class."""
    f = io.BytesIO(raw)
    if f.readline().strip() != b"ply" or f.readline().strip() != b"format ascii 1.0":
        raise ValueError("Expected a raw 3DRef ASCII PLY with a separate ring property")
    count = None
    fields = []
    for line in f:
        pieces = line.decode("ascii").strip().split()
        if pieces == ["end_header"]:
            break
        if pieces[:2] == ["element", "vertex"]:
            count = int(pieces[2])
        elif pieces[:2] == ["property", "float"]:
            fields.append(pieces[2])
        elif pieces[:1] != ["comment"]:
            raise ValueError("Unsupported PLY header")
    if tuple(fields) != PROPERTIES or not count:
        raise ValueError("Missing, misplaced or ambiguous PLY columns")
    # Drop mesh normals immediately. They are annotation data.
    data = np.loadtxt(f, dtype=np.float32, ndmin=2, usecols=(0, 1, 2, 6, 7, 8, 9))
    if data.shape != (count, 7) or not np.isfinite(data).all():
        raise ValueError("Invalid scan size or nonfinite field")
    if not np.equal(data[:, 4:], np.floor(data[:, 4:])).all():
        raise ValueError("Nonintegral ring, return or label")
    if (data[:, 4:] < 0).any() or (data[:, 5] > 3).any() or (data[:, 6] > 6).any():
        raise ValueError("Unexpected ring, return or class code")
    return data


@contextmanager
def scorer(executable, lines, stride, blind):
    command = [str(executable), str(lines), str(stride), str(blind)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            if proc.wait(timeout=20):
                raise RuntimeError(f"mpaw_scan_scores failed with exit {proc.returncode}")


def score_scan(proc, points, lines, stride, blind):
    if points.ndim != 2 or points.shape[1] != 5 or not np.isfinite(points).all():
        raise ValueError("Expected finite XYZ, intensity and calibrated ring")
    ring = points[:, 4]
    if np.any((ring < 0) | (ring >= lines) | (ring != np.floor(ring))):
        raise ValueError("Invalid sensor ring, never substitute return number for ring")
    proc.stdin.write(struct.pack("<I", len(points)))
    proc.stdin.write(np.ascontiguousarray(points, dtype="<f4").tobytes())
    proc.stdin.flush()
    header = proc.stdout.read(4)
    if len(header) != 4:
        raise RuntimeError("No score records from C++")
    size = struct.unpack("<I", header)[0]
    if size > len(points):
        raise ValueError("Bad score record count")
    records = np.frombuffer(proc.stdout.read(size * RECORD.itemsize), dtype=RECORD)
    ids = np.arange(0, len(points), stride)
    xyz = points[ids, :3].astype(np.float32)
    ids = ids[(xyz ** 2).sum(axis=1).astype(np.float64) >= blind ** 2]
    if len(records) != size or not np.array_equal(records["index"], ids):
        raise ValueError("Preprocessing index/label mismatch")
    for name in SCORES:
        if not np.all((records[name] >= 0) & (records[name] <= 1)):
            raise ValueError("Score outside [0, 1]")
    return records


def _ratio(a, b):
    return float(a / b) if b else None


def metrics(hist, above, thresholds):
    """Label 5 versus 1, 2, 3, 4, 6. Exact threshold counts, binned rankings."""
    pos = hist[5]
    neg = hist[1:].sum(axis=0) - pos
    p, n = int(pos.sum()), int(neg.sum())
    ap = auc = None
    if p and n:
        tp = np.cumsum(pos[::-1], dtype=np.float64)
        fp = np.cumsum(neg[::-1], dtype=np.float64)
        recall = tp / p
        precision = tp / np.maximum(tp + fp, 1.0)
        ap = float(np.dot(pos[::-1] / p, precision))
        auc = float(np.dot(neg[::-1] / n, recall - .5 * pos[::-1] / p))
    result = dict(positive=p, negative=n, prevalence=_ratio(p, p+n),
                  average_precision_binned=ap, roc_auc_binned=auc, thresholds={})
    for i, threshold in enumerate(thresholds):
        tp = int(above[i, 5])
        fp = int(above[i, 1:].sum()) - tp
        result["thresholds"][str(threshold)] = dict(
            tp=tp, fp=fp, fn=p-tp, tn=n-fp, precision=_ratio(tp, tp+fp), recall=_ratio(tp, p),
            f1=_ratio(2*tp, p+tp+fp), false_positive_rate=_ratio(fp, n),
            fraction_flagged_by_class={str(j): _ratio(above[i, j], hist[j].sum()) for j in range(1, 7)})
    return result


class Scores:
    def __init__(self, thresholds):
        self.hist = np.zeros((7, BINS), dtype=np.int64)
        self.above = np.zeros((len(thresholds), 7), dtype=np.int64)
        self.thresholds = thresholds

    def add(self, labels, scores):
        bins = np.minimum((scores * BINS).astype(np.int64), BINS - 1)
        self.hist += np.bincount(labels * BINS + bins, minlength=7 * BINS).reshape(7, BINS)
        for j, level in enumerate(self.thresholds):
            self.above[j] += np.bincount(labels[scores.astype(np.float64) >= level], minlength=7)

    def report(self):
        return metrics(self.hist, self.above, self.thresholds)


def evaluate(a):
    files = sorted(a.input.glob("*.ply"))
    if a.max_scans:
        files = files[:a.max_scans]
    if not files:
        raise ValueError("No raw PLY input files")
    lines = LINES[a.sensor]
    counts = Counter()
    raw_classes = np.zeros(7, dtype=np.int64)
    included = np.zeros(7, dtype=np.int64)
    scoring = {key: Scores(a.thresholds) for key in (*SCORES, "later_return_control")}
    digest = hashlib.sha256()
    for_scoring = a.sensor != "livox"
    with scorer(a.binary, lines, a.stride, a.blind) as proc:
        for i, path in enumerate(files):
            raw = path.read_bytes()
            digest.update(path.name.encode() + b"\0" + hashlib.sha256(raw).digest())
            data = read_scan(raw)
            labels = data[:, 6].astype(np.int64)
            ring = data[:, 4]
            counts["input_points"] += len(data)
            counts["ring_equals_intensity"] += int((ring == data[:, 3]).sum())
            counts["ring_outside_sensor"] += int((ring >= lines).sum())
            counts["return_number_zero"] += int((data[:, 5] == 0).sum())
            raw_classes += np.bincount(labels, minlength=7)
            if for_scoring:
                records = score_scan(proc, data[:, :5], lines, a.stride, a.blind)
                idx = records["index"]
                sampled = labels[idx]
                included += np.bincount(sampled, minlength=7)
                for name in SCORES:
                    scoring[name].add(sampled, records[name])
                scoring["later_return_control"].add(sampled, (data[idx, 5] > 1).astype(np.float32))
            if i % 300 == 0:
                print(a.sensor, i+1, "/", len(files), flush=True)
    result = dict(source="3DRef raw raycast", sequence=a.input.parent.parent.name,
                  sensor=a.sensor, scans=len(files), first=files[0].name, last=files[-1].name,
                  manifest_sha256=digest.hexdigest(), binary_sha256=hashlib.sha256(a.binary.read_bytes()).hexdigest(),
                  expected_rings=lines, counts=dict(counts), raw_class_counts=raw_classes.tolist())
    if for_scoring:
        result.update(stride=a.stride, blind_m=a.blind, scored_class_counts_including_ignored=included.tolist(),
                      bins=BINS, positive_class=5, ignored_class=0,
                      scope="Single-scan score only. Native point order. No plane or odometry inference.",
                      methods={k: v.report() for k, v in scoring.items()})
    else:
        result["scope"] = "Sensor field audit only. Do not infer Livox lines from intensity or return."
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="raw/seq1/raycast/{hesai,ouster,livox}")
    p.add_argument("--sensor", choices=LINES, required=True)
    p.add_argument("--binary", type=Path, required=True, help="catkin-built mpaw_scan_scores")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--blind", type=float, default=.5)
    p.add_argument("--thresholds", type=float, nargs="+", default=[.55, .75, .90])
    p.add_argument("--max-scans", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (a.stride < 1 or not 0 <= a.blind < float("inf") or
            (a.max_scans is not None and a.max_scans <= 0) or
            any(not 0 <= x <= 1 for x in a.thresholds)):
        p.error("Invalid stride, threshold, range or scan count")
    if a.input.name != a.sensor:
        p.error("Use the matching raw sensor directory")
    result = evaluate(a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(a.output)


if __name__ == "__main__":
    main()
