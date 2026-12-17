#!/usr/bin/env python3
"""Evaluate ROS odometry bags or TUM trajectories on a documented common grid."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class Trajectory:
    stamp_ns: np.ndarray
    position: np.ndarray
    quaternion_xyzw: np.ndarray

    def validate(self, *, allow_zero_quaternion=False):
        count = len(self.stamp_ns)
        if self.stamp_ns.dtype.kind not in "iu" or self.stamp_ns.ndim != 1:
            raise ValueError("timestamps must be a one-dimensional integer array")
        if count < 2 or self.position.shape != (count, 3) or self.quaternion_xyzw.shape != (count, 4):
            raise ValueError("trajectory needs at least two timestamps with matching xyz and xyzw rows")
        if not np.all(np.diff(self.stamp_ns) > 0):
            raise ValueError("timestamps must be strictly increasing")
        if not np.isfinite(self.position).all() or not np.isfinite(self.quaternion_xyzw).all():
            raise ValueError("trajectory contains non-finite pose values")
        norm = np.linalg.norm(self.quaternion_xyzw, axis=1)
        zero = norm < 1e-12
        if np.any(zero) and not allow_zero_quaternion:
            raise ValueError("trajectory contains a zero quaternion")
        if np.any(zero):
            self.quaternion_xyzw[zero] = [0.0, 0.0, 0.0, 1.0]
            norm[zero] = 1.0
        self.quaternion_xyzw = self.quaternion_xyzw / norm[:, None]
        return self


def load_tum(path, *, allow_zero_quaternion=False):
    stamps, positions, quaternions = [], [], []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) != 8:
                raise ValueError(f"{path}:{line_number}: expected timestamp tx ty tz qx qy qz qw")
            stamps.append(int(Decimal(fields[0]) * Decimal(1_000_000_000)))
            positions.append([float(value) for value in fields[1:4]])
            quaternions.append([float(value) for value in fields[4:8]])
    return Trajectory(np.asarray(stamps, dtype=np.int64), np.asarray(positions, dtype=float),
                      np.asarray(quaternions, dtype=float)).validate(
                          allow_zero_quaternion=allow_zero_quaternion)


def load_rosbag(path, topic, *, allow_zero_quaternion=False):
    import rosbag

    stamps, positions, quaternions = [], [], []
    with rosbag.Bag(str(path)) as bag:
        for _, message, _ in bag.read_messages(topics=[topic]):
            pose = message.pose.pose if hasattr(message.pose, "pose") else message.pose
            p, q = pose.position, pose.orientation
            stamps.append(message.header.stamp.to_nsec())
            positions.append([p.x, p.y, p.z])
            quaternions.append([q.x, q.y, q.z, q.w])
    return Trajectory(np.asarray(stamps, dtype=np.int64), np.asarray(positions, dtype=float),
                      np.asarray(quaternions, dtype=float)).validate(
                          allow_zero_quaternion=allow_zero_quaternion)


def load_trajectory(path, topic, *, allow_zero_quaternion=False):
    path = Path(path)
    if path.suffix.lower() in {".tum", ".txt", ".csv"}:
        return load_tum(path, allow_zero_quaternion=allow_zero_quaternion)
    return load_rosbag(path, topic, allow_zero_quaternion=allow_zero_quaternion)


def _bracket_gap_ns(trajectory, query_ns):
    right = np.searchsorted(trajectory.stamp_ns, query_ns, side="left")
    exact = (right < len(trajectory.stamp_ns)) & (trajectory.stamp_ns[np.minimum(right, len(trajectory.stamp_ns) - 1)] == query_ns)
    left = np.maximum(right - 1, 0)
    safe_right = np.minimum(right, len(trajectory.stamp_ns) - 1)
    return np.where(exact, 0, trajectory.stamp_ns[safe_right] - trajectory.stamp_ns[left])


def sample(trajectory, query_ns):
    query_ns = np.asarray(query_ns, dtype=np.int64)
    if np.any(query_ns < trajectory.stamp_ns[0]) or np.any(query_ns > trajectory.stamp_ns[-1]):
        raise ValueError("query time lies outside trajectory support")
    source_s = (trajectory.stamp_ns - trajectory.stamp_ns[0]).astype(np.float64) * 1e-9
    query_s = (query_ns - trajectory.stamp_ns[0]).astype(np.float64) * 1e-9
    xyz = np.column_stack([np.interp(query_s, source_s, axis) for axis in trajectory.position.T])
    rotations = Slerp(source_s, Rotation.from_quat(trajectory.quaternion_xyzw))(query_s)
    return xyz, rotations


def rigid_alignment(estimate_position, reference_position):
    estimate_center = estimate_position.mean(axis=0)
    reference_center = reference_position.mean(axis=0)
    u, _, vt = np.linalg.svd((estimate_position - estimate_center).T @
                             (reference_position - reference_center))
    rotation = vt.T @ np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
    translation = reference_center - rotation @ estimate_center
    return rotation, translation


def _rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def evaluate_pair(estimate, reference, *, rpe_seconds=(1.0,), grid="estimate",
                  max_interpolation_gap_s=0.2, estimate_position_offset=(0.0, 0.0, 0.0),
                  position_only=False):
    lo = max(estimate.stamp_ns[0], reference.stamp_ns[0])
    hi = min(estimate.stamp_ns[-1], reference.stamp_ns[-1])
    if grid == "estimate":
        stamps = estimate.stamp_ns[(estimate.stamp_ns >= lo) & (estimate.stamp_ns <= hi)]
    elif grid == "reference":
        stamps = reference.stamp_ns[(reference.stamp_ns >= lo) & (reference.stamp_ns <= hi)]
    else:
        raise ValueError("grid must be 'estimate' or 'reference'")
    gap_limit_ns = int(max_interpolation_gap_s * 1e9)
    valid = ((_bracket_gap_ns(estimate, stamps) <= gap_limit_ns) &
             (_bracket_gap_ns(reference, stamps) <= gap_limit_ns))
    stamps = stamps[valid]
    if len(stamps) < 3:
        raise ValueError(f"only {len(stamps)} common samples satisfy the interpolation-gap limit")

    estimate_p, estimate_r = sample(estimate, stamps)
    reference_p, reference_r = sample(reference, stamps)
    estimate_p = estimate_p + estimate_r.apply(np.asarray(estimate_position_offset, dtype=float))
    rotation, translation = rigid_alignment(estimate_p, reference_p)
    aligned_p = estimate_p @ rotation.T + translation
    position_error = np.linalg.norm(aligned_p - reference_p, axis=1)
    result = {
        "common_samples": int(len(stamps)),
        "common_span_s": float((stamps[-1] - stamps[0]) * 1e-9),
        "alignment": "SE(3), no scale, Umeyama fit over all common samples",
        "position_ate_rmse_m": _rmse(position_error),
        "position_ate_median_m": float(np.median(position_error)),
        "position_ate_p95_m": float(np.percentile(position_error, 95)),
        "position_ate_max_m": float(np.max(position_error)),
        "rpe": {},
    }
    if not position_only:
        aligned_r = Rotation.from_matrix(rotation) * estimate_r
        orientation_error = (reference_r.inv() * aligned_r).magnitude()
        result["orientation_ate_rmse_deg"] = float(np.rad2deg(_rmse(orientation_error)))

    lo_ns, hi_ns = int(stamps[0]), int(stamps[-1])
    for duration in (() if position_only else rpe_seconds):
        dt_ns = int(round(float(duration) * 1e9))
        starts = stamps[stamps + dt_ns <= hi_ns]
        ends = starts + dt_ns
        supported = ((_bracket_gap_ns(estimate, starts) <= gap_limit_ns) &
                     (_bracket_gap_ns(estimate, ends) <= gap_limit_ns) &
                     (_bracket_gap_ns(reference, starts) <= gap_limit_ns) &
                     (_bracket_gap_ns(reference, ends) <= gap_limit_ns))
        starts, ends = starts[supported], ends[supported]
        if not len(starts):
            result["rpe"][str(float(duration))] = {"pairs": 0}
            continue
        est_p, est_r = sample(estimate, np.concatenate([starts, ends]))
        ref_p, ref_r = sample(reference, np.concatenate([starts, ends]))
        count = len(starts)
        est_local = est_r[:count].inv().apply(est_p[count:] - est_p[:count])
        ref_local = ref_r[:count].inv().apply(ref_p[count:] - ref_p[:count])
        est_delta_r = est_r[:count].inv() * est_r[count:]
        ref_delta_r = ref_r[:count].inv() * ref_r[count:]
        translation_error = np.linalg.norm(est_local - ref_local, axis=1)
        rotation_error = (ref_delta_r.inv() * est_delta_r).magnitude()
        result["rpe"][str(float(duration))] = {
            "pairs": int(count),
            "translation_rmse_m": _rmse(translation_error),
            "translation_median_m": float(np.median(translation_error)),
            "translation_p95_m": float(np.percentile(translation_error, 95)),
            "rotation_rmse_deg": float(np.rad2deg(_rmse(rotation_error))),
        }
    return result


def parse_named_path(value):
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-topic", default="/Odometry")
    parser.add_argument("--estimate", action="append", type=parse_named_path, required=True,
                        metavar="NAME=PATH")
    parser.add_argument("--estimate-topic", default="/Odometry")
    parser.add_argument("--grid", choices=("estimate", "reference"), default="estimate")
    parser.add_argument("--rpe-seconds", type=float, nargs="+", default=[1.0, 5.0])
    parser.add_argument("--max-interpolation-gap", type=float, default=0.2)
    parser.add_argument("--estimate-position-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"),
                        help="body-frame sensor-to-reference-position lever arm in meters")
    parser.add_argument("--position-only", action="store_true",
                        help="skip orientation and relative-pose metrics when the reference has no attitude")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_interpolation_gap <= 0:
        parser.error("--max-interpolation-gap must be positive")
    if any(duration <= 0 for duration in args.rpe_seconds):
        parser.error("--rpe-seconds values must be positive")
    reference = load_trajectory(args.reference, args.reference_topic,
                                allow_zero_quaternion=args.position_only)
    if len({name for name, _ in args.estimate}) != len(args.estimate):
        parser.error("estimate names must be unique")
    result = {"reference": {"path": str(args.reference), "topic": args.reference_topic,
                            "samples": int(len(reference.stamp_ns))},
              "grid": args.grid,
              "max_interpolation_gap_s": args.max_interpolation_gap,
              "estimate_position_offset_body_m": args.estimate_position_offset,
              "position_only": args.position_only,
              "methods": {}}
    for name, path in args.estimate:
        estimate = load_trajectory(path, args.estimate_topic)
        result["methods"][name] = {
            "path": str(path), "samples": int(len(estimate.stamp_ns)),
            **evaluate_pair(estimate, reference, rpe_seconds=args.rpe_seconds,
                            grid=args.grid,
                            max_interpolation_gap_s=args.max_interpolation_gap,
                            estimate_position_offset=args.estimate_position_offset,
                            position_only=args.position_only),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
