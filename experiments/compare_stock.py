#!/usr/bin/env python3
"""Compare two saved /Odometry tracks on the same support as the reported stock runs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import evaluate_trajectory as ev


def restrict(track, stamps):
    indices = np.searchsorted(track.stamp_ns, stamps)
    if (len(stamps) < 3 or np.any(indices >= len(track.stamp_ns))
            or not np.array_equal(track.stamp_ns[indices], stamps)):
        raise ValueError("Not enough exactly shared timestamps")
    return ev.Trajectory(stamps, track.position[indices], track.quaternion_xyzw[indices])


def compare(stock, mpaw, reference, leica_grid, options):
    common = np.intersect1d(stock.stamp_ns, mpaw.stamp_ns)
    options = options.copy()
    if leica_grid:
        # Do not extrapolate either estimate at an unsupported reference stamp.
        times = reference.stamp_ns
        valid = np.ones(len(times), dtype=bool)
        for track in (stock, mpaw):
            valid &= (times >= track.stamp_ns[0]) & (times <= track.stamp_ns[-1])
            valid &= ev._bracket_gap_ns(track, times) <= 200_000_000
        reference = restrict(reference, times[valid])
        options.update(grid="reference", max_interpolation_gap_s=0.2)
    else:
        stock, mpaw = restrict(stock, common), restrict(mpaw, common)
    baseline = ev.evaluate_pair(stock, reference, **options)
    final = ev.evaluate_pair(mpaw, reference, **options)
    if baseline["common_samples"] != final["common_samples"]:
        raise ValueError("Unpaired evaluation support")
    denom = baseline["position_ate_rmse_m"]
    return {
        "identical_output_timestamps": len(common),
        "evaluation": options,
        "upstream": baseline,
        "mpaw": final,
        "reduction_vs_upstream_pct": (
            100 * (1 - final["position_ate_rmse_m"] / denom) if denom else None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["flight", "exp07", "exp18", "ntu"], required=True)
    for key in ("upstream", "mpaw", "reference", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    ntu = args.profile == "ntu"
    topic = "/leica/pose/relative" if ntu else "/Odometry"
    options = dict(
        position_only=ntu or args.profile == "exp07",
        grid="reference" if args.profile == "exp07" else "estimate",
        max_interpolation_gap_s=0.11 if args.profile == "exp18" else 0.2,
        estimate_position_offset=[-0.293656, -0.012288, -0.273095] if ntu else [0.0] * 3,
        rpe_seconds=[1, 5, 10],
    )
    ref = ev.load_trajectory(args.reference, topic, allow_zero_quaternion=options["position_only"])
    stock = ev.load_trajectory(args.upstream, "/Odometry")
    full = ev.load_trajectory(args.mpaw, "/Odometry")
    result = compare(stock, full, ref, ntu, options)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
