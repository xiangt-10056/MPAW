#!/usr/bin/env python3
"""Isolated ROS1 replay. The four conditions share the same evidence pipeline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"observe": (False, False), "budget": (True, False),
              "mirror": (False, True), "mpaw": (True, True)}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(4 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def settings(config, variant, out, diagnostics, surface_evidence=None):
    params = yaml.safe_load(config.read_text())
    if not params["mirror_ray"].get("temporal") or not params.get("reflection_evidence_observe"):
        raise ValueError("An enabled temporal evidence pipeline is required")
    if surface_evidence not in (None, "scan", "occlusion", "context"):
        raise ValueError("Unknown temporal surface evidence")
    if surface_evidence is not None:
        params["mirror_ray"]["surface_evidence"] = surface_evidence
    params["use_sim_time"] = True
    budget, mirror = CONDITIONS[variant]
    selection = params["native_direction"]
    for key in ["audit", "samples", "schur_budget_audit", "schur_full_candidate_limit"]:
        selection.pop(key, None)
    if diagnostics:
        selection.update(audit=str(out / "selection.csv"), samples=str(out / "samples.csv"))
    if budget:
        if selection["mode"] != "schur" or not 0 < selection["schur_minimum_retention"] <= 1:
            raise ValueError("An adaptive Schur budget is required for the budget conditions")
        selection["schur_budget_audit"] = str(out / "budget.csv")
    else:
        selection.update(mode="off", schur_minimum_retention=0.0, dense_guard=False)
    if not 0 < params["mirror_ray"]["weight"] < 1:
        raise ValueError("Specify the enabled weight in the configuration")
    if not mirror:
        params["mirror_ray"]["weight"] = 1.0
    params["mirror_ray"]["audit"] = str(out / "mirror_ray.csv")
    return params


def stop(proc):
    if proc.poll() is not None:
        return
    for sig, timeout in [(signal.SIGINT, 6), (signal.SIGTERM, 3), (signal.SIGKILL, 3)]:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
    proc.wait(timeout=3)


def clock_tail(last_time, seconds):
    from rosgraph_msgs.msg import Clock
    import rospy
    rospy.init_node("ablation_clock_tail", anonymous=True)
    pub = rospy.Publisher("/clock", Clock, queue_size=10, latch=True)
    time.sleep(.4)
    start = time.monotonic()
    ticks = 0
    while time.monotonic() - start < seconds and not rospy.is_shutdown():
        ticks += 1
        pub.publish(Clock(clock=rospy.Time.from_sec(last_time + ticks * .01)))
        time.sleep(.01)
    print("clock only; no sensor or reference messages", ticks, flush=True)


def run(a, condition, input_hash):
    import rosbag
    out = (a.output / condition).resolve()
    out.mkdir(parents=True, exist_ok=False)
    params = settings(a.config, condition, out, a.diagnostics, a.surface_evidence)
    topics = [params.get("common/" + key, params.get("common", {}).get(key))
              for key in ("lid_topic", "imu_topic")]
    with rosbag.Bag(str(a.bag)) as source:
        end = source.get_end_time()
        duration = end - source.get_start_time()
        if None in topics or len(set(topics)) != 2 or not all(source.get_message_count(t) for t in topics):
            raise ValueError("Missing LiDAR or IMU topic")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = dict(os.environ, ROS_MASTER_URI=f"http://127.0.0.1:{port}", ROS_HOSTNAME="127.0.0.1",
               ROS_HOME=str(out / "ros_home"), OMP_NUM_THREADS="1", FAST_LIO_SYNC_REBUILD="1")
    requested = out / "params.yaml"
    requested.write_text(yaml.safe_dump(params))
    children = []
    binary_hash = fingerprint(a.binary)

    def start(name, argv):
        with (out / (name + ".log")).open("w") as log:
            process = subprocess.Popen(list(map(str, argv)), cwd=out, env=env, start_new_session=True,
                                       stdout=log, stderr=subprocess.STDOUT)
        children.append(process)
        return process

    print("starting", condition, out, flush=True)
    try:
        core = start("core", ["roscore", "-p", port])
        for _ in range(45):
            if core.poll() is not None:
                raise RuntimeError("ROS master failed to start")
            if subprocess.call(["rosparam", "list"], env=env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0:
                break
            time.sleep(.2)
        else:
            raise RuntimeError("Cannot reach isolated ROS master")
        subprocess.run(["rosparam", "load", requested], env=env, check=True)
        subprocess.run(["rosparam", "dump", out / "actual_params.yaml"], env=env, check=True)
        mapping = start("mapping", [a.binary, "__name:=laserMapping"])
        recorder = start("record", ["rosbag", "record", "-O", out / "output.bag", "/Odometry"])
        time.sleep(2)
        if mapping.poll() is not None or recorder.poll() is not None:
            raise RuntimeError("Node startup failed, inspect " + str(out))
        play = start("play", ["rosbag", "play", "--clock", "--quiet", "--queue=20000",
                              "--wait-for-subscribers", "-r", a.rate,
                              a.bag, "--topics", *topics])
        if play.wait(timeout=duration / a.rate + 120):
            raise RuntimeError("Playback failed")
        if a.clock_tail:
            tail = start("clock", [sys.executable, Path(__file__).resolve(),
                                   "--clock-only", end, a.clock_tail])
            if tail.wait(timeout=a.clock_tail + 15):
                raise RuntimeError("Clock tail failed")
        else:
            time.sleep(4)
        if mapping.poll() is not None or recorder.poll() is not None:
            raise RuntimeError("ROS node exited during replay")
    finally:
        for process in reversed(children):
            stop(process)
    with rosbag.Bag(str(out / "output.bag")) as result:
        stamps = [m.header.stamp.to_nsec() for _, m, _ in result.read_messages(topics=["/Odometry"])]
    if len(stamps) != a.expected or any(x >= y for x, y in zip(stamps, stamps[1:])):
        raise RuntimeError(f"Invalid replay {condition}, {len(stamps)}/{a.expected} poses")
    for name in (["mirror_ray", "budget"] if CONDITIONS[condition][0] else ["mirror_ray"]):
        with (out / (name + ".csv")).open() as source:
            times = [float(row["timestamp"]) for row in csv.DictReader(source)]
        if len(times) != len(stamps) or not all(abs(x - y * 1e-9) < 1e-6 for x, y in zip(times, stamps)):
            raise ValueError("Missing or unpaired audit " + name)
    if fingerprint(a.binary) != binary_hash:
        raise RuntimeError("Binary changed while replaying")
    manifest = dict(condition=condition, frames=len(stamps), expected_frames=a.expected,
                    topics=topics, binary_sha256=binary_hash, input_sha256=input_hash,
                    config_sha256=fingerprint(a.config), requested_sha256=fingerprint(requested),
                    output_sha256=fingerprint(out / "output.bag"), rate=a.rate,
                    clock_tail_s=a.clock_tail, player_queue=20000, selection_diagnostics=a.diagnostics)
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("complete", condition, len(stamps), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--bag", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config/mpaw.yaml")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected", type=int, required=True, help="Expected number of odometry samples")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--surface-evidence", choices=("scan", "occlusion", "context"),
                   help="Override the temporal surface evidence for this ablation")
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--clock-tail", type=float, default=0.0)
    p.add_argument("--diagnostics", action="store_true", help="Also run and log comparison selectors")
    a = p.parse_args()
    if not 0 < a.rate < float("inf") or not 0 <= a.clock_tail < float("inf") or a.expected < 3:
        p.error("Invalid rate, tail duration or sample count")
    a.bag = a.bag.resolve(strict=True)
    a.binary = a.binary.resolve(strict=True)
    input_hash = fingerprint(a.bag)
    for condition in a.conditions:
        run(a, condition, input_hash)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--clock-only":
        clock_tail(float(sys.argv[2]), float(sys.argv[3]))
    else:
        main()
