#!/usr/bin/env python3
"""Paired analytic room experiment. All geometry and noise values are specified here.

The trajectory is never added to the replay bag. This experiment is a sensitivity
analysis with an ideal plane and an assumed noise model, not a calibrated sensor.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import rosbag
import rospy
from geometry_msgs.msg import Vector3
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert_mid360 import CLOUD, FIELDS, IMU, OUTPUT


def motion(t):
    """An out-and-back trajectory with lateral motion, yaw and 1 s still at each end."""
    omega = 2 * np.pi / 28
    u = np.clip(t - 1.0, 0.0, 28.0) * omega
    moving = (t > 1) & (t < 29)
    b = 1 - np.cos(u)
    x = 8 * b
    y = 0.3 * np.sin(2 * u) * b
    yaw = 0.15 * np.sin(u) * b
    yaw_rate = 0.15 * omega * (np.cos(u) * b + np.sin(u) ** 2) * moving
    ax = 8 * omega * omega * np.cos(u) * moving
    ay = 0.3 * omega * omega * (
        -4 * np.sin(2 * u) * b
        + 4 * np.cos(2 * u) * np.sin(u)
        + np.sin(2 * u) * np.cos(u)
    ) * moving
    return x, y, yaw, yaw_rate, ax, ay


def trace(x, y, z, dx, dy, dz):
    """Nearest ray intersection inside the room, including three pilasters."""
    distance = np.minimum(
        np.minimum(np.where(dx > 0, 20 - x, -4 - x) / dx,
                   np.where(dy > 0, 2.8 - y, -2.8 - y) / dy),
        np.where(dz > 0, 1.6 - z, -1.4 - z) / dz,
    )
    for cx in (1.5, 8.0, 14.5):
        t1, t2 = (cx - 0.33 - x) / dx, (cx + 0.33 - x) / dx
        s1, s2 = (-2.8 - y) / dy, (-2.27 - y) / dy
        near = np.maximum(np.minimum(t1, t2), np.minimum(s1, s2))
        far = np.minimum(np.maximum(t1, t2), np.maximum(s1, s2))
        visible = (near > 1e-5) & (near < far) & (near < distance)
        distance = np.where(visible, near, distance)
    return distance


def generate(dst, seed, mirror, noise_scale):
    rng = np.random.default_rng(seed)
    start = 1_700_000_000

    def stamp(t):
        return rospy.Time.from_sec(start + float(t))

    # The paired runs of one seed have exactly the same IMU input.
    t = np.arange(-0.2, 30.21, 0.005)
    x, y, yaw, rate, ax, ay = motion(t)
    c, s = np.cos(yaw), np.sin(yaw)
    acc = np.stack([c * ax + s * ay, -s * ax + c * ay, np.full_like(ax, 9.81)], axis=1)
    gyro = np.stack([np.zeros_like(rate), np.zeros_like(rate), rate], axis=1)
    acc += rng.normal(0, 0.055, acc.shape) + rng.normal(0, 0.035, 3)
    gyro += rng.normal(0, 0.003, gyro.shape) + rng.normal(0, 0.0006, 3)
    rot = Rotation.from_euler("z", yaw).as_quat()
    np.savetxt(dst / "pose.tum", np.c_[start + t, x, y, 0 * x, rot], fmt="%.10f")

    count = 480 * 16
    beam = np.arange(count) % 16
    offsets = np.arange(count) * (0.1 / count)
    altitude = np.deg2rad(-22.5 + beam * 3)
    ca, dz = np.cos(altitude), np.sin(altitude)
    panel = virtual = returns = 0
    j = 0
    with rosbag.Bag(str(dst / "input.bag"), "w") as bag:
        for i in range(301):
            while j < len(t) and (i == 300 or t[j] < i * 0.1):
                at = stamp(t[j])
                msg = Imu(header=Header(stamp=at, frame_id="imu"),
                          angular_velocity=Vector3(*gyro[j]),
                          linear_acceleration=Vector3(*acc[j]))
                bag.write(IMU, msg, at)
                j += 1
            if i == 300:
                break
            az = 2 * np.pi * offsets / 0.1 + rng.uniform(-np.pi / 480, np.pi / 480)
            x, y, yaw = motion(i * 0.1 + offsets)[:3]
            dx, dy = ca * np.cos(az + yaw), ca * np.sin(az + yaw)
            d = trace(x, y, 0.0, dx, dy, dz)
            hit = ((np.abs(y + d * dy - 2.8) < 1e-6)
                   & (x + d * dx > -2.0) & (x + d * dx < 18.0)
                   & (np.abs(d * dz) < 1.25))
            draw = rng.random(count)
            reflected = hit & (draw < 0.65) & mirror
            direct = hit & (draw >= 0.65) & mirror
            keep = ~(hit & (draw >= 0.90) & mirror)
            # The panel normal is parallel to y. Reflect by reversing dy.
            r = reflected
            d[r] += trace(x[r] + d[r] * dx[r], 2.8, d[r] * dz[r], dx[r], -dy[r], dz[r])
            d += rng.normal(0, 0.015, count) * np.where(reflected, noise_scale, 1.0)
            intensity = np.maximum(
                1.0, np.where(reflected, 8.0, np.where(direct, 165.0, 40.0))
                + rng.normal(0, 3, count))
            cloud = np.zeros(count, dtype=CLOUD)
            cloud["x"], cloud["y"], cloud["z"] = ca * np.cos(az) * d, ca * np.sin(az) * d, dz * d
            cloud["ring"], cloud["intensity"] = beam, intensity
            cloud["t"] = np.rint(offsets * 1e9)
            cloud["range"], cloud["reflectivity"] = np.rint(d * 1000), intensity
            cloud = cloud[keep]
            at = stamp(i * 0.1)
            msg = PointCloud2(header=Header(stamp=at, frame_id="lidar"), height=1,
                              width=len(cloud), fields=FIELDS, is_bigendian=False,
                              point_step=CLOUD.itemsize, row_step=cloud.nbytes,
                              data=cloud.tobytes(), is_dense=True)
            bag.write(OUTPUT, msg, at)
            returns += len(cloud)
            panel += int((hit & keep).sum())
            virtual += int(r.sum())
    manifest = dict(seed=seed, mirror=mirror, virtual_noise_scale=noise_scale,
                    rays=300 * count, returned=returns, panel_returns=panel,
                    virtual_returns=virtual)
    (dst / "input.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--scene", choices=("matte", "panel", "weak"), required=True)
    args = parser.parse_args()
    for seed in args.seeds:
        folder = args.out / (args.scene + str(seed))
        folder.mkdir(parents=True, exist_ok=False)
        generate(folder, seed, args.scene != "matte", 5.0 if args.scene == "weak" else 1.0)
        print(folder, flush=True)


if __name__ == "__main__":
    main()
