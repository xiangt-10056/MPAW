"""Rebuild the Mid-360 LiDAR + raw IMU replay input from the recorded flight."""
import argparse
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
import rosbag
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


LIDAR = '/livox/lidar'
IMU = '/mavros/imu/data_raw'
OUTPUT = '/flight/mid360_points'
LIVOX = np.dtype([('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                  ('reflectivity', 'u1'), ('tag', 'u1'), ('ring', 'u1')])
CLOUD = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                  ('t', '<u4'), ('reflectivity', '<u2'), ('ring', 'u1'), ('tag', 'u1'),
                  ('ambient', '<u2'), ('range', '<u4')])
TYPES = {'<f4': PointField.FLOAT32, '<u4': PointField.UINT32,
         '<u2': PointField.UINT16, '|u1': PointField.UINT8}
FIELDS = [PointField(name, offset, TYPES[dtype.str], 1)
          for name, (dtype, offset) in CLOUD.fields.items()]


def convert_scan(raw):
    # ROS1 Header, timebase, point_num, lidar_id, reserved[3], array length.
    if raw[0] != 'livox_ros_driver2/CustomMsg':
        raise ValueError('Expected recorded Mid-360 CustomMsg')
    data = raw[1]
    if len(data) < 16:
        raise ValueError('Truncated Mid-360 header')
    end = 16 + struct.unpack_from('<I', data, 12)[0]
    if end + 20 > len(data):
        raise ValueError('Truncated Mid-360 metadata')
    count, length = struct.unpack_from('<I4xI', data, end + 8)
    if count != length or len(data) != end + 20 + length * LIVOX.itemsize:
        raise ValueError('Malformed Mid-360 point array')
    source = np.frombuffer(data, dtype=LIVOX, offset=end + 20, count=length)
    target = np.zeros(length, dtype=CLOUD)
    for field in LIVOX.names:
        target[field] = source[field]
    target['intensity'] = source['reflectivity']
    return PointCloud2(header=Header().deserialize(data[:end]), height=1, width=length,
                       fields=FIELDS, is_bigendian=False, point_step=CLOUD.itemsize,
                       row_step=target.nbytes, data=target.tobytes(), is_dense=False)


def prepare(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / 'replay.bag'
        scans = imu = 0
        with rosbag.Bag(str(source)) as incoming, rosbag.Bag(str(staged), 'w', compression='lz4') as outgoing:
            for topic, raw, stamp in incoming.read_messages(topics=[LIDAR, IMU], raw=True):
                if topic == LIDAR:
                    outgoing.write(OUTPUT, convert_scan(raw), stamp)
                    scans += 1
                else:
                    outgoing.write(IMU, raw, stamp, raw=True)
                    imu += 1
        if not scans or not imu:
            raise ValueError(f'Expected both {LIDAR} and {IMU}')
        staged.chmod(0o600)
        os.link(staged, destination)
        print(f'{scans} scans, {imu} IMU messages')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
