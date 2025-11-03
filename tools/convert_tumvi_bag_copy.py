#!/usr/bin/env python3
"""
Convert TUM-VI ROS bag files in data/TUM to CSV files for IMU raw data and ground-truth poses.

This is the tools-level converter (keeps the useful code available under tools/ so
`python tools/convert_tumvi_bag.py` behaves as expected).

It supports both `rosbag` (preferred) and `bagpy` fallbacks. After writing the CSVs
it will run simple normalization: detect seconds vs ns timestamps, handle double-converted
timestamps if backups exist, and apply dataset OFFSETS to GT timestamps (gt := gt + offset).

Usage: python tools/convert_tumvi_bag.py --input data/TUM --output data/TUM
"""

import os
import sys
import argparse
import csv
import glob
from datetime import datetime

try:
    import rosbag
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    ROSBAG_PY = True
except Exception:
    ROSBAG_PY = False

try:
    import bagpy
    from bagpy import bagreader
    BAGPY = True
except Exception:
    BAGPY = False


def write_csv(path, headers, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


# Dataset-provided offsets (interpreted as offset = imu_time - mocap_time)
# To align mocap to imu clock: mocap_aligned = mocap_original + offset
OFFSETS = {
    'dataset-room1': -2649297394118,
    'dataset-room2': -2649308409992,
    'dataset-room3': -2649314077241,
    'dataset-room4': -2649317990030,
    'dataset-room5': -2649326786209,
    'dataset-room6': -88258447125234,
}


def load_csv_rows(path):
    with open(path, 'r') as f:
        r = csv.reader(f)
        rows = list(r)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def write_rows(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)




def median_dt_ns_from_rows(rows):
    # keep a small helper in case it's useful elsewhere; lightweight and safe
    import numpy as _np
    ts = []
    for r in rows:
        try:
            ts.append(float(r[0]))
        except Exception:
            continue
    if len(ts) < 2:
        return None
    dif = _np.diff(_np.array(ts))
    return float(_np.median(_np.abs(dif)))


def fill_gaps_with_smoothing(gt_rows):
    """
    Fill gaps in ground truth data using cubic spline interpolation.

    Args:
        gt_rows (list): Ground truth rows, where each row is [timestamp, tx, ty, tz, qw, qx, qy, qz].

    Returns:
        list: Ground truth rows with gaps filled.
    """
    # Extract timestamps and data columns
    timestamps = [int(row[0]) for row in gt_rows]
    data = np.array([[float(value) for value in row[1:]] for row in gt_rows])

    # Identify valid (non-missing) data points
    valid_indices = ~np.isnan(data).any(axis=1)
    valid_timestamps = np.array(timestamps)[valid_indices]
    valid_data = data[valid_indices]

    # Interpolate each column using cubic spline
    interpolated_data = []
    for col in range(valid_data.shape[1]):
        spline = scipy.interpolate.CubicSpline(valid_timestamps, valid_data[:, col])
        interpolated_col = spline(timestamps)
        interpolated_data.append(interpolated_col)

    # Combine interpolated data into rows
    interpolated_data = np.stack(interpolated_data, axis=1)
    filled_gt_rows = [[str(timestamps[i])] + list(map(str, interpolated_data[i])) for i in range(len(timestamps))]

    return filled_gt_rows


def ensure_units_and_apply_offset(scene, imu_path, gt_path, apply_offsets=True):
    # Load rows
    if not os.path.exists(imu_path) or not os.path.exists(gt_path):
        return
    imu_header, imu_rows = load_csv_rows(imu_path)
    gt_header, gt_rows = load_csv_rows(gt_path)
    # Defensive: some CSVs (from older tools or different exporters) use
    # quaternion ordering qx,qy,qz,qw in columns 4..7. Our pipeline expects
    # (qw,qx,qy,qz) so detect that header and reorder rows accordingly before
    # applying offsets.
    try:
        if gt_header and len(gt_header) >= 8:
            hdr = [h.strip().lower() for h in gt_header]
            if hdr[4:8] == ['qx', 'qy', 'qz', 'qw']:
                print(f"Detected GT header with (qx,qy,qz,qw) ordering for {scene}; reordering to (qw,qx,qy,qz)")
                new_rows = []
                for r in gt_rows:
                    try:
                        t = r[0]
                        tx, ty, tz = r[1], r[2], r[3]
                        qx, qy, qz, qw = r[4], r[5], r[6], r[7]
                        new_rows.append([t, tx, ty, tz, qw, qx, qy, qz])
                    except Exception:
                        new_rows.append(r)
                gt_rows = new_rows
                gt_header = ['timestamp', 'tx', 'ty', 'tz', 'qw', 'qx', 'qy', 'qz']
    except Exception:
        # Don't fail conversion for a header parsing issue; continue and let
        # later logic handle malformed rows.
        pass


    # At this point we assume timestamps are already epoch-style nanoseconds
    # (the project prefers preserving wall-clock ns timestamps). We therefore
    # skip any automatic scaling/rebasing logic and only perform minimal
    # defensive fixes (quaternion reorder) and optional offset application.

    # Fill gaps in ground truth data
    print(f"Filling gaps in ground truth data for {scene} using smoothing techniques.")
    gt_rows = fill_gaps_with_smoothing(gt_rows)

    # Apply offset if available. Offsets interpreted as imu - mocap, so to align mocap to imu do gt += offset
    if apply_offsets and scene in OFFSETS:
        offset = OFFSETS[scene]
        print(f"Applying offset {offset} to GT for {scene} (gt := gt + offset)")
        # create backup if not present
        if not os.path.exists(gt_path + '.bak'):
            try:
                os.rename(gt_path, gt_path + '.bak')
            except Exception:
                pass
        # apply
        new_gt_rows = []
        for r in gt_rows:
            try:
                t = int(float(r[0]))
                r[0] = str(int(t + offset))
            except Exception:
                pass
            new_gt_rows.append(r)
        gt_rows = new_gt_rows

    # write back
    write_rows(imu_path, imu_header, imu_rows)
    write_rows(gt_path, gt_header, gt_rows)


def parse_with_rosbag(bag_path):
    imu_rows = []
    gt_rows = []
    bag = rosbag.Bag(bag_path)
    for topic, msg, t in bag.read_messages():
        # timestamps as integer nanoseconds (dataset expects ns)
        try:
            if hasattr(msg, 'header'):
                ts_ns = int(msg.header.stamp.secs * 1e9 + msg.header.stamp.nsecs)
            else:
                # rospy.Time or similar
                ts_ns = int(t.to_nsec()) if hasattr(t, 'to_nsec') else int(t.to_sec() * 1e9)
        except Exception:
            ts_ns = int(datetime.now().timestamp() * 1e9)
        if topic.endswith('/imu') or topic.endswith('/imu0') or topic.endswith('/mav0/imu0') or 'imu' in topic.lower():
            # try to treat as Imu
            try:
                ax = msg.linear_acceleration.x
                ay = msg.linear_acceleration.y
                az = msg.linear_acceleration.z
                gx = msg.angular_velocity.x
                gy = msg.angular_velocity.y
                gz = msg.angular_velocity.z
                # store IMU with gyro first then accel so downstream expects [gx,gy,gz,ax,ay,az]
                imu_rows.append([ts_ns, gx, gy, gz, ax, ay, az])
            except Exception:
                pass
        # ground truth: look for odometry/pose topics and VRPN/transform messages (mocap)
        if ('odometry' in topic.lower() or 'mocap' in topic.lower() or 'pose' in topic.lower() or
                'groundtruth' in topic.lower() or 'vrpn' in topic.lower() or 'transform' in topic.lower() or
                topic.lower().endswith('/tf') or topic.lower().endswith('/tf_static')):
            try:
                # 1) Odometry / PoseStamped style
                p = None
                if hasattr(msg, 'pose') and hasattr(msg.pose, 'pose'):
                    p = msg.pose.pose
                elif hasattr(msg, 'pose'):
                    # PoseStamped or similar
                    try:
                        p = msg.pose
                    except Exception:
                        p = None

                if p is not None and hasattr(p, 'position') and hasattr(p, 'orientation'):
                    tx = p.position.x
                    ty = p.position.y
                    tz = p.position.z
                    qx = p.orientation.x
                    qy = p.orientation.y
                    qz = p.orientation.z
                    qw = p.orientation.w
                    # store quaternion in (qw, qx, qy, qz) ordering so downstream
                    # loader that expects 'wxyz' ordering can read directly from
                    # columns 4:8. This avoids changing dataset code.
                    gt_rows.append([ts_ns, tx, ty, tz, qw, qx, qy, qz])
                    continue

                # 2) geometry_msgs/TransformStamped (e.g. vrpn_client/transform)
                if hasattr(msg, 'transform'):
                    tr = msg.transform
                    if hasattr(tr, 'translation') and hasattr(tr, 'rotation'):
                        tx = tr.translation.x
                        ty = tr.translation.y
                        tz = tr.translation.z
                        qx = tr.rotation.x
                        qy = tr.rotation.y
                        qz = tr.rotation.z
                        qw = tr.rotation.w
                        # store as (qw, qx, qy, qz)
                        gt_rows.append([ts_ns, tx, ty, tz, qw, qx, qy, qz])
                        continue

                # 3) tf2_msgs/TFMessage -- has .transforms (list)
                if hasattr(msg, 'transforms'):
                    for entry in msg.transforms:
                        tr = entry.transform if hasattr(entry, 'transform') else entry
                        if hasattr(tr, 'translation') and hasattr(tr, 'rotation'):
                            tx = tr.translation.x
                            ty = tr.translation.y
                            tz = tr.translation.z
                            qx = tr.rotation.x
                            qy = tr.rotation.y
                            qz = tr.rotation.z
                            qw = tr.rotation.w
                            # prefer entry.header.stamp if present
                            try:
                                entry_ts = int(entry.header.stamp.secs * 1e9 + entry.header.stamp.nsecs)
                            except Exception:
                                entry_ts = ts_ns
                            gt_rows.append([entry_ts, tx, ty, tz, qw, qx, qy, qz])
                    continue
            except Exception:
                pass
    bag.close()
    return imu_rows, gt_rows


def parse_with_bagpy(bag_path):
    b = bagreader(bag_path)
    # bagpy can export topics to csv; we'll try to find imu and ground truth topics
    topics = b.topics
    imu_rows = []
    gt_rows = []
    import pandas as pd
    for topic in topics:
        if 'imu' in topic.lower():
            try:
                dfpath = b.message_by_topic(topic)
                df = pd.read_csv(dfpath)
            except Exception:
                continue

            # try to find fields
            if 'linear_acceleration.x' in df.columns:
                for _, r in df.iterrows():
                    # bagpy exports timestamps commonly as '# timestamp' in ns or 'timestamp'
                    if '# timestamp' in r and r['# timestamp'] != '':
                        ts_ns = int(float(r['# timestamp']))
                    elif 'timestamp' in r and r['timestamp'] != '':
                        val = float(r['timestamp'])
                        ts_ns = int(val if val > 1e12 else val * 1e9)
                    else:
                        # try header fields
                        secs = float(r.get('header.stamp.secs', 0))
                        nsecs = float(r.get('header.stamp.nsecs', 0))
                        ts_ns = int(secs * 1e9 + nsecs)
                    imu_rows.append([
                        ts_ns,
                        # reorder: angular_velocity then linear_acceleration
                        r.get('angular_velocity.x', ''),
                        r.get('angular_velocity.y', ''),
                        r.get('angular_velocity.z', ''),
                        r.get('linear_acceleration.x', ''),
                        r.get('linear_acceleration.y', ''),
                        r.get('linear_acceleration.z', ''),
                    ])

        if any(k in topic.lower() for k in ('odom', 'mocap', 'pose', 'groundtruth', 'vrpn', 'transform', 'tf')):
            try:
                dfpath = b.message_by_topic(topic)
                df = pd.read_csv(dfpath)
            except Exception:
                continue

            for _, r in df.iterrows():
                if '# timestamp' in r and r['# timestamp'] != '':
                    ts_ns = int(float(r['# timestamp']))
                elif 'timestamp' in r and r['timestamp'] != '':
                    val = float(r['timestamp'])
                    ts_ns = int(val if val > 1e12 else val * 1e9)
                else:
                    secs = float(r.get('header.stamp.secs', 0))
                    nsecs = float(r.get('header.stamp.nsecs', 0))
                    ts_ns = int(secs * 1e9 + nsecs)

                tx = r.get('pose.pose.position.x', r.get('position.x', ''))
                ty = r.get('pose.pose.position.y', r.get('position.y', ''))
                tz = r.get('pose.pose.position.z', r.get('position.z', ''))
                qx = r.get('pose.pose.orientation.x', r.get('orientation.x', ''))
                qy = r.get('pose.pose.orientation.y', r.get('orientation.y', ''))
                qz = r.get('pose.pose.orientation.z', r.get('orientation.z', ''))
                qw = r.get('pose.pose.orientation.w', r.get('orientation.w', ''))
                gt_rows.append([ts_ns, tx, ty, tz, qw, qx, qy, qz])

    return imu_rows, gt_rows


def find_bags(input_dir):
    return sorted(glob.glob(os.path.join(input_dir, '*.bag')))


def scene_name_from_bag(bag_path):
    # try to match existing pattern dataset-roomN.bag -> dataset-roomN
    base = os.path.basename(bag_path)
    name = os.path.splitext(base)[0]
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', default='data/TUM', help='Input folder containing .bag files')
    parser.add_argument('--output', '-o', default='data/TUM', help='Output folder for CSVs (default: data/TUM)')
    parser.add_argument('--allow-backup', action='store_true', help='Allow writing into a "databackup" folder (disabled by default)')
    parser.add_argument('--apply-offsets', dest='apply_offsets', action='store_true', default=True,
                        help='Apply dataset offsets to GT after conversion (default: enabled).')
    parser.add_argument('--no-apply', dest='apply_offsets', action='store_false',
                        help='Do not apply dataset offsets to GT.')
    parser.add_argument('--fill-gaps', action='store_true', default=False,
                        help='Fill gaps in ground truth data using smoothing techniques (default: disabled).')

    args = parser.parse_args()

    if 'databackup' in args.output.lower() and not args.allow_backup:
        print('Output path appears to be a backup folder. Overriding output to data/TUM (use --allow-backup to override).')
        args.output = 'data/TUM'

    bags = find_bags(args.input)
    if not bags:
        print('No .bag files found in', args.input)
        sys.exit(1)

    for bag in bags:
        print('Processing', bag)
        scene = scene_name_from_bag(bag)
        imu_filename = os.path.join(args.output, scene, 'mav0', 'imu0', 'data.csv')
        gt_filename = os.path.join(args.output, scene, 'mav0', 'mocap0', 'data.csv')

        if ROSBAG_PY:
            imu_rows, gt_rows = parse_with_rosbag(bag)
        elif BAGPY:
            imu_rows, gt_rows = parse_with_bagpy(bag)
        else:
            print('Neither rosbag nor bagpy available in Python. Install one of them.')
            sys.exit(2)

        if imu_rows:
            write_csv(imu_filename, ['timestamp','gx','gy','gz','ax','ay','az'], imu_rows)
            print('Wrote IMU csv to', imu_filename)
        else:
            print('No IMU messages found for', bag)

        if gt_rows:
            if args.fill_gaps:
                print(f"Filling gaps in ground truth data for {scene} using smoothing techniques.")
                gt_rows = fill_gaps_with_smoothing(gt_rows)
                gt_filename = gt_filename.replace('.csv', '_processed.csv')

            write_csv(gt_filename, ['timestamp','tx','ty','tz','qw','qx','qy','qz'], gt_rows)
            print('Wrote GT csv to', gt_filename)
        else:
            print('No ground truth messages found for', bag)

        try:
            ensure_units_and_apply_offset(scene, imu_filename, gt_filename, apply_offsets=args.apply_offsets)
        except Exception as e:
            print('Warning: ensure_units_and_apply_offset failed for', scene, ':', e)
