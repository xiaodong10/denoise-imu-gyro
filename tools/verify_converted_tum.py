#!/usr/bin/env python3
"""
Verify converted TUM-VI CSVs in data/TUM.
Prints first/last timestamps, median sample intervals and the GT-IMU offset after rebase.
Exits with non-zero code if obvious problems are found.
"""
import os
import numpy as np
import sys


def read_ts(path):
    if not os.path.exists(path):
        return None
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    if a.size == 0:
        return None
    if a.ndim == 1:
        return a[0:1,0] if a.shape[0] > 0 else None
    return a[:,0]


def stats(ts):
    if ts is None or len(ts) == 0:
        return None
    return {
        'first': float(ts[0]),
        'last': float(ts[-1]),
        'median_dt': float(np.median(np.abs(np.diff(ts)))) if len(ts) > 1 else None,
        'count': len(ts),
    }


def main():
    root = os.path.join('data', 'TUM')
    if not os.path.isdir(root):
        print('data/TUM not found')
        sys.exit(2)
    ok = True
    for seq in sorted(os.listdir(root)):
        seqp = os.path.join(root, seq)
        if 'room' not in seq or not os.path.isdir(seqp):
            continue
        imu_p = os.path.join(seqp, 'mav0', 'imu0', 'data.csv')
        gt_p = os.path.join(seqp, 'mav0', 'mocap0', 'data.csv')
        imu_ts = read_ts(imu_p)
        gt_ts = read_ts(gt_p)
        s_imu = stats(imu_ts)
        s_gt = stats(gt_ts)
        print('\nSequence:', seq)
        if s_imu is None:
            print('  IMU missing or empty:', imu_p); ok = False; continue
        if s_gt is None:
            print('  GT missing or empty:', gt_p); ok = False; continue
        print('  IMU: count=%d first=%d last=%d median_dt=%.0f ns (~%.2f Hz)' % (
            s_imu['count'], s_imu['first'], s_imu['last'], s_imu['median_dt'], 1e9 / s_imu['median_dt']))
        print('  GT : count=%d first=%d last=%d median_dt=%.0f ns (~%.2f Hz)' % (
            s_gt['count'], s_gt['first'], s_gt['last'], s_gt['median_dt'], 1e9 / s_gt['median_dt']))
        # compute alignment for first samples
        delta = s_gt['first'] - s_imu['first']
        print('  GT_first - IMU_first =', delta, 'ns (%.3f s)' % (delta / 1e9))
        if abs(delta) > 1e7:
            print('  WARNING: large residual between GT and IMU (>10ms)')
            ok = False
    if not ok:
        print('\nVerification FAILED: see warnings above')
        sys.exit(1)
    print('\nVerification PASSED: timestamps look consistent and aligned (within 10ms)')


if __name__ == '__main__':
    main()
