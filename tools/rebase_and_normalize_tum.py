#!/usr/bin/env python3
"""Simple rebase/check script for TUM-VI CSVs.

This script assumes both IMU and GT CSVs already use nanosecond timestamps.
It reports counts, first/last timestamps and median sample intervals, and can
optionally apply the dataset OFFSETS (gt := gt + offset). When applying, a
backup `data.csv.bak` is created for each GT file before modification.

Usage:
  # report only
  python tools/rebase_and_normalize_tum.py --data data/TUM

  # apply offsets (creates .bak files)
  python tools/rebase_and_normalize_tum.py --data data/TUM --apply
"""

import os
import argparse
import numpy as np
import csv


OFFSETS = {
	'dataset-room1': -2649297394118,
	'dataset-room2': -2649308409992,
	'dataset-room3': -2649314077241,
	'dataset-room4': -2649317990030,
	'dataset-room5': -2649326786209,
	'dataset-room6': -88258447125234,
}


def read_ts(path):
	if not os.path.exists(path):
		return None
	a = np.genfromtxt(path, delimiter=',', skip_header=1)
	if a.size == 0:
		return None
	if a.ndim == 1:
		return np.array([a[0]])
	return a[:, 0]


def stats(ts):
	if ts is None or len(ts) == 0:
		return None
	return {
		'first': float(ts[0]),
		'last': float(ts[-1]),
		'median_dt': float(np.median(np.abs(np.diff(ts)))) if len(ts) > 1 else None,
		'count': len(ts),
	}


def apply_offset_gt(gt_path, offset):
	if not os.path.exists(gt_path):
		return
	bak = gt_path + '.bak'
	if not os.path.exists(bak):
		os.rename(gt_path, bak)
	with open(bak, 'r') as fr:
		rows = list(csv.reader(fr))
	header = rows[0]
	data = rows[1:]
	out = []
	for r in data:
		try:
			t = int(float(r[0]))
			r[0] = str(int(t + offset))
		except Exception:
			pass
		out.append(r)
	with open(gt_path, 'w', newline='') as fw:
		w = csv.writer(fw)
		w.writerow(header)
		w.writerows(out)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data', default='data/TUM')
	parser.add_argument('--apply', action='store_true', help='Apply offsets in-place (backups created)')
	args = parser.parse_args()

	root = args.data
	sequences = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d)) and 'room' in d]
	if not sequences:
		print('No sequences found in', root)
		return
	for seq in sequences:
		seqp = os.path.join(root, seq)
		imu_p = os.path.join(seqp, 'mav0', 'imu0', 'data.csv')
		gt_p = os.path.join(seqp, 'mav0', 'mocap0', 'data.csv')
		imu_ts = read_ts(imu_p)
		gt_ts = read_ts(gt_p)
		s_imu = stats(imu_ts)
		s_gt = stats(gt_ts)
		print('\nSequence:', seq)
		if s_imu is None:
			print('  IMU missing or empty:', imu_p); continue
		if s_gt is None:
			print('  GT missing or empty:', gt_p); continue
		print('  IMU: count=%d first=%d last=%d median_dt=%.0f ns (~%.2f Hz)' % (
			s_imu['count'], s_imu['first'], s_imu['last'], s_imu['median_dt'], 1e9 / s_imu['median_dt']))
		print('  GT : count=%d first=%d last=%d median_dt=%.0f ns (~%.2f Hz)' % (
			s_gt['count'], s_gt['first'], s_gt['last'], s_gt['median_dt'], 1e9 / s_gt['median_dt']))
		delta = s_gt['first'] - s_imu['first']
		print('  GT_first - IMU_first =', delta, 'ns (%.3f s)' % (delta / 1e9))
		if abs(delta) > 1e7:
			print('  WARNING: large residual between GT and IMU (>10ms)')
		if args.apply and seq in OFFSETS:
			# compute current delta and skip apply if already aligned (idempotence)
			delta = s_gt['first'] - s_imu['first']
			if abs(delta) <= 1e7:
				print(f"  already aligned (delta={delta} ns). Skipping apply to avoid double-application.")
			else:
				print('  applying offset', OFFSETS[seq])
				apply_offset_gt(gt_p, OFFSETS[seq])


if __name__ == '__main__':
	main()

	
