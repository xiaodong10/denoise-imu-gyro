Convert TUM-VI .bag files to CSV
=================================

This small helper converts TUM-VI ROS bag files in `data/TUM` into CSV files containing:

- IMU raw data (timestamp, ax, ay, az, gx, gy, gz)
- Ground-truth poses (timestamp, tx, ty, tz, qx, qy, qz, qw)

Script: `tools/convert_tumvi_bag.py`

Dependencies
------------
- Python 3.8+
- Either `rosbag` Python API (provided by a ROS installation) or `bagpy` (pip install bagpy)
- If using `bagpy` the script will also try to use `pandas` to read exported CSVs (pip install pandas)

Usage
-----
Run from repository root:

    python tools/convert_tumvi_bag.py --input data/TUM --output databackup

By default it will create outputs under the output folder following the pattern:

    <output>/<dataset-name>/mav0/imu0/data.csv
    <output>/<dataset-name>/groundtruth.csv

If you have ROS installed and prefer using the native `rosbag` Python API, run the script inside that environment.

Notes
-----
- The converter attempts to discover IMU and ground truth topics heuristically. For custom bag topics you may need to edit the script to point to the correct topic names.
- The project repository already contains several processed files under `databackup/`; the script follows a similar structure when writing outputs.
