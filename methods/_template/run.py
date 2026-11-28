"""Example program for the `external` kind. Replace the body with your method; keep the interface.

  python run.py --input <folder> --output <file>

<folder> holds left.mp4, right.mp4, imu.csv, timestamps.csv, calibration.json (never trajectory.txt).
<file> must get one line per frame of timestamps.csv:  timestamp_ms tx ty tz qx qy qz qw
(metres, unit quaternion, left-camera pose in any fixed world frame; the scorer aligns it).
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    times = np.loadtxt(args.input / "timestamps.csv", skiprows=1, ndmin=1)   # ms, one per frame
    # --- your method goes here: estimate one pose per frame ---
    positions = np.zeros((len(times), 3))
    quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (len(times), 1))               # qx qy qz qw
    # -----------------------------------------------------------
    with open(args.output, "w") as f:
        f.write("timestamp_ms tx ty tz qx qy qz qw\n")
        for t, p, q in zip(times, positions, quaternions):
            f.write(f"{t:.3f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


if __name__ == "__main__":
    main()
