"""Fuse two independent stereo odometry passes from opposite ends of a recording."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from estimate import add_landmarks, estimate, write_trajectory
from evaluate import read_trajectory


def fuse(forward, backward):
    """Place the backward map in the forward frame, then average synchronized poses."""
    rf = Rotation.from_quat(forward[:, 3:])
    rb = Rotation.from_quat(backward[:, 3:])
    align = (rf * rb.inv()).mean()
    center_f = forward[:, :3].mean(axis=0)
    center_b = backward[:, :3].mean(axis=0)
    backward_positions = align.apply(backward[:, :3] - center_b) + center_f
    positions = (forward[:, :3] + backward_positions) * .5
    relative = rf.inv() * align * rb
    rotations = rf * Rotation.from_rotvec(.5 * relative.as_rotvec())
    # Express the result in its first camera frame, as with the forward-only method.
    origin = rotations[0].inv()
    return np.column_stack((origin.apply(positions - positions[0]), (origin * rotations).as_quat()))


def recover(directory, forward_path, output, *, landmark_builder=add_landmarks):
    forward = read_trajectory(forward_path)
    cv2.setRNGSeed(0)
    timestamps, backward, tracking = estimate(directory, reverse=True, landmark_builder=landmark_builder)
    if not np.array_equal(np.array(timestamps, dtype=float), forward[:, 0]):
        raise ValueError("Forward trajectory timestamps differ from recording")
    poses = fuse(forward[:, 1:], backward)
    write_trajectory(output, timestamps, poses)
    return tracking


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted recording")
    parser.add_argument("forward", type=Path, help="forward baseline trajectory for this recording")
    parser.add_argument("output", type=Path, help="destination for the fused trajectory")
    parser.add_argument("--stereo", choices=["lk", "row"], default="lk",
                        help="Stereo matcher for the backward pass; use the same matcher as forward")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    builder = add_landmarks
    if args.stereo == "row":
        from stereo_retrack import triangulate
        builder = triangulate
    print(json.dumps(recover(args.directory, args.forward, args.output, landmark_builder=builder)))
