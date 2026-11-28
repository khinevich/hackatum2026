"""Estimate a camera-to-world trajectory from rectified stereo video."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01))
MAX_POINTS = 800


def intrinsics(camera):
    return np.array([[camera["fx"], 0, camera["cx"]],
                     [0, camera["fy"], camera["cy"]],
                     [0, 0, 1]], dtype=np.float64)


def optical_flow(first, second, points):
    """Forward-backward KLT with image-boundary and consistency checks."""
    pts = np.ascontiguousarray(points.reshape(-1, 1, 2), dtype=np.float32)
    new, forward, _ = cv2.calcOpticalFlowPyrLK(first, second, pts, None, **LK)
    back, backward, _ = cv2.calcOpticalFlowPyrLK(second, first, new, None, **LK)
    new = new.reshape(-1, 2)
    valid = (forward.ravel() > 0) & (backward.ravel() > 0)
    valid &= np.linalg.norm(back.reshape(-1, 2) - points, axis=1) < 0.75
    height, width = second.shape
    valid &= ((new[:, 0] >= 5) & (new[:, 0] < width - 5)
              & (new[:, 1] >= 5) & (new[:, 1] < height - 5))
    return new, valid


def add_landmarks(left, right, pixels, world, rotation, position, kl, kr, baseline):
    """Triangulate new corners in cells with spare capacity, then fix them in world space."""
    height, width = left.shape
    mask = np.full(left.shape, 255, np.uint8)
    for x, y in np.rint(pixels).astype(int):
        cv2.circle(mask, (x, y), 8, 0, -1)
    candidates = []
    columns, rows = 8, 5
    for row in range(rows):
        y0, y1 = height * row // rows, height * (row + 1) // rows
        for col in range(columns):
            x0, x1 = width * col // columns, width * (col + 1) // columns
            n = np.count_nonzero((pixels[:, 0] >= x0) & (pixels[:, 0] < x1)
                                 & (pixels[:, 1] >= y0) & (pixels[:, 1] < y1))
            capacity = MAX_POINTS // (columns * rows) - n
            if capacity <= 0:
                continue
            corners = cv2.goodFeaturesToTrack(
                left[y0:y1, x0:x1], capacity, 0.012, 8, mask=mask[y0:y1, x0:x1])
            if corners is not None:
                candidates.append(corners.reshape(-1, 2) + np.float32([x0, y0]))
    if not candidates:
        return pixels, world
    p = np.vstack(candidates)
    p = cv2.cornerSubPix(left, p.reshape(-1, 1, 2), (3, 3), (-1, -1), LK["criteria"]).reshape(-1, 2)
    q, valid = optical_flow(left, right, p)
    xl = (p[:, 0] - kl[0, 2]) / kl[0, 0]
    yl = (p[:, 1] - kl[1, 2]) / kl[1, 1]
    xr = (q[:, 0] - kr[0, 2]) / kr[0, 0]
    yr = (q[:, 1] - kr[1, 2]) / kr[1, 1]
    parallax = xl - xr
    valid &= (np.abs(yl - yr) * kl[1, 1] < 0.8) & (parallax * kl[0, 0] > 2.0)
    depth = baseline / parallax[valid]
    local = np.column_stack((xl[valid] * depth, yl[valid] * depth, depth))
    return np.vstack((pixels, p[valid])), np.vstack((world, local @ rotation.T + position))


def localize(previous, current, pixels, world, k):
    if len(pixels) < 8:
        return None
    now, valid = optical_flow(previous, current, pixels)
    now, world = now[valid], world[valid]
    if len(now) < 8:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world, now, k, None, iterationsCount=150, reprojectionError=1.8,
        confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inliers is None or len(inliers) < max(8, len(now) // 5):
        return None
    idx = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(world[idx], now[idx], k, None, rvec, tvec)
    camera_from_world = cv2.Rodrigues(rvec)[0]
    positive = ((world[idx] @ camera_from_world[2]) + tvec[2, 0]) > 0
    if np.count_nonzero(positive) < 0.95 * len(idx):
        return None
    idx = idx[positive]
    rotation = camera_from_world.T
    return now[idx], world[idx], rotation, -rotation @ tvec.ravel()


def stereo_frames(directory, calibration, count, *, reverse=False):
    """Decode grayscale stereo pairs in order; backward reading buffers one chunk."""
    channels = [cv2.VideoCapture(str(directory / name)) for name in ("left.mp4", "right.mp4")]
    try:
        if not all(cap.isOpened() for cap in channels):
            raise OSError("Could not open both input videos")
        blocks = [(0, count)]
        if reverse:
            blocks = [(max(0, stop - 64), stop) for stop in range(count, 0, -64)]
        for start, stop in blocks:
            if reverse and not all(c.set(cv2.CAP_PROP_POS_FRAMES, start) for c in channels):
                raise OSError(f"Cannot seek stereo videos to frame {start}")
            block = []
            for index in range(start, stop):
                pair = []
                for channel, camera in zip(channels, ("left", "right")):
                    ok, bgr = channel.read()
                    if not ok:
                        raise ValueError(f"{camera} video ended before frame {index}")
                    spec = calibration[camera]
                    if bgr.shape[:2] != (spec["height"], spec["width"]):
                        raise ValueError(f"{camera} video size differs from calibration")
                    pair.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                if reverse:
                    block.append(pair)
                else:
                    yield pair
            if stop == count and any(c.read()[0] for c in channels):
                raise ValueError("Video has more frames than timestamps.csv")
            if reverse:
                yield from reversed(block)
    finally:
        for channel in channels:
            channel.release()


def estimate(directory, *, reverse=False, landmark_builder=add_landmarks):
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8-sig"))
    kl, kr = intrinsics(calibration["left"]), intrinsics(calibration["right"])
    baseline = float(calibration["baseline_m"])
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid stereo baseline")
    with (directory / "timestamps.csv").open(encoding="utf-8-sig", newline="") as source:
        timestamps = [row["timestamp_ms"] for row in csv.DictReader(source)]
    times = np.asarray(timestamps, dtype=np.float64)
    if len(times) == 0 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Expected finite strictly increasing timestamps")

    empty_pixels = np.empty((0, 2), dtype=np.float32)
    empty_world = np.empty((0, 3), dtype=np.float64)
    pixels, world = empty_pixels, empty_world
    rotation, position = np.eye(3), np.zeros(3)
    previous_left = previous_right = None
    last_added = -10
    poses, support, retried = [], [], []
    frame_numbers = range(len(times) - 1, -1, -1) if reverse else range(len(times))
    stream = stereo_frames(directory, calibration, len(times), reverse=reverse)
    try:
        for i, (frame, (left, right)) in enumerate(zip(frame_numbers, stream, strict=True)):
            if i:
                result = localize(previous_left, left, pixels, world, kl)
                if result is None:
                    retried.append(frame)
                    p, xyz = landmark_builder(previous_left, previous_right, empty_pixels, empty_world,
                                              rotation, position, kl, kr, baseline)
                    result = localize(previous_left, left, p, xyz, kl)
                if result is None:
                    raise RuntimeError(f"Tracking lost at frame {frame}, timestamp {timestamps[frame]} ms")
                pixels, world, rotation, position = result
                support.append(len(pixels))
            poses.append(np.r_[position, Rotation.from_matrix(rotation).as_quat()])
            if (len(pixels) < 120 or (i - last_added >= 8 and len(pixels) < MAX_POINTS * 0.8)):
                pixels, world = landmark_builder(left, right, pixels, world, rotation, position,
                                                 kl, kr, baseline)
                last_added = i
            previous_left, previous_right = left, right
    finally:
        stream.close()
    poses = np.asarray(poses)
    if reverse:
        poses = poses[::-1]
    if not np.isfinite(poses).all():
        raise ValueError("Non-finite trajectory")
    summary = dict(frames=len(poses), retries=retried,
                   min_pnp_inliers=min(support) if support else None,
                   median_pnp_inliers=float(np.median(support)) if support else None)
    return timestamps, poses, summary


def write_trajectory(output, timestamps, poses):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=output.parent, mode="w", encoding="ascii",
                             newline="\n", delete=False)
    try:
        with tmp:
            for timestamp, pose in zip(timestamps, poses, strict=True):
                tmp.write(timestamp + " " + " ".join(f"{v:.9f}" for v in pose) + "\n")
        os.replace(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted recording directory")
    parser.add_argument("output", type=Path, help="output trajectory .txt")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    timestamps, poses, summary = estimate(args.directory)
    write_trajectory(args.output, timestamps, poses)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
