"""Offline complementary filter for stereo orientation and a calibrated gyroscope."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from estimate import write_trajectory
from evaluate import read_trajectory


def fit_timing_and_bias(frame_time, visual, imu_time, rate):
    """Match frame-averaged gyroscope rates against body-frame visual increments."""
    duration = np.diff(frame_time)
    visual_rate = (visual[:-1].inv() * visual[1:]).as_rotvec() / duration[:, None]
    cumulative = cumulative_trapezoid(rate, imu_time, axis=0, initial=0)
    # Use the same, fully observed intervals for all candidate offsets.
    within = (frame_time[:-1] - .015 >= imu_time[0]) & (frame_time[1:] + .015 <= imu_time[-1])
    if within.sum() < 20:
        raise ValueError("Too few overlapping frames to compare gyroscope and visual rates")

    def residual(offset):
        integral = np.column_stack([np.interp(frame_time + offset, imu_time, axis)
                                    for axis in cumulative.T])
        difference = (np.diff(integral, axis=0) / duration[:, None] - visual_rate)[within]
        bias = np.median(difference, axis=0)
        error = np.linalg.norm(difference - bias, axis=1)
        return np.median(error), bias

    nominal, nominal_bias = residual(0.)
    best_score, best_bias, best_offset = nominal, nominal_bias, 0.
    for offset in np.arange(-15, 16) / 1000:
        score, bias = residual(offset)
        if score < best_score:
            best_score, best_bias, best_offset = score, bias, offset
    # Leave the hardware clock unchanged if the offset is unidentifiable.
    if best_score >= .98 * nominal:
        return 0., nominal_bias
    return float(best_offset), best_bias


def integrate(frame_time, imu_time, rate):
    """Integrate midpoint rates on the merged IMU and camera sample grid."""
    if frame_time[0] < imu_time[0] - .025 or frame_time[-1] > imu_time[-1] + .025:
        raise ValueError("The gyroscope does not cover the camera sequence")
    interior = imu_time[(imu_time > frame_time[0]) & (imu_time < frame_time[-1])]
    times = np.union1d(frame_time, interior)
    interpolated = np.column_stack([np.interp(times, imu_time, axis) for axis in rate.T])
    angles = np.diff(times)[:, None] * (interpolated[:-1] + interpolated[1:]) / 2
    steps = Rotation.from_rotvec(angles).as_matrix()
    matrix = np.empty((len(times), 3, 3))
    matrix[0] = np.eye(3)
    for i, step in enumerate(steps):
        matrix[i + 1] = matrix[i] @ step
    return Rotation.from_matrix(matrix[np.searchsorted(times, frame_time)])


def fuse(directory, visual_path):
    calibration = json.loads((directory / 'calibration.json').read_text(encoding='utf-8-sig'))
    if calibration['imu_units']['angular_velocity'] != 'deg/s':
        raise ValueError('Expected angular velocities in deg/s')
    extrinsic = np.array(calibration['imu_to_left_camera']['matrix_4x4_rowmajor']).reshape(4, 4)
    imu = np.genfromtxt(directory / 'imu.csv', names=True, delimiter=',', encoding='utf-8-sig')
    imu_time = imu['timestamp_ms'] / 1000
    omega = np.column_stack([imu[name] for name in ('gx', 'gy', 'gz')])
    if not np.isfinite(omega).all() or not np.isfinite(imu_time).all() or not (np.diff(imu_time) > 0).all():
        raise ValueError('Invalid gyroscope times or measurements')
    rate = np.deg2rad(omega) @ extrinsic[:3, :3].T
    track = read_trajectory(visual_path)
    with (directory / 'timestamps.csv').open(encoding='utf-8-sig', newline='') as f:
        stamps = [row['timestamp_ms'] for row in csv.DictReader(f)]
    if not np.array_equal(track[:, 0], np.asarray(stamps, dtype=float)):
        raise ValueError('Visual trajectory timestamps disagree with timestamps.csv')
    frame_time = track[:, 0] / 1000
    visual = Rotation.from_quat(track[:, 4:])
    offset, bias = fit_timing_and_bias(frame_time, visual, imu_time, rate)
    gyro = visual[0] * integrate(frame_time + offset, imu_time, rate - bias)

    # Gyro gives short-time orientation. Low-pass visual * gyro^-1 corrects drift.
    # Gaussian averaging in each local tangent space avoids quaternion sign flips.
    correction = visual * gyro.inv()
    smoothed_quat = np.empty((len(frame_time), 4))
    sigma = .5  # seconds
    for i, center in enumerate(frame_time):
        nearby = slice(np.searchsorted(frame_time, center - 3*sigma),
                       np.searchsorted(frame_time, center + 3*sigma, side='right'))
        weights = np.exp(-.5 * ((frame_time[nearby] - center) / sigma)**2)
        delta = (correction[i].inv() * correction[nearby]).as_rotvec()
        mean = Rotation.from_rotvec(np.average(delta, axis=0, weights=weights))
        smoothed_quat[i] = (correction[i] * mean * gyro[i]).as_quat()
    poses = np.column_stack([track[:, 1:4], smoothed_quat])
    return stamps, poses, {'gyro_clock_offset_ms': 1000 * offset,
                            'gyro_bias_camera_deg_s': np.rad2deg(bias).tolist()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('visual', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    stamps, poses, report = fuse(args.directory, args.visual)
    write_trajectory(args.output, stamps, poses)
    print(json.dumps(report))
