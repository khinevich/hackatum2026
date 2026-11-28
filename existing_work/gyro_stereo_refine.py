"""Fit stereo landmarks and camera centers with independently measured rotations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial.transform import Rotation

from bundle import observe, read_keyframes, schur_step, supported_views
from estimate import intrinsics, write_trajectory
from evaluate import read_trajectory
from gyro_fusion import fit_timing_and_bias, integrate


def gyro_attitude(directory, calibration, time, visual):
    imu = np.genfromtxt(directory / 'imu.csv', names=True, delimiter=',', encoding='utf-8-sig')
    transform = np.asarray(calibration['imu_to_left_camera']['matrix_4x4_rowmajor']).reshape(4, 4)
    if calibration['imu_units']['angular_velocity'] != 'deg/s':
        raise ValueError('Expected angular velocities in deg/s')
    imu_time = imu['timestamp_ms'] / 1000
    rates = np.deg2rad(np.column_stack([imu[k] for k in ('gx', 'gy', 'gz')])) @ transform[:3, :3].T
    offset, bias = fit_timing_and_bias(time, visual, imu_time, rates)
    attitude = integrate(time + offset, imu_time, rates - bias)
    return (visual * attitude.inv()).mean() * attitude, {
        'offset_ms': offset * 1000, 'bias_deg_s': np.rad2deg(bias).tolist()}


def fit_centers(centers, rotation, xyz, cams, points, obs, stereo, kl, kr, baseline):
    # One camera center is fixed. A stereo observation adds the right horizontal pixel.
    n_pose = 3 * (len(centers) - 1)
    rows = np.arange(len(cams) * 3).reshape(-1, 3, 1)
    row = np.broadcast_to(rows, (len(cams), 3, 3)).ravel()
    def columns(blocks):
        return np.broadcast_to((3 * blocks[:, None] + np.arange(3))[:, None, :],
                               (len(cams), 3, 3)).ravel()
    cols = np.r_[columns(cams), columns(len(centers) + points)]
    row = np.tile(row, 2)
    nvar = 3 * (len(centers) + len(xyz))
    axes = rotation[cams].transpose(0, 2, 1)
    for _ in range(10):
        local = np.einsum('nij,nj->ni', axes, xyz[points] - centers[cams])
        x, y = local[:, 0], local[:, 1]
        z = np.maximum(local[:, 2], .03)
        pred = np.column_stack((kl[0, 0]*x/z + kl[0, 2], kl[1, 1]*y/z + kl[1, 2],
                                kr[0, 0]*(x-baseline)/z + kr[0, 2]))
        err = pred - obs
        err[~stereo, 2] = 0.
        jac = np.zeros((len(cams), 3, 3))
        jac[:, 0, 0], jac[:, 1, 1], jac[:, 2, 0] = kl[0, 0]/z, kl[1, 1]/z, kr[0, 0]/z
        jac[:, :, 2] = -np.column_stack((kl[0, 0]*x, kl[1, 1]*y, kr[0, 0]*(x-baseline)))/z[:, None]**2
        jac[~stereo, 2] = 0.
        weights = 1 / np.sqrt(1 + (err*err).sum(axis=1)/2.25)
        jac = (jac @ axes) * weights[:, None, None]
        mat = coo_matrix((np.r_[-jac.ravel(), jac.ravel()], (row, cols)),
                         shape=(len(cams)*3, nvar)).tocsr()[:, 3:]
        mat.eliminate_zeros()
        lhs = (mat.T @ mat).tocsc()
        rhs = -mat.T @ (weights[:, None] * err).ravel()
        delta = schur_step(lhs + diags(1e-6 * np.maximum(lhs.diagonal(), 1.)), rhs, n_pose)
        centers[1:] += delta[:n_pose].reshape(-1, 3)
        xyz += delta[n_pose:].reshape(-1, 3)
        if np.max(np.abs(delta[:n_pose])) < 1e-5:
            break
    return centers


def run(directory, initial, output, modes):
    data = read_trajectory(initial)
    stamps = (directory / 'timestamps.csv').read_text(encoding='utf-8-sig').splitlines()[1:]
    if not np.array_equal(np.asarray(stamps, float), data[:, 0]):
        raise ValueError('Initial poses and video timestamps must agree')
    time = data[:, 0] / 1000
    cal = json.loads((directory / 'calibration.json').read_text(encoding='utf-8-sig'))
    kl, kr = intrinsics(cal['left']), intrinsics(cal['right'])
    keys = np.unique(np.r_[np.arange(0, len(time), 8), len(time)-1])
    left, right = read_keyframes(directory, set(keys), len(time), cal)
    vis = Rotation.from_quat(data[:, 4:])
    xyz, cams, points, obs, stereo = observe(left, right, vis[keys].as_matrix(),
                                              data[keys, 1:4], kl, kr, cal['baseline_m'])
    good, keep = supported_views(len(keys), len(xyz), cams, points, stereo)
    if len(good) < 2:
        raise ValueError('Too few connected keyframes with stereo tracks')
    unique_points, points = np.unique(points[keep], return_inverse=True)
    xyz, cams, obs, stereo = xyz[unique_points], np.searchsorted(good, cams[keep]), obs[keep], stereo[keep]
    keys = keys[good]
    report = {'keyframes': len(keys), 'observations': len(obs), 'landmarks': len(xyz)}
    for mode in modes:
        if mode == 'visual':
            attitude = vis
        else:
            attitude, report['gyro'] = gyro_attitude(directory, cal, time, vis)
        centers = fit_centers(data[keys, 1:4].copy(), attitude[keys].as_matrix(), xyz.copy(), cams,
                              points, obs, stereo, kl, kr, cal['baseline_m'])
        correction = centers - data[keys, 1:4]
        pos = data[:, 1:4] + np.column_stack([np.interp(time, time[keys], c) for c in correction.T])
        write_trajectory(output / mode / (directory.name + '.txt'), stamps, np.c_[pos, attitude.as_quat()])
    print(directory.name, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'initial', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--rotations', nargs='+', choices=['visual', 'gyro'], default=['visual', 'gyro'])
    args = parser.parse_args()
    cv2.setRNGSeed(0)
    cv2.setNumThreads(2)
    run(args.directory, args.initial, args.output, args.rotations)
