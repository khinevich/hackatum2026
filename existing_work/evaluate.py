"""Evaluate camera-to-world poses after a single position-based rigid alignment."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read_trajectory(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 8 or len(data) < 3 or not np.isfinite(data).all():
        raise ValueError(f'{path}: expected at least three finite eight-column poses')
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f'{path}: timestamps must increase')
    if not np.allclose(np.linalg.norm(data[:, 4:], axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError(f'{path}: expected unit quaternions in xyzw order')
    return data


def evaluate(estimated, reference):
    if not np.array_equal(estimated[:, 0], reference[:, 0]):
        raise ValueError('Estimated and reference timestamps must match exactly in order and count')
    pos, target = estimated[:, 1:4], reference[:, 1:4]
    src_centered = pos - pos.mean(axis=0)
    tgt_centered = target - target.mean(axis=0)
    covariance = src_centered.T @ tgt_centered
    if np.linalg.matrix_rank(covariance) < 2:
        raise ValueError('Degenerate trajectory: rotation cannot be determined from positions')
    u, _, vt = np.linalg.svd(covariance)
    correction = np.diag([1., 1., np.sign(np.linalg.det(vt.T @ u.T))])
    alignment = Rotation.from_matrix(vt.T @ correction @ u.T)
    aligned = alignment.apply(src_centered) + target.mean(axis=0)
    delta = Rotation.from_quat(reference[:, 4:]).inv() * alignment * Rotation.from_quat(estimated[:, 4:])
    return np.linalg.norm(aligned - target, axis=1), np.degrees(delta.magnitude())


def summarize(errors):
    return {'rmse': float(np.sqrt(np.mean(errors**2))), 'median': float(np.median(errors)),
            'p95': float(np.percentile(errors, 95)), 'max': float(errors.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('estimate', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--errors', type=Path, help='optional per-frame CSV for plotting')
    args = parser.parse_args()
    estimated, reference = map(read_trajectory, (args.estimate, args.reference))
    position, angle = evaluate(estimated, reference)
    if args.errors:
        np.savetxt(args.errors, np.column_stack([reference[:, 0], position, angle]),
                   header='timestamp_ms,position_m,orientation_deg', comments='',
                   delimiter=',', fmt=['%.3f', '%.9f', '%.9f'])
    print(json.dumps({'frames': len(position), 'position_m': summarize(position),
                      'orientation_deg': summarize(angle)}, indent=2))


if __name__ == '__main__':
    main()
