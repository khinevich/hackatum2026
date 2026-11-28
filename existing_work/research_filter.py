"""A sensor-pose postprocessor that the controller can evaluate without executing generated code."""

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate import read_trajectory


def filter_poses(seed, output, spec):
    window, degree = spec["window"], spec["degree"]
    if type(window) != int or not 3 <= window <= 31 or window % 2 == 0:
        raise ValueError("window must be odd and between 3 and 31")
    if type(degree) != int or not 0 <= degree < min(window, 5):
        raise ValueError("degree must be between 0 and 4 and below window")
    wp, wr = spec["position_weight"], spec["angle_weight"]
    if not all(isinstance(w, (float, int)) and 0 <= w <= 1 for w in (wp, wr)):
        raise ValueError("weights must be between 0 and 1")
    poses = read_trajectory(seed)
    t, p = poses[:, 0], poses[:, 1:4]
    rotations = Rotation.from_quat(poses[:, 4:])
    result = poses.copy()
    for i in range(len(poses)):
        start = max(0, min(i - window // 2, len(t) - window))
        group = slice(start, start + window)
        dt = t[group] - t[i]
        basis = np.polynomial.polynomial.polyvander(dt / max(abs(dt)), degree)
        weights = np.linalg.pinv(basis)[0]
        result[i, 1:4] += wp * (weights @ p[group] - p[i])
        tangent = (rotations[i].inv() * rotations[group]).as_rotvec()
        correction = Rotation.from_rotvec(wr * (weights @ tangent))
        result[i, 4:] = (rotations[i] * correction).as_quat()
    np.savetxt(output, result, fmt="%.12f")
