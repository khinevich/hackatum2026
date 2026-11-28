"""Trajectory files and pose math. A trajectory is an (N, 8) array:
timestamp_ms tx ty tz qx qy qz qw, left-camera pose in a world frame (camera-to-world)."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# ---------- files ----------

def read_trajectory(path):
    """Read our 8-column format. Tolerates one header line and comment lines."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if not parts or line.lstrip().startswith("#"):
            continue
        try:
            values = [float(x) for x in parts]
        except ValueError:
            continue                                   # header
        if len(values) != 8:
            raise ValueError(f"{path}: expected 8 values per line, got {len(values)}")
        rows.append(values)
    data = np.asarray(rows, float)
    if data.ndim != 2 or len(data) == 0 or not np.isfinite(data).all():
        raise ValueError(f"{path}: empty or non-finite trajectory")
    data[:, 4:] /= np.linalg.norm(data[:, 4:], axis=1, keepdims=True)
    return data


def write_trajectory(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data, float).copy()
    q = data[:, 4:] / np.linalg.norm(data[:, 4:], axis=1, keepdims=True)
    q *= np.where(q[:, 3:] < 0, -1, 1)                 # w >= 0, cosmetic only
    data[:, 4:] = q
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in data:
            f.write(f"{row[0]:.3f} " + " ".join(f"{v:.9f}" for v in row[1:]) + "\n")
    tmp.replace(path)


def make_trajectory(times_ms, positions, rotations):
    return np.column_stack([times_ms, positions, rotations.as_quat()])


def split(track):
    return track[:, 0], track[:, 1:4], Rotation.from_quat(track[:, 4:])


# ---------- conversions ----------

def matrix_to_pose(T):
    T = np.asarray(T, float)
    return Rotation.from_matrix(T[:3, :3]), T[:3, 3]


def compose_body_offset(track, R_body_cam, t_body_cam):
    """World pose of a sensor rigidly attached to the tracked body.
    track: body-to-world poses (e.g. IMU). Returns cam-to-world poses."""
    t, p, R = split(track)
    return make_trajectory(t, p + R.apply(t_body_cam), R * R_body_cam)


# ---------- resampling ----------

def resample(track, times_ms, mode="interp"):
    """Poses at the requested times. Inside: linear position + slerp.
    Outside the covered range the nearest pose is held (carry forward/backward)."""
    t, p, R = split(track)
    order = np.argsort(t)
    t, p, R = t[order], p[order], R[order]
    keep = np.r_[True, np.diff(t) > 0]
    t, p, R = t[keep], p[keep], R[keep]
    q = np.clip(times_ms, t[0], t[-1])
    if len(t) == 1:
        return make_trajectory(times_ms, np.repeat(p, len(q), 0), Rotation.from_quat(np.repeat(R.as_quat(), len(q), 0)))
    pos = np.column_stack([np.interp(q, t, p[:, k]) for k in range(3)])
    rot = Slerp(t, R)(q)
    return make_trajectory(times_ms, pos, rot)


def interpolate_with_seed(key_times, key_track, seed):
    """Spread corrections found at keyframes over all frames while keeping the seed's
    frame-to-frame motion. key_track: refined poses at key_times; seed: full trajectory."""
    t_all, p_all, R_all = split(seed)
    seed_keys = resample(seed, key_times)
    _, pk, Rk = split(key_track)
    _, ps, Rs = split(seed_keys)
    delta_R = Rk * Rs.inv()                                 # world correction at each key
    delta_t = pk - delta_R.apply(ps)
    if len(key_times) == 1:
        dR = Rotation.from_quat(np.repeat(delta_R.as_quat(), len(t_all), 0))
        dt = np.repeat(delta_t, len(t_all), 0)
    else:
        q = np.clip(t_all, key_times[0], key_times[-1])
        dR = Slerp(key_times, delta_R)(q)
        dt = np.column_stack([np.interp(q, key_times, delta_t[:, k]) for k in range(3)])
    return make_trajectory(t_all, dR.apply(p_all) + dt, dR * R_all)


# ---------- alignment ----------

def kabsch(src, dst):
    """Rotation R and translation t (no scale, no reflection) minimizing |R src + t - dst|^2."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, md - R @ ms


def rotation_mean(rotations):
    """Chordal L2 mean of rotations (largest eigenvector of sum q q^T)."""
    q = rotations.as_quat()
    w, v = np.linalg.eigh(q.T @ q)
    return Rotation.from_quat(v[:, -1])


def fit_world_rotation(est_R, ref_R):
    """Constant world rotation A minimizing sum dist(A * est, ref) (chordal)."""
    return rotation_mean(ref_R * est_R.inv())
