"""Gyroscope helpers that need no reference trajectory.

Convention for time offsets: imu_time = frame_time + offset_ms.
The existing work searched only +-15 ms; seq03 and seq13 need about -31..-33 ms, so we search wider.
"""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation, Slerp

from .geometry import split


def gyro_in_camera(rec):
    """Angular rate (rad/s) expressed in the left-camera frame, with IMU times in ms."""
    imu = rec.imu
    return imu["t_ms"], rec.R_cam_imu.apply(imu["gyro"])


def _visual_rates(track):
    t, _, R = split(track)
    dt = np.diff(t) / 1000.0
    return t, (R[:-1].inv() * R[1:]).as_rotvec() / dt[:, None]


def estimate_time_offset(track, rec, search_ms=(-60, 60), step_ms=0.5):
    """Offset (ms) and constant gyro bias (rad/s, camera frame) that best match a trajectory's
    frame-to-frame rotations. Any trajectory works: it only needs plausible relative rotations."""
    t, visual = _visual_rates(track)
    imu_t, rate = gyro_in_camera(rec)
    cum = cumulative_trapezoid(rate, imu_t / 1000.0, axis=0, initial=0)
    margin = max(abs(search_ms[0]), abs(search_ms[1])) + 5
    inside = (t[:-1] - margin >= imu_t[0]) & (t[1:] + margin <= imu_t[-1])

    def residual(offset):
        integral = np.column_stack([np.interp(t + offset, imu_t, c) for c in cum.T])
        gyro_rate = np.diff(integral, axis=0) / (np.diff(t)[:, None] / 1000.0)
        diff = (visual - gyro_rate)[inside]
        bias = np.median(diff, axis=0)
        return float(np.median(np.linalg.norm(diff - bias, axis=1))), -bias

    grid = np.arange(search_ms[0], search_ms[1] + 1e-9, 1.0)
    coarse = [residual(o)[0] for o in grid]
    best = grid[int(np.argmin(coarse))]
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, step_ms)
    scores = [residual(o) for o in fine]
    k = int(np.argmin([s[0] for s in scores]))
    return {"offset_ms": float(fine[k]), "gyro_bias": scores[k][1],
            "residual_deg_s": float(np.degrees(scores[k][0])),
            "residual_at_zero_deg_s": float(np.degrees(residual(0.0)[0]))}


def integrate_gyro(rec, times_ms, offset_ms=0.0, bias=np.zeros(3), start=Rotation.identity()):
    """Camera orientations at frame times from the gyro alone (body-frame integration)."""
    imu_t, rate = gyro_in_camera(rec)
    rate = rate - bias
    q_times = np.asarray(times_ms) + offset_ms
    grid = np.union1d(q_times, imu_t[(imu_t > q_times[0]) & (imu_t < q_times[-1])])
    w = np.column_stack([np.interp(grid, imu_t, r) for r in rate.T])
    steps = Rotation.from_rotvec(0.5 * (w[:-1] + w[1:]) * (np.diff(grid)[:, None] / 1000.0))
    mats = np.empty((len(grid), 3, 3))
    mats[0] = np.eye(3)
    sm = steps.as_matrix()
    for i in range(len(sm)):
        mats[i + 1] = mats[i] @ sm[i]
    rel = Rotation.from_matrix(mats[np.searchsorted(grid, q_times)])
    return start * rel


def per_frame_mean(sample_t, x, times_ms):
    """Mean of a 1-D signal over each frame interval [t_(i-1), t_i]; the first frame uses the first interval."""
    c = cumulative_trapezoid(np.asarray(x, float), sample_t, initial=0)
    v = np.diff(np.interp(times_ms, sample_t, c)) / np.diff(times_ms)
    return np.r_[v[0], v]


def shake(rec, times_ms, offset_ms=0.0, cutoff_s=0.15):
    """Per-frame motion from the IMU alone: angular speed (deg/s), gyro jitter (deg/s: the part of the
    rotation rate faster than about 1/(2*pi*cutoff_s) Hz, i.e. shaking) and accelerometer jitter (m/s^2)."""
    from scipy.ndimage import gaussian_filter1d
    imu = rec.imu
    s = imu["t_ms"] - offset_ms                               # IMU samples on the frame clock
    sigma = cutoff_s * 1000.0 / np.median(np.diff(s))
    w = rec.R_cam_imu.apply(imu["gyro"])
    acc = imu["acc"]
    return {"speed_deg_s": per_frame_mean(s, np.degrees(np.linalg.norm(w, axis=1)), times_ms),
            "gyro_jitter_deg_s": per_frame_mean(
                s, np.degrees(np.linalg.norm(w - gaussian_filter1d(w, sigma, axis=0), axis=1)), times_ms),
            "accel_jitter": per_frame_mean(
                s, np.linalg.norm(acc - gaussian_filter1d(acc, sigma, axis=0), axis=1), times_ms)}


def diff2(t):
    """Velocity-difference operator for uneven frame times, scaled to metres per frame step."""
    h = np.diff(t)
    h1, h2, hm = h[:-1], h[1:], h.mean()
    n = len(t)
    rows = np.repeat(np.arange(n - 2), 3)
    cols = (np.arange(n - 2)[:, None] + np.arange(3)).ravel()
    vals = (np.column_stack([1 / h1, -(1 / h1 + 1 / h2), 1 / h2]) * hm).ravel()
    return sp.csr_matrix((vals, (rows, cols)), shape=(n - 2, n)), hm


def accel_targets(rec, t_ms, R, offset_ms, p):
    """Second differences of camera position predicted by the accelerometer (one row per inner frame),
    plus which rows the IMU covers. Gravity and accelerometer bias are fitted to the seed's own motion."""
    imu = rec.imu
    s = imu["t_ms"] - offset_ms
    inside = (s >= t_ms[0]) & (s <= t_ms[-1])
    s, f, gyro = s[inside] / 1000.0, imu["acc"][inside], imu["gyro"][inside]
    t = t_ms / 1000.0
    R_wi = Slerp(t, R)(s) * rec.R_cam_imu                      # world <- IMU
    r = rec.T_imu_cam[:3, 3]                                  # camera origin in the IMU frame
    alpha = np.gradient(gyro, s, axis=0)
    lever = np.cross(alpha, r) + np.cross(gyro, np.cross(gyro, r))
    D, hm = diff2(t)
    h = np.diff(t)

    def kernel_integral(a):                                    # sum over the triangle kernel of each inner frame
        A = cumulative_trapezoid(a, s, axis=0, initial=0)
        B = cumulative_trapezoid(a * s[:, None], s, axis=0, initial=0)
        Ai = np.column_stack([np.interp(t, s, c) for c in A.T])
        Bi = np.column_stack([np.interp(t, s, c) for c in B.T])
        left = ((Bi[1:-1] - Bi[:-2]) - t[:-2, None] * (Ai[1:-1] - Ai[:-2])) / h[:-1, None]
        right = (t[2:, None] * (Ai[2:] - Ai[1:-1]) - (Bi[2:] - Bi[1:-1])) / h[1:, None]
        return (left + right) * hm

    base = kernel_integral(R_wi.apply(f + lever))              # without gravity and bias
    k = ((h[:-1] + h[1:]) / 2 * hm)[:, None]                  # kernel integral of a constant
    R_mid = Rotation.from_quat(Slerp(t, R)(t[1:-1]).as_quat()) * rec.R_cam_imu
    vis = D @ p
    # vis ~ base + k*g - R_mid(k*b): fit g (world) and b (IMU frame) by least squares
    M = np.zeros((3 * len(k), 6))
    Rm = R_mid.as_matrix()
    for a in range(3):
        M[a::3, a] = k[:, 0]
        M[a::3, 3:] = -k * Rm[:, a, :]
    sol, *_ = np.linalg.lstsq(M, (vis - base).ravel(), rcond=None)
    g, b = sol[:3], sol[3:]
    target = base + k * g - k * R_mid.apply(b)
    covered = (t[:-2] >= s[0]) & (t[2:] <= s[-1])
    return target, covered.astype(float), D, {"gravity_m_s2": float(np.linalg.norm(g)), "accel_bias": b.tolist()}
