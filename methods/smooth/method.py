"""Trajectory smoother: removes frame-to-frame jitter from a seed approach while keeping its path.

Every frame's pose is treated as a measurement. The smoother looks for poses that stay close to the
measurements and follow a motion prior, in one sparse least-squares solve per axis:

  prior "line"   motion changes smoothly: penalizes position acceleration and changes of rotation speed.
                 Where frames are dropped it draws a near-straight line between the good ones.
  prior "imu"    motion follows the IMU: position acceleration from the accelerometer (gravity, bias and
                 the IMU-to-camera lever arm handled), rotation steps from the gyro. Where frames are
                 dropped it fills in the motion the IMU measured.

Frames can be marked unreliable; they get `low_weight` and the prior fills them:
  weights "none"     every frame counts the same
  weights "shake"    frames where the gyro shows strong shaking (jitter > k x median)
  weights "spikes"   frames where the seed disagrees with the IMU by > k x median (a jump the IMU did not feel)

The IMU is used only through rec.imu; the reference is never read.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from bench.base import kind
from bench.common.geometry import make_trajectory, resample, split
from bench.common.imu import accel_targets, diff2 as _diff2, estimate_time_offset, integrate_gyro, shake


def _diff1(n):
    return (sp.eye(n, k=1) - sp.eye(n)).tocsr()[:-1]


def _solve(w, z, lam, D, target=None, row_w=None):
    """argmin_x  sum_i w_i |x_i - z_i|^2 + lam * sum_r row_w_r |(D x)_r - target_r|^2, per column."""
    row_w = np.ones(D.shape[0]) if row_w is None else row_w
    Dw = sp.diags(row_w) @ D
    A = (sp.diags(np.maximum(w, 1e-6)) + lam * (D.T @ Dw)).tocsc()
    rhs = np.maximum(w, 1e-6)[:, None] * z
    if target is not None:
        rhs = rhs + lam * (Dw.T @ target)
    return np.column_stack([spsolve(A, rhs[:, j]) for j in range(z.shape[1])])


def _low(score, k):
    return score > k * np.median(score)


@kind("smooth")
def smooth(cfg, rec, ctx):
    """cfg: {"seed": approach, "pos_prior": "line"|"imu"|"none", "rot_prior": "line"|"gyro"|"none",
             "pos_lambda": 3, "rot_lambda": 3, "weights": "none"|"shake"|"spikes", "k": 3, "low_weight": 0.0}"""
    seed = resample(ctx.get(cfg["seed"], rec), rec.times_ms)
    if ctx.dry_run:
        ctx.log("  would smooth the seed")
        return seed
    t, p, R = split(seed)
    n = len(t)
    pos_mode, rot_mode = cfg.get("pos_prior", "line"), cfg.get("rot_prior", "line")
    weights, k, low = cfg.get("weights", "none"), float(cfg.get("k", 3)), float(cfg.get("low_weight", 0.0))
    need_imu = pos_mode == "imu" or rot_mode == "gyro" or weights in ("shake", "spikes")
    fit = estimate_time_offset(seed, rec) if need_imu else {"offset_ms": 0.0, "gyro_bias": np.zeros(3)}
    offset = fit["offset_ms"]

    # rotation steps: seed vs gyro
    V = R[:-1].inv() * R[1:]
    G = None
    if rot_mode == "gyro" or weights == "spikes":
        Q = integrate_gyro(rec, t, offset, fit["gyro_bias"])
        G = Q[:-1].inv() * Q[1:]
    acc = accel_targets(rec, t, R, offset, p) if (pos_mode == "imu" or weights == "spikes") else None

    w_pos, w_rot = np.ones(n), np.ones(n)
    if weights == "shake":
        bad = _low(shake(rec, t, offset)["gyro_jitter_deg_s"], k)
        w_pos[bad], w_rot[bad] = low, low
    elif weights == "spikes":
        target, covered, D, _ = acc
        res = np.linalg.norm(D @ p - target, axis=1)
        bad_p = np.zeros(n, bool)
        bad_p[1:-1] = _low(res, k) & (covered > 0)
        e = np.linalg.norm((G.inv() * V).as_rotvec(), axis=1)
        bad_r = np.zeros(n, bool)
        jump = _low(e, k)
        bad_r[:-1] |= jump
        bad_r[1:] |= jump
        w_pos[bad_p], w_rot[bad_r] = low, low
    else:
        bad = np.zeros(n, bool)
    if weights == "spikes":
        ctx.log(f"  low weight: {int((w_pos < 1).sum())} position, {int((w_rot < 1).sum())} rotation frames")
    elif weights == "shake":
        ctx.log(f"  low weight: {int(bad.sum())} shaky frames")

    # position
    lam_p = float(cfg.get("pos_lambda", 3))
    if pos_mode == "line":
        D, _ = _diff2(t)
        p_new = _solve(w_pos, p, lam_p, D)
    elif pos_mode == "imu":
        target, covered, D, info = acc
        p_new = _solve(w_pos, p, lam_p, D, target, covered)
        ctx.log(f"  fitted gravity {info['gravity_m_s2']:.3f} m/s^2")
    else:
        p_new = p

    # rotation: corrections delta_i (body frame), R_new = R * exp(delta)
    lam_r = float(cfg.get("rot_lambda", 3))
    R_new = R
    for _ in range(2):                                         # two Gauss-Newton passes
        V = R_new[:-1].inv() * R_new[1:]
        if rot_mode == "gyro":
            e = (G.inv() * V).as_rotvec()                      # seed step minus gyro step
            delta = _solve(w_rot, np.zeros((n, 3)), lam_r, _diff1(n), -e)
        elif rot_mode == "line":
            u = V.as_rotvec()
            c = u[1:] - u[:-1]                                 # change of rotation speed
            D, _ = _diff2(t)
            delta = _solve(w_rot, np.zeros((n, 3)), lam_r, D, -c)
        else:
            break
        R_new = R_new * Rotation.from_rotvec(delta)
    return make_trajectory(t, p_new, R_new)
