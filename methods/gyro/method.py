"""Gyro + vision orientation (our own complementary filter, sensor-only).

Keeps the seed's positions. Orientation = gyro integration (smooth, precise short-term) corrected by a
low-pass of (seed orientation x gyro^-1), which removes gyro drift with the seed's long-term accuracy.
Differs from existing_work/gyro_fusion.py in the time-offset search (+-60 ms instead of +-15 ms) and in
being a separate, configurable step that can follow any seed (existing work, Basalt, COLMAP).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from bench.common.geometry import make_trajectory, resample, split
from bench.common.imu import estimate_time_offset, integrate_gyro
from bench.base import kind


def lowpass_rotations(times_ms, rotations, sigma_s):
    """Gaussian smoothing of a rotation sequence in local tangent spaces."""
    t = np.asarray(times_ms) / 1000.0
    out = np.empty((len(t), 4))
    for i, c in enumerate(t):
        lo, hi = np.searchsorted(t, c - 3 * sigma_s), np.searchsorted(t, c + 3 * sigma_s, side="right")
        w = np.exp(-0.5 * ((t[lo:hi] - c) / sigma_s) ** 2)
        d = (rotations[i].inv() * rotations[lo:hi]).as_rotvec()
        out[i] = (rotations[i] * Rotation.from_rotvec(np.average(d, axis=0, weights=w))).as_quat()
    return Rotation.from_quat(out)


@kind("gyro_orientation")
def gyro_orientation(cfg, rec, ctx):
    """cfg: {"seed": approach, "sigma_s": 0.5, "search_ms": [-60, 60], "offset_ms": optional fixed}"""
    seed = resample(ctx.get(cfg["seed"], rec), rec.times_ms)
    if ctx.dry_run:
        ctx.log("  would fit gyro time offset/bias to the seed and blend orientations")
        return seed
    t, p, R_seed = split(seed)
    fit = estimate_time_offset(seed, rec, tuple(cfg.get("search_ms", (-60, 60))))
    offset = cfg.get("offset_ms", fit["offset_ms"])
    ctx.log(f"  gyro offset {offset:+.1f} ms, residual {fit['residual_deg_s']:.3f} deg/s "
            f"(at 0 ms: {fit['residual_at_zero_deg_s']:.3f})")
    R_gyro = integrate_gyro(rec, t, offset, fit["gyro_bias"], start=R_seed[0])
    correction = lowpass_rotations(t, R_seed * R_gyro.inv(), float(cfg.get("sigma_s", 0.5)))
    meta = ctx.workdir(cfg["_name"], rec.name) / "gyro_fit.txt"
    meta.write_text(f"offset_ms {offset}\nbias_rad_s {fit['gyro_bias'].tolist()}\n"
                    f"residual_deg_s {fit['residual_deg_s']}\n")
    return make_trajectory(t, p, correction * R_gyro)
