"""Run one of the existing work's scripts with a wider camera/IMU time-offset search, without editing it.

  python wide_offset.py <search_ms> <script.py> [script args...]      (cwd = existing_work/)

The existing work searches the offset only within +-15 ms (gyro_fusion.fit_timing_and_bias); seq03 and
seq13 need about -30 ms. This replaces that one function in memory with the same logic over
+-search_ms, then runs the script unchanged.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

search_ms = float(sys.argv[1])
script = sys.argv[2]
sys.path.insert(0, str(Path.cwd()))
import gyro_fusion  # noqa: E402  (the existing work's module)


def fit_timing_and_bias(frame_time, visual, imu_time, rate):
    """Same as gyro_fusion.fit_timing_and_bias, searching +-search_ms instead of +-15 ms."""
    margin = search_ms / 1000
    duration = np.diff(frame_time)
    visual_rate = (visual[:-1].inv() * visual[1:]).as_rotvec() / duration[:, None]
    cumulative = cumulative_trapezoid(rate, imu_time, axis=0, initial=0)
    within = (frame_time[:-1] - margin >= imu_time[0]) & (frame_time[1:] + margin <= imu_time[-1])
    if within.sum() < 20:
        raise ValueError("Too few overlapping frames to compare gyroscope and visual rates")

    def residual(offset):
        integral = np.column_stack([np.interp(frame_time + offset, imu_time, axis) for axis in cumulative.T])
        difference = (np.diff(integral, axis=0) / duration[:, None] - visual_rate)[within]
        bias = np.median(difference, axis=0)
        return np.median(np.linalg.norm(difference - bias, axis=1)), bias

    nominal, nominal_bias = residual(0.)
    best_score, best_bias, best_offset = nominal, nominal_bias, 0.
    for offset in np.arange(-search_ms, search_ms + 1) / 1000:
        score, bias = residual(offset)
        if score < best_score:
            best_score, best_bias, best_offset = score, bias, offset
    if best_score >= .98 * nominal:
        return 0., nominal_bias
    return float(best_offset), best_bias


gyro_fusion.fit_timing_and_bias = fit_timing_and_bias
sys.argv = [script, *sys.argv[3:]]
runpy.run_path(script, run_name="__main__")
