"""Optional: Python kinds for this method (way 3). Delete this file's example if you use only ways 1 or 2.

A kind gets the recording and returns one pose per frame as an (N, 8) array:
  timestamp_ms tx ty tz qx qy qz qw   at rec.times_ms
Available: rec.times_ms, rec.imu, rec.calibration, rec.K, rec.baseline, rec.T_cam_imu,
rec.input_dir() (the five input files), rec.export_frames() (PNG frames, shared and cached),
ctx.get(other_approach, rec) (another approach's result), ctx.run_cmd([...]), ctx.workdir(name, seq).
Never read trajectory.txt.
"""

from bench.base import kind, placeholder


@kind("my_method")
def my_method(cfg, rec, ctx):
    return placeholder(rec)          # replace with your estimate
