# Smoother

Removes frame-to-frame jitter from another approach while keeping its path, and can drop unreliable
frames and fill them in.

## How it works

Every frame's pose is a measurement. The smoother looks for poses that stay close to the measurements
and follow a motion prior. It is one sparse least-squares solve per axis, so it takes about a second
per recording.

| Setting | Options | Meaning |
|---|---|---|
| `pos_prior` | `line`, `imu`, `none` | `line`: position changes smoothly, near-straight between good frames. `imu`: position follows the accelerometer (gravity, bias and the 3.5 cm IMU-to-camera lever arm handled) |
| `rot_prior` | `line`, `gyro`, `none` | `line`: rotation speed changes smoothly. `gyro`: rotation steps follow the gyro |
| `pos_lambda`, `rot_lambda` | number | How strongly the prior wins over the measurements |
| `weights` | `none`, `shake`, `spikes` | Frames to distrust: `shake` where the gyro shows strong shaking, `spikes` where the seed jumps but the IMU felt nothing |
| `k`, `low_weight` | number | Threshold (× median) and the weight distrusted frames get (0 = dropped, filled by the prior) |

## Results (seq01–seq10)

| Approach | What it is | Position (mm) | Orientation (°) | Before smoothing |
|---|---|---|---|---|
| `smooth_colmap_imu` (22) | `colmap_sfm` + IMU prior | 1.947 | 0.1938 | 1.957 / 0.2036 |
| `smooth_basalt_imu` (23) | `basalt_vio_dense` + IMU prior (strong) | 4.082 | 0.3753 | 4.207 / 0.3932 |
| `smooth_best_imu` (24) | `combo_avgpos_ew_ori` + IMU prior | 1.801 | 0.1748 | 1.803 / 0.1745 |
| `smooth_best_line_shake` (25) | `combo_avgpos_ew_ori`, shaky frames dropped, straight-line prior | 1.816 | 0.2200 | 1.803 / 0.1745 |

Used in `combine/`: `combo_best` averages `ew_full_wide` with `smooth_colmap_imu` (1.801 mm / 0.1731°,
our best; smoothing COLMAP gains 0.002 mm there).

## What we learned

- **Straight-line smoothing hurts,** most of all orientation (0.1745° → 0.22°). The shaking is real
  camera motion: the gyro measures it, and the reference contains it.
- **Dropping shaky frames does not help.** Our error on shaky frames is about the same as on the rest;
  leaving them out of the scoring would change 1.801 to 1.796 mm.
- **Our estimate is already smoother than the reference.** Frame-to-frame jitter: ours 0.13–0.42 mm,
  reference 0.36–1.62 mm, and almost all of the reference's jitter is not explained by the accelerometer
  (noise in the motion capture). No method can predict that part.
- **The IMU prior helps only seeds that did not use the IMU yet** (COLMAP, Basalt). The existing work's
  last stage already smooths with the accelerometer and gyro.
- **On seq10 the error comes in drift episodes between fast camera swings** (up to 70°/s), not in single
  bad frames. See `python -m bench.eval.shake <approach> --plot seq10`.
