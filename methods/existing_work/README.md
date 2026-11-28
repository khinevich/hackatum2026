# Existing work

The pipeline our friends built (in `existing_work/`), run unchanged by the bench. It is still the most
accurate single method we have.

## How it works

Seven stages, each refining the previous one. The bench caches every stage, so a later stage reuses the
earlier ones.

| Stage | Script | What it does |
|---|---|---|
| `retrack` | `stereo_retrack.py` | Visual odometry: corners in the left image, matched along the same row in the right image for depth, tracked into the next frame, pose from 3D–2D matches (PnP) |
| `fused` | `bidirectional.py` | Runs the odometry forwards and backwards in time and averages the two, which cancels part of the drift |
| `graph` | `pose_graph.py` | Picks keyframes, matches them with SIFT also across longer gaps, and solves one pose graph so the whole path agrees |
| `coarse` | `direct_stereo_window.py` | Photometric refinement: moves keyframes (every 12th frame) until the image brightness matches between views, not just keypoints |
| `fine` | `direct_stereo_window.py` | The same with keyframes every 4th frame |
| `window` | `window_bundle.py` | Refines every frame against its 1–3 neighbours |
| `imu` | `submillimeter_timing.py` | Uses the gyro for orientation and the accelerometer to smooth position; their best result |

Scale comes from the 5 cm stereo baseline. The IMU is used only at the end.

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `ew_full` | Rerun, all stages up to `imu` (slow: tens of minutes per recording) | 1.841 | 0.1745 |
| `ew_graph` | Rerun, up to `graph` (minutes per recording) | 2.148 | 0.1735 |
| `ew_saved_best` | Their saved full-pipeline files, `seq01`–`seq10` only | 1.816 | 0.1728 |
| `ew_saved_consensus` | Their saved consensus files, `seq01`–`seq10` only. Made by `trajectory_consensus.py` from the fine stage plus other reconstructions; which ones was not recorded, so it cannot be rebuilt | 1.807 | 0.1684 |
| `ew_saved_graph` | Their saved backup submission, `seq01`–`seq20` | 4.114 | 0.2403 |

The rerun matches their saved results within 0.03 mm. Most of the difference is `seq10`.

The three `ew_saved_*` approaches only import files; the main README lists them as reference, outside the
ranking.

## Known limits

- Their gyro step searches the camera/IMU time offset only within ±15 ms; `seq03` needs about −30 ms.
  Fixing that changed orientation by less than 0.003° (see `methods/gyro/`).
- Slow drift is most of the remaining error (see the main README).
