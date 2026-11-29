# Existing work

Our stereo pipeline (in `existing_work/`), built with AI coding agents as a series of hypothesis runs, run unchanged by the bench. It is still the most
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
| `imu` | `submillimeter_timing.py` | Uses the gyro for orientation and the accelerometer to smooth position; the best result of the hypothesis runs |

Scale comes from the 5 cm stereo baseline. The IMU is used only at the end.

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `ew_full_wide` (7) | `ew_full` with the camera/IMU offset searched over ±60 ms (fixes `seq03`, `seq13`) | 1.840 | 0.1731 |
| `ew_full` (6) | Rerun, all stages up to `imu` (slow: tens of minutes per recording) | 1.841 | 0.1745 |
| `ew_window` (8) | Rerun up to `window`, before its IMU step. Orientation is better without the IMU step (0.1502° vs 0.1517° on seq01–09) | 1.846 | 0.1725 |
| `ew_graph` (5) | Rerun, up to `graph` (minutes per recording) | 2.148 | 0.1735 |
| `ew_saved_best` (3) | The saved full-pipeline files, `seq01`–`seq10` only | 1.816 | 0.1728 |
| `ew_saved_consensus` (4) | The saved consensus files, `seq01`–`seq10` only. Made by `trajectory_consensus.py`; its inputs were recovered and it is rebuilt as `ew_consensus` (62) in `methods/consensus/` | 1.807 | 0.1684 |
| `ew_saved_graph` (2) | The saved backup submission, `seq01`–`seq20` | 4.114 | 0.2403 |

The rerun matches the saved results within 0.03 mm. Most of the difference is `seq10`.

The three `ew_saved_*` approaches only import files; the main README lists them as reference, outside the
ranking.

## Known limits

- Its gyro step searches the camera/IMU time offset only within ±15 ms (hard-coded in
  `gyro_fusion.py`); `seq03` needs −31 ms and `seq13` about −33 ms. `ew_full_wide` fixes this without
  editing the files: `wide_offset.py` replaces that one function in memory with a ±60 ms search and
  runs the script. On `seq03` orientation improves from 0.2753° to 0.2617°; other recordings are
  unchanged. Option `"gyro_search_ms"` reruns only the last stage (about a second per recording).
- The bench caches each stage under `bench/work/runs/_existing_work_<options>/`, shared by every approach
  with the same stage options.
