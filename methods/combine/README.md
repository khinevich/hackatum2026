# Combinations

Approaches built from other approaches. The scorer aligns position and orientation separately, so each
can come from a different method.

## Kinds

| Kind | What it does | Settings |
|---|---|---|
| `combine` | Position from one approach, orientation from another | `position`, `orientation` |
| `average` | Aligns members to the first one and averages them | `members`, `weights` |
| `consensus` | Frame-by-frame vote: drops a member on frames where it disagrees with the median, averages the rest. Needs 3+ members to drop anything. A member with weight 0 is a referee: it helps find the median but never enters the average | `members`, `weights`, `k`, `floor_mm`, `floor_deg` |
| `despike` | Replaces single-frame jumps by interpolating the neighbours | `seed`, `k` |
| `imu_weighted` | Averages members frame by frame, each weighted by how well its motion agrees with the IMU over ±`sigma_frames` | `members`, `sigma_frames`, `power` |

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `combo_best_v2` (32) | Position: `avg_ewwide_sfmsmooth`. Orientation: `ew_window`. **Best so far** | 1.801 | 0.1725 |
| `combo_guarded` (59) | `combo_best_v2` with the outlier guard `guard_ew_sfm` (58) on the position average | 1.801 | 0.1725 |
| `guard_ew_sfm` (58) | Average of `ew_full_wide` and `smooth_colmap_imu`; Basalt (weight 0) only referees: a member is dropped on frames where it is more than 12× its usual distance from the median (at least 2 mm) | 1.801 | 0.1745 |
| `combo_best` (31) | The same with orientation from `ew_full_wide` | 1.801 | 0.1731 |
| `avg_ewwide_sfmsmooth` (30) | Average of `ew_full_wide` and `smooth_colmap_imu` (COLMAP smoothed with the IMU) | 1.801 | 0.1745 |
| `combo_avgpos_ew_ori` (29) | Position: `avg_ew_sfm`. Orientation: `ew_full` | 1.803 | 0.1745 |
| `avg_ew_sfm` (28) | Average of `ew_full` and `colmap_sfm` | 1.803 | 0.1775 |

## The best approach: `combo_best_v2` (32)

### How it is built

```
combo_best_v2 (32)            combine: position from 30, orientation from 8
├─ avg_ewwide_sfmsmooth (30)  average: aligns 22 to 7, then 50/50 per frame
│  ├─ ew_full_wide (7)        existing work, all 7 stages, camera/IMU offset searched over ±60 ms
│  └─ smooth_colmap_imu (22)  smoother with accelerometer + gyro prior
│     └─ colmap_sfm (15)      COLMAP from scratch, every 3rd frame, rig fixed to the baseline
└─ ew_window (8)              existing work up to the window stage (before its IMU step)
```

- **Position:** two methods that work differently (photometric refinement vs SIFT bundle adjustment),
  averaged. Each beats the other on some recordings, so the average beats both: 1.840 and 1.947 mm
  become 1.801 mm.
- **Orientation:** the stereo pipeline's window stage. Its final IMU step makes orientation slightly worse
  (0.1731° vs 0.1725°), so it is taken from before that step.
- Everything uses only the five input files, so it runs the same way on `seq11`–`seq20`.

### Results (seq01–seq10)

| Recording | Position (mm) | Orientation (°) | Max position error (mm) | Best-fit scale |
|---|---|---|---|---|
| seq01 | 1.476 | 0.1544 | 5.71 | 0.9981 |
| seq02 | 1.517 | 0.1074 | 3.54 | 0.9900 |
| seq03 | 0.875 | 0.2628 | 5.81 | 0.9971 |
| seq04 | 1.325 | 0.2359 | 3.54 | 0.9985 |
| seq05 | 1.126 | 0.0866 | 2.62 | 0.9988 |
| seq06 | 1.167 | 0.0795 | 2.80 | 0.9939 |
| seq07 | 1.058 | 0.0974 | 2.77 | 1.0059 |
| seq08 | 1.455 | 0.1678 | 5.97 | 0.9999 |
| seq09 | 1.779 | 0.1597 | 4.00 | 1.0089 |
| seq10 | 6.228 | 0.3732 | 15.35 | 1.0036 |
| **Mean** | **1.801** | **0.1725** | | |
| Mean without seq10 | 1.309 | 0.1502 | | |

Compared with its parts: `ew_full_wide` (7) 1.840 mm / 0.1731°, `colmap_sfm` (15) 1.957 mm / 0.2036°,
and the pipeline's saved best (3) 1.816 mm / 0.1728°.

### Why it runs in seconds

`combo_best_v2` itself only does arithmetic: it aligns two trajectories and averages them (milliseconds).
Its inputs were already computed and cached in `outputs/`, so running it again reads files. From scratch,
one recording needs:

| Step | Time per recording |
|---|---|
| Existing work, all stages (7, 8 share them) | about 1.5–3 min |
| Wider offset search (7, last stage only) | about 1 s |
| COLMAP from scratch (15) | about 2.5–5 min |
| Smoother (22), average (30), combine (32) | about 1 s together |

So about 4–8 minutes per recording on a MacBook (M5), and the existing work and COLMAP can run in parallel.

### The outlier guard (58, 59)

On `seq11` COLMAP goes off by about 10 mm for frames 300–349, where the camera is nearly still. Basalt and
the accelerometer both side with the existing work there, so it is COLMAP. A plain average takes half of
such a glitch. The guard drops a member only on frames where it is far outside its usual agreement, with
Basalt as a referee that never enters the average. It was tuned on `seq01`–`seq10` to change nothing there
(1.8010 vs 1.8007 mm); a tighter guard (k = 3–10) cost up to 0.01 mm. On `seq11`–`seq20` it changes only
seq11 (0.79 mm on average) and seq19 (0.09 mm).

## What did not help (`archived.json`)

| Tried | Position (mm) | Orientation (°) | Why |
|---|---|---|---|
| Existing work position + Basalt orientation | 1.841 | 0.316–0.378 | Basalt orientation is much worse |
| Vote between `ew_full` and `colmap_sfm` | 1.811 | 0.1775 | With two members a vote is just an average |
| Vote or average adding the COLMAP global mapper | 1.833 | 0.184 | The two COLMAP variants share their errors and outvote the existing work |
| Vote with Basalt as a third opinion | 1.877 | 0.1875 | Basalt is too weak |
| Spike removal on `ew_full` | 1.841 | 0.1745 | Found no spikes |
| Averages with COLMAP + loop closure or denser frames | 1.808–1.821 | 0.1731–0.1760 | Worse than plain COLMAP SfM |
| IMU-weighted average of the existing work and COLMAP | 1.823–1.858 | 0.1745–0.1802 | seq10 got worse (6.24 → 6.44–6.78 mm): agreeing with the IMU over a fraction of a second does not tell which method drifts less |

A vote helps only with a third method whose errors are independent (ORB-SLAM3, DROID-SLAM, OpenVINS).
