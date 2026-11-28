# Test bench

One command builds an approach on chosen recordings and scores it against the reference with the
organizer's rules. Approaches can be single tools (Basalt, COLMAP, the existing work's pipeline) or
combinations of them.

Development uses `seq01`–`seq10` only. `seq11`–`seq20` are refused unless `--allow-hidden` is passed
for the final run.

## Setup (once)

| What | How | Needed for |
|---|---|---|
| Python packages | `uv pip install --python .venv/bin/python -r bench/requirements.txt` | everything |
| Basalt | `curl -LsSf https://gitlab.com/VladyslavUsenko/basalt/-/raw/master/scripts/install.sh \| sh` (macOS 26 arm64 release, installs to `~/.local/bin`) | `basalt_*` |
| COLMAP | `brew install colmap` | `colmap_*` |

The `basalt/` and `colmap/` folders are source checkouts, not builds. Building them from source also
works (CMake + vcpkg) but takes much longer. Point the bench at a custom build with `BASALT_BIN` (folder
with `basalt_vio`) or `COLMAP_BIN` (the `colmap` executable).

Check the evaluator first:

```bash
.venv/bin/python -m bench.eval.selftest
```

## Daily use

```bash
.venv/bin/python -m bench.run --list
```

```bash
.venv/bin/python -m bench.run ew_saved_best gyro_saved_best --seqs 01-10
```

```bash
.venv/bin/python -m bench.run basalt_vio colmap_ba_ew --seqs 10 --dry-run
```

```bash
.venv/bin/python -m bench.eval.evaluate --all
```

```bash
.venv/bin/python -m bench.eval.evaluate --pairwise ew_full basalt_vio colmap_ba_ew
```

```bash
.venv/bin/python -m bench.eval.evaluate ew_full basalt_vio --plot seq10
```

- Results: `outputs/<approach>/seqNN.txt`, each with a `.json` holding its config.
- Scores: `outputs/results.csv` (every metric per recording) and `outputs/report.md` (tables).
- Tool files (frames, EuRoC export, COLMAP databases, logs): `bench/work/`.
- Results are cached by config. Change a setting by adding a new approach to `approaches.json`, so old
  numbers stay reproducible. `--force` recomputes.

## Approaches

| Kind | What it does | Main settings |
|---|---|---|
| `static` | Camera never moves; the floor | – |
| `saved` | Imports trajectories already computed by the existing work | `path` |
| `existing_work` | Reruns `existing_work/*.py` unchanged, stage by stage (cached) | `stage`: retrack, fused, graph, coarse, fine, window, imu |
| `basalt` | Basalt stereo VO or stereo+IMU VIO | `use_imu`, `offset_from`, `noise`, `config` overrides |
| `colmap_sfm` | COLMAP structure-from-motion from scratch, stereo rig fixed to the baseline | `stride`, `overlap`, `mapper` |
| `colmap_ba` | COLMAP rig bundle adjustment starting from another approach's poses | `seed`, `stride`, `overlap`, `revisit_m`, `revisit_deg` |
| `gyro_orientation` | Keeps a seed's positions; orientation from the gyro, drift-corrected by the seed | `seed`, `sigma_s` |
| `combine` | Position from one approach, orientation from another | `position`, `orientation` |
| `average` | Aligns several approaches and averages them | `members`, `weights` |
| `consensus` | Frame-by-frame vote: drops a member on frames where it disagrees with the median, averages the rest (needs 3+ members to reject anything) | `members`, `weights`, `k`, `floor_mm`, `floor_deg` |
| `despike` | Replaces single-frame jumps in one approach by interpolating its neighbours | `seed`, `k` |

`combine` is valid because the scorer aligns position and orientation separately.

### Ready-made entries in `approaches.json`

| Group | Approaches | Needs |
|---|---|---|
| Baselines | `static`, `ew_saved_graph`, `ew_saved_best`, `ew_saved_consensus` | Python only, seconds |
| Existing work rerun | `ew_graph`, `ew_full` | Python only, minutes to tens of minutes per recording |
| Basalt | `basalt_vo`, `basalt_vio`, `basalt_vio_nooffset` | Basalt |
| COLMAP | `colmap_sfm`, `colmap_sfm_global`, `colmap_ba_ew`, `colmap_ba_basalt`, `colmap_ba_saved` | COLMAP |
| Orientation | `gyro_saved_best`, `gyro_ew_full`, `gyro_basalt_vio` | Python only |
| Combinations | `combo_ew_pos_basalt_ori`, `combo_colmap_pos_gyro_ori`, `avg_ew_basalt_colmap` | their inputs |

`ew_saved_best`, `ew_saved_consensus` and `colmap_ba_saved` exist only for `seq01`–`seq10`: they are
for comparison, not for the submission.

## How the adapters work

**Shared frame export:** both videos are decoded once to grayscale PNGs in `bench/work/frames/<seq>/`.

**Basalt:** writes an EuRoC folder (image lists + IMU in rad/s, gyro first), a pinhole calibration
from `calibration.json` (IMU→camera transform inverted, right camera at the 5 cm baseline) and a config
based on `basalt/data/euroc_config.json`. Basalt ignores its own camera time-offset setting, so the
adapter shifts image timestamps by the measured image/IMU offset (`offset_from`: a number of ms, or an
approach whose rotations are matched against the gyro). Basalt reports IMU poses; the adapter converts
them to left-camera poses. The IMU noise values are guesses to tune.

**COLMAP:** links every `stride`-th stereo pair into `images/left|right/`, fixes the calibrated pinhole
intrinsics and declares a stereo rig with the known baseline, which keeps the result metric.
`colmap_sfm` matches neighbouring frames and runs `mapper` or `global_mapper`. `colmap_ba` picks frame
pairs from the seed (neighbours plus returns to the same view), triangulates with the seed poses and
runs rig bundle adjustment. Frames between keyframes follow the seed's motion.

**Existing work:** each stage is the original script run in `existing_work/` on a folder that contains
only the five allowed input files.

**Gyro orientation:** our own filter. It searches the image/IMU offset over ±60 ms (the existing work
used ±15 ms, too narrow for `seq03` and `seq13`).

## Scoring

`bench/eval/metrics.py` is the only code that reads `trajectory.txt`. Per recording: match timestamps
within 1 ms and carry the last pose forward; fit one rigid transform to positions (no scale) and,
separately, one rotation to orientations; average the per-frame errors. The overall value is the plain
average over recordings. The exact orientation fit is not published; we use the closed-form chordal
mean.

The report adds a jury-style score among the listed approaches (`0.5·min(1, best/own)` per axis) and
diagnostics: best-fit scale, relative errors over 1, 12 and 60 frames, and orientation scored the
existing work's way.

## Adding an approach

1. Add an entry to `approaches.json`, or a new kind in `bench/methods/` decorated with `@kind("name")`.
2. A kind gets the recording (`rec.times_ms`, `rec.imu`, `rec.calibration`, `rec.input_dir()`,
   `rec.export_frames()`) and returns one pose per frame as `timestamp_ms tx ty tz qx qy qz qw`.
3. Never read `trajectory.txt` in a method.
