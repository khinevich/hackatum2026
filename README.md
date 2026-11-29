# HackaTUM 2026: R&S Challenge, Task 1

Estimate the **left camera pose for every frame** of `seq11`–`seq20` from stereo video, IMU and calibration.
Position and orientation are scored separately, 50% each.

| Data | Use |
|---|---|
| `seq01`–`seq10` (with `trajectory.txt`) | Develop and compare approaches against this reference |
| `seq11`–`seq20` | Final submission only |

## Setup

**1. Get the code**

```bash
git clone git@github.com:khinevich/hackatum2026.git
```

```bash
cd hackatum2026
```

**2. Add the data** (not in git, 6.9 GB). Download from
[LRZ Sync+Share](https://syncandshare.lrz.de/getlink/fiSGvSac9bbRFyxykjG1u7/) and unpack into `Data/`:

```
Data/seq01/  left.mp4  right.mp4  imu.csv  timestamps.csv  calibration.json  trajectory.txt
...
Data/seq20/  (same files, no trajectory.txt)
```

The task description and slides go in `.private/` (not in git).

**3. Python environment** (needs [uv](https://docs.astral.sh/uv/getting-started/installation/))

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r existing_work/requirements.txt -r bench/requirements.txt
```

**4. Tools** (only for the COLMAP and Basalt approaches)

```bash
brew install colmap
```

```bash
curl -LsSf https://gitlab.com/VladyslavUsenko/basalt/-/raw/master/scripts/install.sh | sh
```

**5. Check it works**

```bash
.venv/bin/python -m bench.eval.selftest
```

```bash
.venv/bin/python -m bench.run ew_saved_best --seqs 01-10
```

The first should end with `ALL OK`, the second should report about 1.82 mm / 0.173°.

## Current results

Mean error over `seq01`–`seq10`. Score: half position, half orientation, relative to the best in this
table, 1.0 = best ([details](bench/README.md#scoring)).

**Our approaches** (the bench builds them from the inputs, so they also run on `seq11`–`seq20`):

| Approach | Method | What it is | Position (mm) | Orientation (°) | Score | Without seq10 (mm / °) | seq10 (mm) |
|---|---|---|---|---|---|---|---|
| **`combo_consensus` (63)** | consensus | **Best so far.** `combo_guarded` with orientation from `ew_consensus`. Position identical to `combo_guarded` by construction; orientation measured on a full rerun | **1.801** | **0.1675** | **1.000** | **1.309 / 0.1439** | 6.23 |
| `combo_best_v2` (32) | combine | Position: average of `ew_full_wide` and IMU-smoothed `colmap_sfm`; orientation: `ew_window` | 1.801 | 0.1725 | 0.986 | 1.309 / 0.1502 | 6.23 |
| `combo_guarded` (59) | combine | `combo_best_v2` plus an outlier guard: Basalt referees and drops a method on frames where it is a gross outlier (seq11) | 1.801 | 0.1725 | 0.986 | 1.309 / 0.1502 | 6.23 |
| `combo_best` (31) | combine | The same with orientation from `ew_full_wide` | 1.801 | 0.1731 | 0.984 | 1.309 / 0.1517 | 6.23 |
| `combo_avgpos_ew_ori` (29) | combine | Position: average of `ew_full` and `colmap_sfm`; orientation: `ew_full` | 1.803 | 0.1745 | 0.979 | 1.311 / 0.1532 | 6.23 |
| `smooth_best_imu` (24) | smooth | `combo_avgpos_ew_ori` smoothed with the IMU | 1.801 | 0.1748 | 0.979 | 1.309 / 0.1535 | 6.23 |
| `ew_consensus` (62) | consensus | The stereo pipeline's consensus, rebuilt from the inputs: its window stage + its multiview and global-map refinements ([how we recovered it](methods/consensus/README.md)) | 1.828 | 0.1675 | 0.993 | 1.307 / 0.1439 | 6.52 |
| `ew_window` (8) | existing work | Their pipeline up to the window stage, before their IMU step | 1.846 | 0.1725 | 0.973 | 1.334 / 0.1502 | 6.46 |
| `ew_full_wide` (7) | existing work | Their full pipeline with the camera/IMU offset searched over ±60 ms instead of ±15 ms | 1.840 | 0.1731 | 0.973 | 1.329 / 0.1517 | 6.44 |
| `avg_ew_sfm` (28) | combine | Average of `ew_full` and `colmap_sfm` | 1.803 | 0.1775 | 0.971 | 1.311 / 0.1532 | 6.23 |
| `ew_full` (6) | existing work | Their full pipeline, rerun unchanged | 1.841 | 0.1745 | 0.969 | 1.330 / 0.1532 | 6.44 |
| `ew_graph` (5) | existing work | Their pipeline up to the pose graph | 2.148 | 0.1735 | 0.902 | 1.571 / 0.1535 | 7.34 |
| `smooth_colmap_imu` (22) | smooth | `colmap_sfm` smoothed with accelerometer and gyro | 1.947 | 0.1938 | 0.895 | 1.354 / 0.1526 | 7.29 |
| `smooth_best_line_shake` (25) | smooth | Shaky frames dropped and straight-line smoothing (worse) | 1.816 | 0.2200 | 0.877 | 1.323 / 0.1926 | 6.26 |
| `colmap_sfm` (15) | colmap | COLMAP from scratch | 1.957 | 0.2036 | 0.871 | 1.363 / 0.1630 | 7.30 |
| `smooth_basalt_imu` (23) | smooth | `basalt_vio_dense` smoothed with the IMU | 4.082 | 0.3753 | 0.444 | 2.451 / 0.3142 | 18.8 |
| `basalt_vio_dense` (10) | basalt | Basalt stereo + IMU | 4.207 | 0.3932 | 0.427 | 2.494 / 0.3282 | 19.6 |
| `basalt_vo` (9) | basalt | Basalt stereo only; loses track on `seq10` | 190.7 | 2.198 | 0.043 | 3.180 / 0.2521 | 1878 |
| `static` (1) | baseline | Camera never moves (floor) | 144.0 | 8.131 | 0.017 | 120.2 / 7.697 | 359 |

**Reference only:** result files the existing work saved. We score them but cannot rebuild them, so they
are not in the ranking above.

| Approach | What it is | Position (mm) | Orientation (°) | seq10 (mm) |
|---|---|---|---|---|
| `ew_saved_consensus` (4) | Their window stage merged with two other reconstructions (`trajectory_consensus.py`). Inputs recovered and rebuilt as `ew_consensus` (62), which also runs on seq11–20. Without seq10: 1.302 mm / 0.1445° | 1.807 | 0.1684 | 6.35 |
| `ew_saved_best` (3) | What they picked as their best (`timing/window_from_fine/acceleration`); `ew_full` reruns it | 1.816 | 0.1728 | 6.18 |
| `ew_saved_graph` (2) | Their backup submission, `seq01`–`seq20` | 4.114 | 0.2403 | 23.8 |

The number after each name is its fixed id; commands accept it instead of the name. How the best is
built, its results per recording and its run time: [methods/combine/README.md](methods/combine/README.md#the-best-approach-combo_best_v2-32).
How each method works: [methods/README.md](methods/README.md). Approaches that did not help are in
`methods/*/archived.json`, each with the reason.

**Where the remaining error is**

- **Most of it is shared by every method.** The existing work and COLMAP disagree with each other by only
  0.4–1.0 mm (seq01–09) but are 0.9–1.8 mm from the reference, with error directions correlated at
  +0.9. So better versions of these methods, loop closure or averaging cannot remove it; it comes from the
  reference, the calibration or timing.
- Scale is off by up to ±1% per recording, the same in every method. Removing it would give 1.65 mm. The
  accelerometer is too noisy to measure it (3–10% spread).
- The reference itself is noisy: its frame-to-frame jitter (0.4–1.6 mm) and its tilt against gravity are
  larger than ours, and the IMU does not confirm them ([details](methods/smooth/README.md)).
- `seq10` is about a third of the total error. It comes in drift episodes between fast camera swings (up
  to 70°/s), not in single bad frames.
- Tried without gain: loop closure and denser frames in COLMAP, removing shaky frames, straight-line
  smoothing, a constant time shift, gyro and gravity corrections, weighting methods by IMU agreement.

## seq11–seq20 (the scored set)

Every approach ran on all ten recordings except 3, 4 and 17 (saved files that exist only for
`seq01`–`seq10`). All result files pass `bench.check`. There is no reference, so the existing work (7)
and COLMAP (15) are compared with each other; on `seq01`–`seq09` they disagree by 0.4–1.0 mm, on
`seq10` by 6 mm.

| Recording | Existing work vs COLMAP (mm / °) | Note |
|---|---|---|
| seq11 | 1.67 / 0.051 | COLMAP goes off for frames 300–349 (10 mm); Basalt and the accelerometer side with the existing work. `combo_guarded` (59) drops COLMAP there |
| seq12 | 0.69 / 0.088 | |
| seq13 | 0.55 / 0.071 | Needs a −33 ms camera/IMU offset; the original ±15 ms search would stop at −15 (fixed in 7) |
| seq14 | 0.41 / 0.053 | |
| seq15 | 0.76 / 0.096 | |
| seq16 | 0.53 / 0.055 | |
| seq17 | 0.57 / 0.101 | |
| seq18 | 0.70 / 0.058 | |
| seq19 | 6.92 / 0.308 | Like `seq10`: covers 1.06 m, 5 fast swings up to 58°/s. Expect the largest error here |
| seq20 | 0.38 / 0.053 | |

**Submission:** `combo_guarded` (59), packaged as
[`submission/submission_task1_hackfleischTUM.zip`](submission/submission_task1_hackfleischTUM.zip):
`seq11.txt` … `seq20.txt`, no subfolders, one pose per frame with the timestamps copied from each
`timestamps.csv`. It differs from `combo_best_v2` (32) only on seq11 (0.79 mm on average) and seq19
(0.09 mm); both score the same on `seq01`–`seq10`.

**Submission v2 (candidate):** `submission_v2` (65), packaged as
[`submission/v2/submission_task1_hackfleischTUM.zip`](submission/v2/submission_task1_hackfleischTUM.zip)
(same file name, ready to upload). Positions are byte-identical to the submission above; orientation comes
from `ew_consensus` (62), which lowered the orientation error from 0.1725° to 0.1675° on `seq01`–`seq10`
in a full rerun. Passes `bench.check`. Details: [methods/consensus/README.md](methods/consensus/README.md).

## Repository layout

```
bench/          shared code: run approaches, check files, score, shake analysis (bench/README.md)
methods/        one folder per method: code, approaches, README (methods/README.md)
  _template/    copy this to add your own method
existing_work/  our AI-assisted stereo pipeline and its hypothesis runs, left unchanged
Data/           recordings (not in git)
outputs/        results per approach (not in git)
```

## Adding your approach

Copy `methods/_template/` to `methods/<your_method>/`. Then drop your result files into
`results/<approach>/seqNN.txt`, give the bench a command that writes them, or write a Python kind
([guide](methods/README.md#add-your-own-method)). Check and score:

```bash
.venv/bin/python -m bench.check methods/<your_method>/results/<approach>
```

```bash
.venv/bin/python -m bench.run --method <your_method> combo_best_v2 --seqs 01-10
```

Each file has one line per frame, with the timestamps from `timestamps.csv`: `timestamp_ms tx ty tz qx qy qz qw`
(metres, unit quaternion, left-camera pose). Methods never read `trajectory.txt`.
