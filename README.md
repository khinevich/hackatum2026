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

| Approach | Method | What it is | Position (mm) | Orientation (°) | Score | seq10 (mm) |
|---|---|---|---|---|---|---|
| **`combo_avgpos_ew_ori`** | combine | **Best so far.** Position: average of `ew_full` and `colmap_sfm`; orientation: `ew_full` | **1.803** | 0.1745 | **0.997** | 6.23 |
| `avg_ew_sfm` | combine | Average of `ew_full` and `colmap_sfm` | 1.803 | 0.1775 | 0.989 | 6.23 |
| `ew_full` | existing work | Their full pipeline, rerun by the bench | 1.841 | 0.1745 | 0.987 | 6.44 |
| `ew_graph` | existing work | Their pipeline up to the pose graph | 2.148 | **0.1735** | 0.920 | 7.34 |
| `colmap_sfm` | colmap | COLMAP from scratch | 1.957 | 0.2036 | 0.887 | 7.30 |
| `basalt_vio_dense` | basalt | Basalt stereo + IMU | 4.207 | 0.3932 | 0.435 | 19.6 |
| `basalt_vo` | basalt | Basalt stereo only; loses track on `seq10` | 190.7 | 2.198 | 0.044 | 1878 |
| `static` | baseline | Camera never moves (floor) | 144.0 | 8.131 | 0.017 | 359 |

**Reference only:** result files the existing work saved. We score them but cannot rebuild them, so they
are not in the ranking above.

| Approach | What it is | Position (mm) | Orientation (°) | seq10 (mm) |
|---|---|---|---|---|
| `ew_saved_consensus` | Their fine stage merged with other reconstructions (`trajectory_consensus.py`); inputs not recorded; `seq01`–`seq10` only | 1.807 | 0.1684 | 6.35 |
| `ew_saved_best` | What they picked as their best (`timing/window_from_fine/acceleration`); `ew_full` reruns it | 1.816 | 0.1728 | 6.18 |
| `ew_saved_graph` | Their backup submission, `seq01`–`seq20` | 4.114 | 0.2403 | 23.8 |

How each method works: [methods/README.md](methods/README.md). Approaches that did not help are in
`methods/*/archived.json`, each with the reason.

**Where the remaining error is**

- About 60% of the position error is slow drift: aligned in 2-second windows, it drops from 1.80 to 0.70 mm.
- Scale is off by up to ±1% per recording. Removing it would give 1.65 mm.
- `seq10` is about a third of the total error.
- A vote between methods needs a third method with independent errors (ORB-SLAM3, DROID-SLAM, OpenVINS).

## Repository layout

```
bench/          shared code: run approaches, check files, score (bench/README.md)
methods/        one folder per method: code, approaches, README (methods/README.md)
  _template/    copy this to add your own method
existing_work/  our friends' pipeline, left unchanged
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
.venv/bin/python -m bench.run --method <your_method> combo_avgpos_ew_ori --seqs 01-10
```

Each file has one line per frame, with the timestamps from `timestamps.csv`: `timestamp_ms tx ty tz qx qy qz qw`
(metres, unit quaternion, left-camera pose). Methods never read `trajectory.txt`.
