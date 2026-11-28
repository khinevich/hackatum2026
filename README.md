# HackaTUM 2026: R&S Challenge, Task 1

Estimate the **left camera pose for every frame** of `seq11`–`seq20` from stereo video, IMU and calibration.
Position and orientation are scored separately, 50% each.

| Data | Use |
|---|---|
| `seq01`–`seq10` (with `trajectory.txt`) | Develop and compare approaches against this reference |
| `seq11`–`seq20` | Health checks and final submission only |

## Who does what

Each person tests **different existing systems** with their own parameters.

| Person | Name | System to test | Extra job |
|---|---|---|---|
| **A** | _tbd_ | Basalt or OpenVINS | Test bench first, then submission and slides |
| **B** | _tbd_ | ORB-SLAM3 | Shared input converter |
| **C** | _tbd_ | DROID-SLAM or cuVSLAM with an NVIDIA GPU, otherwise own simple visual odometry | IMU time offset per recording |

Swap systems to fit your computers.

A builds **one bench for all approaches**. Everyone plugs methods into it.

After comparing on `seq01`–`seq10`, we pick the best one or two and improve them together.

## From data to results

```
Data/seqNN ─► method + config ─► seqNN.txt ─► evaluator ◄─ trajectory.txt (reference)
                                                  │
                                                  ▼
                                    error per recording + comparison
```

A method is either **our own code** or an **existing SLAM system** wrapped in adapters:

```
our data ─► input adapter ─► SLAM system ─► output adapter ─► seqNN.txt
```

## Step 1: test bench (A, first priority)

```
bench/
  common/        load video, IMU, timestamps, calibration; shared converters
  eval/          scoring and comparison
  run.py         run a method + config on chosen recordings, then score it
  combine.py     position from one run + orientation from another
  package.py     check files, build submission zip
methods/<name>/
  run.py         entry point
  configs/       one file per parameter set
  README.md      how to install and run
outputs/<name>/<config>/   seqNN.txt + copy of the config (not in git)
outputs/results.csv        every run (not in git)
results.md                 best scores, one row per merged change
```

**Done when:**

- [ ] scoring the reference against itself gives zero
- [ ] a dummy method runs on all 20 recordings and passes the submission check
- [ ] `outputs/` is in `.gitignore`

B and C do not wait: start installing your system and converting the input right away.

## Plugging in a method

The bench calls every method the same way, in any language behind it:

```
methods/<name>/run.py --input <folder> --config <file> --output <seqNN.txt>
```

The input folder holds only video, IMU, timestamps and calibration. The method writes one line per frame, with the timestamps from `timestamps.csv`:

```
timestamp_ms tx ty tz qx qy qz qw
```

Meters, unit quaternion, **left camera** pose.

## Existing SLAM systems

| System | Uses | Note |
|---|---|---|
| ORB-SLAM3 | Stereo, optionally IMU | Setup is easiest on Linux |
| Basalt | Stereo + IMU | Vision and IMU together |
| OpenVINS | Stereo + IMU | Needs careful IMU settings |
| DROID-SLAM | Stereo images | Learned, needs an NVIDIA GPU |
| cuVSLAM | Stereo, optionally IMU | Needs NVIDIA hardware |

None are tested on our data yet. Start with one, and drop it if it isn't running after about 3 hours.

**Input adapter** (many systems read the EuRoC format, so share this converter):

| Ours | Often expected |
|---|---|
| `left.mp4`, `right.mp4` | One image file per frame |
| Time in ms | ns or seconds |
| IMU: acceleration, then gyro | Gyro first |
| Gyro in deg/s | rad/s |
| `calibration.json` | System's own config file |

IMU noise values are not given: assume and tune them.

**Output adapter:**

- [ ] convert IMU pose to **left camera** pose if needed
- [ ] convert time units and quaternion order
- [ ] one pose for **every** frame, also where only keyframes are saved or tracking is lost
- [ ] check transforms and units on one recording first

## Links

| Topic | Where to look |
|---|---|
| ORB-SLAM3 | [GitHub](https://github.com/UZ-SLAMLab/ORB_SLAM3) |
| Basalt | [GitLab](https://gitlab.com/VladyslavUsenko/basalt) |
| OpenVINS | [GitHub](https://github.com/rpng/open_vins), [docs](https://docs.openvins.com) |
| DROID-SLAM | [GitHub](https://github.com/princeton-vl/DROID-SLAM), [paper](https://arxiv.org/abs/2108.10869) |
| cuVSLAM | [GitHub](https://github.com/nvidia-isaac/cuVSLAM), [Python wrapper](https://github.com/NVlabs/PyCuVSLAM), [paper](https://arxiv.org/abs/2506.04359) |
| Own visual odometry | [OpenCV pose estimation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) |
| EuRoC input format | [ETH dataset page](https://projects.asl.ethz.ch/datasets/euroc-mav/) |
| Trajectory plots and errors | [evo](https://github.com/MichaelGrupp/evo) (a debugging aid; our evaluator follows the organizer's rules) |

## Testing parameters

Never edit settings in place. Add a new config file, so every score can be reproduced.

Planned commands:

```
python bench/run.py --method <name> --config <config> --seqs 01-10
python bench/eval/compare.py <name>/<config> <name>/<config>
```

## How a run is scored

Per recording, following the organizer's description:

1. Match timestamps within 1 ms; carry the last pose forward over gaps.
2. Position: fit one rotation and translation (no scaling), average the distance error in m.
3. Orientation: fit one separate rotation, average the angle error in degrees.
4. Final score: plain average over all recordings.

The bench shows for every run:

| Recording | Position error (m) | Orientation error (deg) | Change vs best |
|---|---|---|---|
| `seq01` … `seq10` | | | |
| **Average** | | | |

For debugging it also plots error over time. The reference is not perfect (position jumps up to 15 mm in `seq10`), so check the plot before blaming a method.

## Rules

1. Methods **never read** `trajectory.txt`. Only the evaluator does.
2. One config for all recordings. Per-recording values must be computed from the inputs.
3. Choose methods by `seq01`–`seq10` scores, never by how `seq11`–`seq20` look.
4. Never commit `Data/` or `outputs/`.
5. Leave `existing_work/` unchanged.

## How we work

- One branch per task, for example `a/bench`, `b/orbslam3`, `c/droid`.
- Work in your own folders. Changes to `bench/` go through A.
- Small changes, merged often. Pull `main` before you start and before you merge.

## How we merge

**Code:** open a pull request to `main` with:

- [ ] runs on `seq01`–`seq10` with one command
- [ ] position (m) and orientation (deg) scores, per recording and average
- [ ] comparison with the current best, including which recordings got worse
- [ ] new row in `results.md`

One teammate checks it, then merge. A method that is not yet the best can still be merged if it runs.

**Results:** we keep the best position method and the best orientation method, and join them with `combine.py`. They can differ.
