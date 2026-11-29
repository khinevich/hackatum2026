# Methods

One folder per method. Each folder has a `README.md` on how the method works and what it scored, an
`approaches.json` with its approaches (a method plus settings), and an `archived.json` with what was
tried and set aside.

Every approach has a fixed id, written after its name, for example `combo_best_v2` (32). Ids are unique
across all folders, archived ones included, and never change. Commands accept ids instead of names.
`python -m bench.run --list` shows them all.

| Folder | Method | Best approach | Position (mm) | Orientation (°) |
|---|---|---|---|---|
| [`consensus/`](consensus/) | The existing work's consensus, rebuilt from the inputs | `combo_consensus` (63) / `ew_consensus` (62) | 1.801 / 1.828 | 0.1675 |
| [`combine/`](combine/) | Combinations of other approaches | `combo_best_v2` (32) | 1.801 | 0.1725 |
| [`smooth/`](smooth/) | Smoother: removes jitter, drops unreliable frames, IMU or straight-line prior | `smooth_colmap_imu` (22) | 1.947 | 0.1938 |
| [`existing_work/`](existing_work/) | Our stereo pipeline (built with AI coding agents) | `ew_full_wide` (7) / `ew_window` (8) | 1.840 / 1.846 | 0.1731 / 0.1725 |
| [`colmap/`](colmap/) | COLMAP structure-from-motion | `colmap_sfm` (15) | 1.957 | 0.2036 |
| [`basalt/`](basalt/) | Basalt visual-inertial odometry | `basalt_vio_dense` (10) | 4.207 | 0.3932 |
| [`gyro/`](gyro/) | Our gyro orientation filter | (all archived) | – | – |
| [`baseline/`](baseline/) | Camera never moves | `static` (1) | 144.0 | 8.131 |

## Add your own method

Copy the template and rename it:

```bash
cp -R methods/_template methods/orbslam3
```

Then pick one of three ways. They can be mixed in one folder. Give every new approach the next free id:

```bash
.venv/bin/python -m bench.run --next-id
```

and put it in its entry as `"id": <number>`. For a results folder (way 1), add an entry with just the id:
`"orbslam3_stereo": {"id": 58}`.

### Way 1: drop in result files (any system, any machine)

Run your system wherever it works (Linux, a GPU machine) and put one file per recording into
`methods/<you>/results/<approach>/`:

```
methods/orbslam3/results/orbslam3_stereo/seq01.txt ... seq10.txt   (and seq11-seq20 for the submission)
```

Each folder there becomes an approach with that name. Nothing else to write.

### Way 2: a command the bench runs

Add an entry to `methods/<you>/approaches.json`:

```json
"orbslam3_stereo": {
  "id": 58,
  "kind": "external",
  "command": ["python", "methods/orbslam3/run.py", "--input", "{input}", "--output", "{output}"]
}
```

The bench runs it once per recording. `{input}` is a folder with the five input files, `{output}` the
file to write. Any language works; `python` means the bench's own `.venv`. See `_template/run.py`.

### Way 3: Python inside the bench

Write a kind in `methods/<you>/method.py` (see `_template/method.py`, or `basalt/` and `colmap/` for real
ones). Use this to reuse the bench's helpers: decoded frames, IMU, calibration, other approaches.

### File format (all three ways)

One line per frame of `timestamps.csv`, optional header:

```
timestamp_ms tx ty tz qx qy qz qw
```

Metres, unit quaternion, **left camera** pose in any fixed world frame (the scorer aligns it).

## Check and score

```bash
.venv/bin/python -m bench.check methods/orbslam3/results/orbslam3_stereo
```

```bash
.venv/bin/python -m bench.run --method orbslam3 --seqs 01-10
```

```bash
.venv/bin/python -m bench.run orbslam3_stereo combo_best_v2 ew_full_wide --seqs 01-10
```

The first checks the files (timestamps, units, missing frames) without reading the reference. The second
scores every approach of your folder. The third compares yours with the current best.

To combine yours with others, add a `combine` or `average` entry naming your approach (see
`combine/README.md`).

## Rules

- Never read `trajectory.txt`. The `{input}` folder does not contain it.
- Approach names and ids are unique across all folders; the bench stops if two use the same one.
- To change settings, add a new approach instead of editing one with results.
- Results folders are small text files: commit them, so everyone can score them.
