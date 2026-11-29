# Test bench

The shared part of the project: loads the recordings, runs approaches, checks their files and scores
them against the reference with the organizer's rules. The methods themselves live in
[`methods/`](../methods/README.md), one folder each.

Development uses `seq01`–`seq10` only. `seq11`–`seq20` are refused unless `--allow-hidden` is passed for
the final run.

## Layout

```
bench/
  run.py         build approaches on chosen recordings, then score them
  registry.py    finds approaches in methods/, their fixed ids
  check.py       check trajectory files (format, timestamps, units) without the reference
  kinds.py       generic kinds: saved (result files), external (any command)
  base.py        kind registry, caching, running external tools
  common/        recordings, calibration, IMU, geometry helpers
  eval/          scoring (metrics.py reads trajectory.txt), report, shake analysis, self-test
  work/          decoded frames, tool files, logs (not in git)
outputs/         one folder per approach with seqNN.txt + its config (not in git)
```

## Commands

```bash
.venv/bin/python -m bench.run --list
```

```bash
.venv/bin/python -m bench.run ew_full colmap_sfm --seqs 01-10
```

```bash
.venv/bin/python -m bench.run 32 7 15 --seqs 01-10
```

```bash
.venv/bin/python -m bench.run --method colmap --seqs 01-10
```

```bash
.venv/bin/python -m bench.run basalt_vio_dense colmap_sfm --seqs 10 --dry-run
```

```bash
.venv/bin/python -m bench.check combo_best_v2 --seqs 01-20
```

```bash
.venv/bin/python -m bench.eval.evaluate --pairwise ew_full colmap_sfm basalt_vio_dense
```

```bash
.venv/bin/python -m bench.eval.evaluate ew_full colmap_sfm --plot seq10
```

```bash
.venv/bin/python -m bench.eval.shake combo_best_v2 --plot seq10
```

```bash
.venv/bin/python -m bench.eval.selftest
```

- `--list` shows every approach with its method folder and inputs.
- `--method <folder>` runs every approach of one method folder.
- `--dry-run` prints the tool commands without running them.
- `check` finds wrong units, missing frames or timestamps in seconds. With `--seqs 01-20` it is the
  submission check.
- `--pairwise` compares approaches with each other, without the reference (also works on `seq11`–`seq20`).
- `shake` finds shaky frames from the IMU, compares our error there with the rest, shows the score with
  them left out (diagnostic only) and plots motion and error over time to `outputs/plots/`.
- `selftest` checks the scorer itself on the reference trajectories.

## How approaches are found

- Every folder in `methods/` with an `__init__.py` is a method. Folders starting with `_` are skipped.
- Every approach has a fixed integer id (`"id"` in its entry), unique across all folders including
  `archived.json`. It is a label, not a setting: it is not part of the cache key. `--list` shows ids,
  commands accept them instead of names, and reports print `name (id)`. `--next-id` gives the next
  free one (`bench/registry.py`).
- Its `approaches.json` lists approaches: a name, a `kind` (which code runs) and settings.
- Every folder `methods/<method>/results/<name>/` with `seqNN.txt` files becomes approach `<name>` of kind
  `saved`.
- Approaches can use other approaches as input (`seed`, `position`, `orientation`, `members`,
  `offset_from`). The bench builds those first.

Generic kinds, usable from any method folder:

| Kind | What it does | Settings |
|---|---|---|
| `saved` | Imports `seqNN.txt` files computed elsewhere; re-read on every run | `path` (relative to the project root) |
| `external` | Runs a command once per recording | `command` with `{input}`, `{output}`, `{seq}`, `{work}`, `{root}`; optional `cwd` |

## Caching

- Each result is stored in `outputs/<approach>/seqNN.txt` with a `.json` holding its config.
- A result is reused while its config and its inputs' configs are unchanged. `--force` recomputes.
- To try new settings, add a new approach instead of editing one with results, so old numbers stay
  reproducible.
- `saved` approaches are always re-read, so replacing their files is enough.

## Scoring

Per recording, following the organizer's description:

1. Match every reference timestamp to the nearest estimate within 1 ms; unmatched frames repeat the
   previous pose.
2. **Position:** fit one rotation and translation (no scale) to the positions; error = distance per
   frame.
3. **Orientation:** fit one constant rotation to the orientations, separately from step 2; error = angle
   per frame. The exact fit is not published; we use the closed-form chordal mean.
4. Mean over the frames of each recording, then plain average over recordings.

**Score:** for each axis `min(1, best / own)`, with the best among the approaches being compared and
floors of 0.1 mm and 0.01°. Score = half position + half orientation, so 1.000 is the best in that
comparison. It is relative: adding or removing approaches changes it. At the hackathon "best" is the
best team.

The report (`outputs/report.md`, `outputs/results.csv`) also has diagnostics: best-fit scale, relative
errors over 1, 12 and 60 frames, and orientation scored the existing work's way.
