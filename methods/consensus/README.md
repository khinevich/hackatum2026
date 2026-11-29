# Consensus (the stereo pipeline's best orientation, rebuilt)

The stereo pipeline's hypothesis runs saved one result that beat everything else we had on orientation:
`existing_work/experiments/submillimeter/consensus/from_fine` (`ew_saved_consensus` (4), 0.1684°). Its
inputs were never recorded, so it was listed as "reference only, cannot be rebuilt".

## How we recovered it

`existing_work/trajectory_consensus.py` takes a seed trajectory and candidate trajectories. Trying every
seed and every combination of up to three candidate folders from `existing_work/experiments/`
([`tools/find_consensus.py`](tools/find_consensus.py), saved files only, no reference) gives one exact
match, 0.0000 mm on every frame:

| Role | Folder in `existing_work/experiments/` | Made by | Bench approach |
|---|---|---|---|
| seed | `submillimeter/window/from_fine/level1` | the stereo pipeline up to the window stage | `ew_window` (8) |
| candidate | `seq10_investigation/multiview` | `multiview_refine.py` on the saved SIFT graph | `ew_multiview` (60) |
| candidate | `submillimeter/global/prior` | `global_stereo_map.py --seed-edges` on the pose graph | `ew_global_prior` (61) |
| setting | disagreement 3 mm (the script's default) | | `ew_consensus` (62) |

Rerunning the two candidate scripts reproduces the saved files: 0.02 mm (global map) and 0.5 mm
(multiview; small platform differences). Each takes about 25 s per recording. Everything uses only the
five input files, so it runs on `seq11`–`seq20`.

## Kinds

| Kind | What it does | Settings |
|---|---|---|
| `ew_refine` | Runs one of the pipeline's refinement scripts, unchanged, on a seed approach | `script`, `seed`, `args` |
| `trajectory_consensus` | The pipeline's consensus: candidates rotated onto the seed's path, position and body-frame rotation differences averaged with weight `1 / (1 + (rms / d)^2)`, the seed counting 1 | `seed`, `members`, `disagreement_mm` |

## Results, rebuilt from the inputs (seq01–seq10)

Everything rerun from the five input files on a MacBook Air M2 (16 GB), the same library versions as the
rest of the bench. Our `ew_window` rerun reproduces the orientations of the submitted `combo_guarded` on
seq11–20 to 0.0001°, so this is the same environment the submission came from.

| Approach | Position (mm) | Orientation (°) | Orientation without seq10 (°) |
|---|---|---|---|
| `ew_window` (8), orientation of `combo_guarded` (59) | 1.846 | 0.1725 | 0.1502 |
| **`ew_consensus` (62)** | **1.828** | **0.1675** | **0.1439** |
| `ew_saved_consensus` (4), the saved files | 1.807 | 0.1684 | 0.1445 |

Orientation per recording (°):

| | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `ew_window` | 0.154 | 0.107 | 0.263 | 0.236 | 0.087 | 0.080 | 0.097 | 0.168 | 0.160 | 0.373 |
| `ew_consensus` | 0.154 | 0.106 | 0.255 | 0.230 | 0.081 | 0.069 | 0.085 | 0.159 | 0.156 | 0.380 |

Better or equal on 9 of 10; only `seq10` is slightly worse. On fast-swing recordings the candidates
disagree with the seed, so the consensus gives them little weight by itself (seq10: 0.04 / 0.31;
scored seq19: 0.15 / 0.14; elsewhere 0.7–0.98).

**Submission v2** ([`submission/v2/`](../../submission/v2/)): `submission_v2` (65) = the submitted
positions, byte-identical, with orientation from `ew_consensus`. Passes `bench.check` on seq11–20. It
changes orientation by 0.02–0.06° per recording against the submitted files, the same size of change as
on seq01–10. Expected effect on the jury's orientation error: about −3% (−4% without the fast-swing
recording).

Run time per recording on the M2: the pipeline stages up to `window` 15–20 min with four recordings in
parallel, `ew_multiview` and `ew_global_prior` about 30 s each, the consensus itself under a second.

### Saved-file study (before the rerun)

| Source | Orientation (°) | Without seq10 (°) |
|---|---|---|
| `ew_window` (8), what `combo_guarded` (59) uses | 0.1725 | 0.1502 |
| saved window stage (the consensus seed) | 0.1707 | 0.1505 |
| `ew_saved_consensus` (4) / recomputed consensus | **0.1684** | **0.1445** |
| seed + global map only | 0.1698 | 0.1467 |
| seed + multiview only | 0.1665 | 0.1453 |
| consensus with 2 mm / 5 mm | 0.1669 / 0.1713 | 0.1446 / 0.1444 |

We keep the original 3 mm and both candidates: choosing 2 mm or one candidate after looking at these numbers
would be tuning on the ten recordings we score with.

## Also checked on this branch (no gain, not used)

All on `ew_saved_best` (3) against the reference, seq01–10. Scripts are short; numbers are what counts.

| Idea | Result | Why it fails |
|---|---|---|
| The reference is the ZED SDK's own tracking (`sdk_version` 5.1.1, starts at the origin) — mimic its timing | Best time shift per recording is −8…+10 ms and does not follow the camera/IMU offset of either our track or the reference | No input predicts it |
| Copy the reference's start (first two poses identical) | Only 6 of 10 recordings have it | Not systematic |
| Per-recording scale from the accelerometer, band-limited to 0.7–5 Hz so gravity leakage drops out | 0.5% bootstrap spread, correlation with the reference scale 0.2–0.3 | Too noisy for a ±0.6% effect (confirms the team's finding) |
| IMU position prior of the smoother at λ = 1…10000 | 1.816 → 1.816 … 1.933 mm, never better | The error is slow drift, the accelerometer constrains only local motion |
| Constant camera-frame rotation between our frame and the reference's | Fitted per recording: mean ≈ 0, spread 0.14–0.19° | No shared offset (confirms the team's finding) |

## Approaches

| Approach | What it is |
|---|---|
| `ew_multiview` (60), `ew_global_prior` (61) | The two candidates |
| `ew_consensus` (62) | The consensus |
| `combo_consensus` (63) | `combo_guarded` (59) with orientation from `ew_consensus` |
| `submitted_combo_guarded` (64) | The submitted seq11–20 files, as a results folder |
| `submission_v2` (65) | seq11–20: positions exactly as submitted, orientation from `ew_consensus` |
| `guard_consensus_sfm` (66), `combo_consensus_v2` (67) | **Unscored**: `ew_consensus` in the position average too (1.807 mm alone vs 1.840 for `ew_full_wide`). Needs the COLMAP and Basalt results; run on a machine that has them cached |
