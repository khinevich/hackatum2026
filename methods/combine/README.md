# Combinations

Approaches built from other approaches. The scorer aligns position and orientation separately, so each
can come from a different method.

## Kinds

| Kind | What it does | Settings |
|---|---|---|
| `combine` | Position from one approach, orientation from another | `position`, `orientation` |
| `average` | Aligns members to the first one and averages them | `members`, `weights` |
| `consensus` | Frame-by-frame vote: drops a member on frames where it disagrees with the median, averages the rest. Needs 3+ members to drop anything | `members`, `weights`, `k`, `floor_mm`, `floor_deg` |
| `despike` | Replaces single-frame jumps by interpolating the neighbours | `seed`, `k` |

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `combo_avgpos_ew_ori` | Position: `avg_ew_sfm`. Orientation: `ew_full`. **Best that also runs on `seq11`–`seq20`** | 1.803 | 0.1745 |
| `avg_ew_sfm` | Average of `ew_full` and `colmap_sfm` | 1.803 | 0.1775 |

## What did not help (`archived.json`)

| Tried | Position (mm) | Orientation (°) | Why |
|---|---|---|---|
| Existing work position + Basalt orientation | 1.841 | 0.316–0.378 | Basalt orientation is much worse |
| Vote between `ew_full` and `colmap_sfm` | 1.811 | 0.1775 | With two members a vote is just an average |
| Vote or average adding the COLMAP global mapper | 1.833 | 0.184 | The two COLMAP variants share their errors and outvote the existing work |
| Vote with Basalt as a third opinion | 1.877 | 0.1875 | Basalt is too weak |
| Spike removal on `ew_full` | 1.841 | 0.1745 | Found no spikes |

A vote helps only with a third method whose errors are independent (ORB-SLAM3, DROID-SLAM, OpenVINS).
