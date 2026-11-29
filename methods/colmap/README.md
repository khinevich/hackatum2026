# COLMAP

[COLMAP](https://colmap.github.io) is a structure-from-motion tool: it looks at all images at once and
builds a 3D map of the scene together with every camera pose.

## How it works

1. **Features:** detects SIFT points, each with a descriptor that recognizes the same point from another
   view.
2. **Matching:** compares descriptors between images (here each frame with its next 10) and removes
   wrong matches with geometric checks.
3. **Reconstruction:** starts from a good image pair, triangulates 3D points, then adds images one by one
   by locating them against known points. The global variant estimates all poses together instead.
4. **Bundle adjustment:** repeatedly adjusts all poses and all 3D points together so every point lands
   where it was seen in every image.

It does not use the IMU. It is slow (5–10 min per recording) but accurate, because it optimizes the
whole recording at once.

## What the adapter does

- Uses every 3rd stereo pair (`stride`) and fixes the calibrated intrinsics.
- Declares the two cameras as a rig with the calibrated baseline and keeps it fixed in every step
  (including the triangulator's own adjustment), which makes the result metric.
- Frames between the used ones follow the motion of a seed approach, or are interpolated.

## Approaches

| Approach | What it is | Position (mm) | Orientation (°) |
|---|---|---|---|
| `colmap_sfm` (15) | From scratch, incremental mapper | 1.957 | 0.2036 |
| `colmap_ba_ew` (16) | Refines `ew_graph`: matches pairs chosen from it, triangulates, runs bundle adjustment | seq01 only: 1.652 (seed 1.630) | – |
| `colmap_ba_saved` (17) | The same on top of `ew_saved_best` | seq03 only: 1.006 (seed 0.841) | – |

`colmap_sfm` is the best method independent of the existing work. It beats it on `seq04`, `seq05`,
`seq07` and `seq09`, so averaging the two helps (see `methods/combine/`). The refinement variants are
not finished: on the two recordings done, they made their starting point slightly worse.

## Loop closure (archived)

`colmap_sfm` matches each frame with its next 10. Option `pairs_from` adds loop closure: frames that come
back to a similar pose later (within `revisit_m` and `revisit_deg`, at most `max_revisits` partners per
frame) are matched too, picked with another approach's poses; COLMAP still solves every pose itself.

| Tried | Revisit pairs | Position (mm) | Orientation (°) |
|---|---|---|---|
| Every 3rd frame + loops (0.3 m, 30°, 5 per frame) | 345–845 per recording | 1.954 | 0.2058 |
| Every 2nd frame + loops | | 1.975 | 0.1957 |

No gain, and the per-recording scale errors stayed identical. The existing work and COLMAP share about 90%
of their error (see the main README), so more matches inside COLMAP cannot remove it.

Also archived: the global mapper (1.966 mm, the same as incremental, so not an independent opinion) and
refinement of Basalt (2.70 mm, from a run where the rig was not yet fixed).
