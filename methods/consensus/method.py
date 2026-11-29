"""The stereo pipeline's consensus, rebuilt from the inputs so it also runs on seq11-seq20.

The saved `consensus/from_fine` scored the best orientation of anything we had (0.1684 deg on seq01-10),
but its inputs were not recorded. Brute force over the saved folders reproduces it exactly
(0.0000 mm on every frame): seed = the window stage (ew_window), candidates = multiview_refine.py on
the SIFT graph + global_stereo_map.py --seed-edges on the pose graph (ew_graph), 3 mm.

Kinds:
  ew_refine             run one of the pipeline's refinement scripts (unchanged) on a seed approach
  trajectory_consensus  existing_work/trajectory_consensus.consensus(), same math, as a bench kind
"""

import numpy as np
from scipy.spatial.transform import Rotation

from bench.base import kind, placeholder
from bench.common.geometry import read_trajectory, resample, write_trajectory
from bench.common.paths import EXISTING

SCRIPTS = ("multiview_refine.py", "global_stereo_map.py")


@kind("ew_refine")
def ew_refine(cfg, rec, ctx):
    """cfg: {"script": "multiview_refine.py" | "global_stereo_map.py", "seed": approach, "args": [...]}
    Writes the seed to a file, runs the script from existing_work/ on the sandboxed input folder."""
    if cfg["script"] not in SCRIPTS:
        raise ValueError(f"script must be one of {SCRIPTS}")
    seed = resample(ctx.get(cfg["seed"], rec), rec.times_ms)
    work = ctx.workdir(cfg["_name"], rec.name)
    seed_file, out = work / "seed.txt", work / f"{rec.name}.txt"
    if not ctx.dry_run:
        write_trajectory(seed_file, seed)
        if out.exists():
            out.unlink()
    import sys
    ctx.run_cmd([sys.executable, "-u", cfg["script"], rec.input_dir(), seed_file, out, *cfg.get("args", [])],
                cwd=EXISTING, log_file=work / "log.txt")
    if ctx.dry_run:
        return placeholder(rec)
    return read_trajectory(out)


@kind("trajectory_consensus")
def trajectory_consensus(cfg, rec, ctx):
    """cfg: {"seed": approach, "members": [candidate approaches], "disagreement_mm": 3}
    Same math as existing_work/trajectory_consensus.py: each candidate is rotated (not translated) onto the
    seed's centred path; its position and body-frame rotation differences are averaged with weight
    1 / (1 + (rms disagreement / d)^2), the seed counting 1."""
    seed = resample(ctx.get(cfg["seed"], rec), rec.times_ms)
    cands = [resample(ctx.get(m, rec), rec.times_ms) for m in cfg["members"]]
    if ctx.dry_run:
        return seed
    d = float(cfg.get("disagreement_mm", 3.0)) / 1000.0
    ori = Rotation.from_quat(seed[:, 4:])
    centered = seed[:, 1:4] - seed[:, 1:4].mean(axis=0)
    diffs, angles, weights = [], [], []
    for c in cands:
        cc = c[:, 1:4] - c[:, 1:4].mean(axis=0)
        align = Rotation.align_vectors(centered, cc)[0]
        delta = align.apply(cc) - centered
        rms = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
        weights.append(1 / (1 + (rms / d) ** 2))
        diffs.append(delta)
        angles.append((ori.inv() * align * Rotation.from_quat(c[:, 4:])).as_rotvec())
    ctx.log("  consensus weights: " + ", ".join(f"{m} {w:.2f}" for m, w in zip(cfg["members"], weights)))
    norm = 1 + sum(weights)
    pos = seed[:, 1:4] + np.einsum("i,ijk->jk", weights, diffs) / norm
    rot = ori * Rotation.from_rotvec(np.einsum("i,ijk->jk", weights, angles) / norm)
    return np.column_stack([seed[:, 0], pos, rot.as_quat()])
