"""Recover the inputs of existing_work's saved consensus by brute force: which seed + candidate folders and
which disagreement distance reproduce experiments/submillimeter/consensus/from_fine exactly?"""
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

EX = Path(__file__).resolve().parents[3] / "existing_work/experiments"
TARGET = EX / "submillimeter/consensus/from_fine"
SEEDS = ["submillimeter/fine/level3", "submillimeter/fine/level2", "submillimeter/window/from_fine/level1",
         "submillimeter/timing/window_from_fine/acceleration"]
POOL = ["seq10_investigation/multiview", "submillimeter/global/prior", "graph", "bundle", "bundle_gyro", "gyro",
        "bidirectional", "seq10_investigation/reverse_graph", "seq10_investigation/reverse_fused",
        "seq10_investigation/retrack/row_graph_row", "submillimeter/direct/level3", "submillimeter/coarse/level5",
        "submillimeter/window/from_global/level2", "submillimeter/window/level3", "submillimeter/smooth/seed3"]
load = lambda p: np.loadtxt(p)


def consensus(seed, cands, dis):
    ori = Rotation.from_quat(seed[:, 4:])
    centered = seed[:, 1:4] - seed[:, 1:4].mean(0)
    diffs, angs, ws = [], [], []
    for c in cands:
        cc = c[:, 1:4] - c[:, 1:4].mean(0)
        align = Rotation.align_vectors(centered, cc)[0]
        delta = align.apply(cc) - centered
        rms = float(np.sqrt(np.mean(np.sum(delta ** 2, 1))))
        ws.append(1 / (1 + (rms / dis) ** 2)); diffs.append(delta)
        angs.append((ori.inv() * align * Rotation.from_quat(c[:, 4:])).as_rotvec())
    norm = 1 + sum(ws)
    p = seed[:, 1:4] + np.einsum("i,ijk->jk", ws, diffs) / norm
    q = (ori * Rotation.from_rotvec(np.einsum("i,ijk->jk", ws, angs) / norm)).as_quat()
    return p, q


for seq in ["seq01", "seq05"]:
    tgt = load(TARGET / f"{seq}.txt")
    pool = {c: load(EX / c / f"{seq}.txt") for c in POOL}
    best = []
    for s in SEEDS:
        seed = load(EX / s / f"{seq}.txt")
        for k in (1, 2, 3):
            for combo in itertools.combinations(POOL, k):
                for dis in (1.0, 2.0, 3.0, 5.0):
                    p, q = consensus(seed, [pool[c] for c in combo], dis / 1000)
                    err = np.abs(p - tgt[:, 1:4]).max()
                    best.append((err, s, combo, dis))
    best.sort(key=lambda x: x[0])
    print(seq)
    for b in best[:5]:
        print(f"  max diff {1e3*b[0]:.4f} mm  seed={b[1]}  cands={b[2]}  dis={b[3]}")
