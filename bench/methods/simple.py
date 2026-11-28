"""Small approaches: sanity baseline, imported trajectories, combining and averaging."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..common.geometry import fit_world_rotation, kabsch, make_trajectory, read_trajectory, resample, split
from ..common.paths import ROOT
from .base import kind, placeholder


@kind("static")
def static(cfg, rec, ctx):
    """Camera never moves. Any real method must beat this."""
    return placeholder(rec)


@kind("saved")
def saved(cfg, rec, ctx):
    """Import an already computed trajectory folder, e.g. the existing work's experiments.
    cfg: {"path": "existing_work/experiments/graph"}  (relative to the project root)."""
    folder = ROOT / cfg["path"]
    f = folder / f"{rec.name}.txt"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found (saved folders only cover the recordings they were run on)")
    return read_trajectory(f)


@kind("combine")
def combine(cfg, rec, ctx):
    """Position from one approach, orientation from another.
    Valid because the scorer aligns position and orientation independently."""
    p_track = ctx.get(cfg["position"], rec)
    o_track = ctx.get(cfg["orientation"], rec)
    t, p, _ = split(resample(p_track, rec.times_ms))
    _, _, R = split(resample(o_track, rec.times_ms))
    return make_trajectory(t, p, R)


@kind("average")
def average(cfg, rec, ctx):
    """Weighted mean of several approaches after aligning each to the first member
    (rigid alignment for position, constant rotation for orientation).
    cfg: {"members": [...], "weights": [...] (optional)}"""
    tracks = [resample(ctx.get(m, rec), rec.times_ms) for m in cfg["members"]]
    w = np.asarray(cfg.get("weights", [1.0] * len(tracks)), float)
    w = w / w.sum()
    t, p0, R0 = split(tracks[0])
    pos = np.zeros_like(p0)
    rel = []
    for wi, tr in zip(w, tracks):
        _, p, R = split(tr)
        Rp, tp = kabsch(p, p0)
        pos += wi * (p @ Rp.T + tp)
        A = fit_world_rotation(R, R0)
        rel.append((R0.inv() * A * R).as_rotvec())              # body-frame deviation from member 0
    mean_dev = np.einsum("i,ijk->jk", w, np.asarray(rel))
    return make_trajectory(t, pos, R0 * Rotation.from_rotvec(mean_dev))


def _aligned(tracks):
    """Positions (M,N,3) and body-frame rotation deviations (M,N,3) of every member, aligned to member 0."""
    _, p0, R0 = split(tracks[0])
    P, D = [], []
    for tr in tracks:
        _, p, R = split(tr)
        Rp, tp = kabsch(p, p0)
        P.append(p @ Rp.T + tp)
        D.append((R0.inv() * fit_world_rotation(R, R0) * R).as_rotvec())
    return np.asarray(P), np.asarray(D)


def _inliers(dev, k, floor):
    """dev (M,N): per-frame distance of each member from the median. A member is rejected on a frame when
    it is further than max(floor, k * its own typical distance); the closest member is always kept."""
    typical = 1.4826 * np.median(dev, axis=1, keepdims=True)
    keep = dev <= np.maximum(floor, k * typical)
    keep[np.argmin(dev, axis=0), np.arange(dev.shape[1])] = True
    return keep


@kind("consensus")
def consensus(cfg, rec, ctx):
    """Frame-by-frame vote between approaches: align all to the first member, drop members that disagree
    with the per-frame median on that frame, average the rest (position and orientation separately).
    cfg: {"members": [...], "weights": [...], "k": 3, "floor_mm": 1.0, "floor_deg": 0.1}"""
    tracks = [resample(ctx.get(m, rec), rec.times_ms) for m in cfg["members"]]
    w = np.asarray(cfg.get("weights", [1.0] * len(tracks)), float)[:, None]
    t, _, R0 = split(tracks[0])
    P, D = _aligned(tracks)
    for _ in range(2):                                          # re-align to the consensus once
        keep_p = _inliers(np.linalg.norm(P - np.median(P, 0), axis=2), cfg.get("k", 3), cfg.get("floor_mm", 1.0) / 1000)
        keep_r = _inliers(np.degrees(np.linalg.norm(D - np.median(D, 0), axis=2)), cfg.get("k", 3), cfg.get("floor_deg", 0.1))
        wp, wr = w * keep_p, w * keep_r
        pos = np.einsum("mn,mnk->nk", wp, P) / wp.sum(0)[:, None]
        dev = np.einsum("mn,mnk->nk", wr, D) / wr.sum(0)[:, None]
        for i in range(len(P)):
            Rp, tp = kabsch(P[i], pos)
            P[i] = P[i] @ Rp.T + tp
    ctx.log(f"  consensus kept {100 * keep_p.mean():.1f}% of member positions, {100 * keep_r.mean():.1f}% of orientations")
    return make_trajectory(t, pos, R0 * Rotation.from_rotvec(dev))


@kind("despike")
def despike(cfg, rec, ctx):
    """Replace single-frame jumps in one approach by interpolating its neighbours.
    A frame is a spike when its distance from the midpoint of its neighbours exceeds k times the median.
    cfg: {"seed": ..., "k": 8}"""
    t, p, R = split(resample(ctx.get(cfg["seed"], rec), rec.times_ms))
    jump = np.linalg.norm(p[1:-1] - (p[:-2] + p[2:]) / 2, axis=1)
    bad = np.zeros(len(t), bool)
    bad[1:-1] = jump > cfg.get("k", 8) * np.median(jump)
    ctx.log(f"  despike replaced {int(bad.sum())} frames")
    if not bad.any():
        return make_trajectory(t, p, R)
    good = make_trajectory(t[~bad], p[~bad], R[~bad])
    return resample(good, t)
