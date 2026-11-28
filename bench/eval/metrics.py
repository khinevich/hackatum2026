"""Scoring. This is the ONLY place that reads trajectory.txt (the reference).

Official procedure (organizer's Discord description), per recording:
  1. match every reference timestamp to the nearest estimate within 1 ms; unmatched frames carry the
     last pose forward (frames before the first match take the first matched pose)
  2. position: one rigid transform (rotation + translation, scale fixed) fitted by least squares to
     positions only; error = distance per frame
  3. orientation: one constant world rotation fitted to orientations only (independently of 2);
     error = angle of the remaining relative rotation per frame
  4. recording value = mean over frames; overall = plain average over recordings
The exact orientation fit is not published; we use the chordal L2 mean (closed form).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..common.geometry import fit_world_rotation, kabsch, read_trajectory, split
from ..common.paths import DATA, PUBLIC


def read_reference(seq):
    if seq not in PUBLIC:
        raise ValueError(f"{seq} has no reference trajectory")
    return read_trajectory(DATA / seq / "trajectory.txt")


def match_to(reference_times, estimate, tol_ms=1.0):
    """Organizer matching: nearest estimate within tol, carry forward, back-fill the start."""
    t = estimate[:, 0]
    if len(np.unique(t)) != len(t):
        raise ValueError("duplicate timestamps")
    order = np.argsort(t)
    t, est = t[order], estimate[order]
    idx = np.clip(np.searchsorted(t, reference_times), 1, len(t) - 1) if len(t) > 1 else np.zeros(len(reference_times), int)
    if len(t) > 1:
        left = idx - 1
        idx = np.where(np.abs(t[left] - reference_times) <= np.abs(t[idx] - reference_times), left, idx)
    ok = np.abs(t[idx] - reference_times) <= tol_ms
    if not ok.any():
        raise ValueError("no estimate timestamp within 1 ms of the reference")
    chosen = np.where(ok, idx, -1)
    first = np.flatnonzero(ok)[0]
    chosen[:first] = chosen[first]
    for i in range(first + 1, len(chosen)):           # carry forward
        if chosen[i] < 0:
            chosen[i] = chosen[i - 1]
    out = est[chosen].copy()
    out[:, 0] = reference_times
    return out, int((~ok).sum())


def errors(estimate, reference):
    """Per-frame position error (m) and orientation error (deg), official alignment."""
    est, missing = match_to(reference[:, 0], estimate)
    _, pe, Re = split(est)
    _, pr, Rr = split(reference)
    R, t = kabsch(pe, pr)
    pos_err = np.linalg.norm(pe @ R.T + t - pr, axis=1)
    A = fit_world_rotation(Re, Rr)
    ang_err = np.degrees((Rr.inv() * A * Re).magnitude())
    return pos_err, ang_err, missing, (R, t, A)


def diagnostics(estimate, reference, gaps=(1, 12, 60)):
    """Extra numbers that explain a score (not part of the official metric)."""
    est, _ = match_to(reference[:, 0], estimate)
    _, pe, Re = split(est)
    _, pr, Rr = split(reference)
    # best scale (Umeyama) shows a metric-scale problem
    a, b = pe - pe.mean(0), pr - pr.mean(0)
    R, _ = kabsch(pe, pr)
    denom = float(np.sum(a * a))
    scale = float(np.sum(b * (a @ R.T)) / denom) if denom > 0 else float("nan")
    # orientation tied to the position alignment (how the existing work scored)
    joint = np.degrees((Rr.inv() * Rotation.from_matrix(R) * Re).magnitude())
    out = {"best_scale": scale, "orient_joint_mean_deg": float(joint.mean())}
    for g in gaps:
        if g < len(pe):
            de = Re[:-g].inv().apply(pe[g:] - pe[:-g])        # displacement in the start camera frame
            dr = Rr[:-g].inv().apply(pr[g:] - pr[:-g])
            rel_rot = np.degrees(((Rr[:-g].inv() * Rr[g:]).inv() * (Re[:-g].inv() * Re[g:])).magnitude())
            out[f"rpe{g}_mm"] = float(1000 * np.sqrt(np.mean(np.sum((de - dr) ** 2, 1))))
            out[f"rre{g}_deg"] = float(np.sqrt(np.mean(rel_rot ** 2)))
    return out


def score_recording(estimate, reference):
    p, a, missing, _ = errors(estimate, reference)
    row = {"pos_mean_mm": 1000 * float(p.mean()), "ang_mean_deg": float(a.mean()),
           "pos_rmse_mm": 1000 * float(np.sqrt(np.mean(p ** 2))), "ang_rmse_deg": float(np.sqrt(np.mean(a ** 2))),
           "pos_max_mm": 1000 * float(p.max()), "ang_max_deg": float(a.max()),
           "frames": len(p), "unmatched": missing}
    row.update(diagnostics(estimate, reference))
    return row


def official_rank(own, best, floor):
    """Organizer's ratio score for one axis: min(1, best/own) with the error floor."""
    own, best = max(own, floor), max(best, floor)
    return min(1.0, best / own)
