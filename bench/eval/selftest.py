"""Check the evaluator itself on the reference trajectories (fast, no video, no external tools).

  python -m bench.eval.selftest
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..common.geometry import make_trajectory, split
from ..common.paths import PUBLIC
from .metrics import errors, read_reference


def transform(track, R, t, cam=Rotation.identity()):
    tm, p, Q = split(track)
    return make_trajectory(tm, p @ R.as_matrix().T + t, R * Q * cam)


def check(name, condition, detail):
    print(f"  {'ok  ' if condition else 'FAIL'} {name}: {detail}")
    return condition


def main():
    ok = True
    rng = np.random.default_rng(0)
    for seq in PUBLIC[:3] + ("seq10",):
        ref = read_reference(seq)
        print(seq)
        p, a, _, _ = errors(ref, ref)
        ok &= check("reference vs itself", p.max() < 1e-9 and a.max() < 1e-6, f"{1000*p.mean():.2e} mm, {a.mean():.2e} deg")
        R = Rotation.from_rotvec(rng.normal(size=3))
        moved = transform(ref, R, rng.normal(size=3))
        p, a, _, _ = errors(moved, ref)
        ok &= check("rigidly moved world", p.max() < 1e-6 and a.max() < 1e-4, f"{1000*p.mean():.2e} mm, {a.mean():.2e} deg")
        scaled = ref.copy()
        scaled[:, 1:4] *= 1.01
        p, a, _, _ = errors(scaled, ref)
        ok &= check("1% scale error counts", 1000 * p.mean() > 0.1 and a.max() < 1e-6, f"{1000*p.mean():.3f} mm")
        tm, pos, Q = split(ref)
        noise = Rotation.from_rotvec(rng.normal(size=(len(ref), 3)) * np.deg2rad(0.5) / np.sqrt(3))
        p, a, _, _ = errors(make_trajectory(tm, pos, Q * noise), ref)
        ok &= check("0.5 deg per-frame noise counts", 0.3 < a.mean() < 0.6 and p.max() < 1e-9, f"{a.mean():.3f} deg")
        cam = transform(ref, Rotation.identity(), np.zeros(3), Rotation.from_euler("x", 1, degrees=True))
        _, a, _, _ = errors(cam, ref)
        print(f"  info constant 1 deg camera-frame offset scores only {a.mean():.3f} deg (world fit absorbs most)")
        dropped = np.delete(ref, np.arange(100, 130), axis=0)
        p, a, missing, _ = errors(dropped, ref)
        ok &= check("missing frames carried forward", missing == 30, f"{missing} unmatched, {1000*p.mean():.3f} mm")
        shifted = ref.copy()
        shifted[:, 0] += 0.6
        p, _, missing, _ = errors(shifted, ref)
        ok &= check("0.6 ms timestamp shift still matches", missing == 0, f"{missing} unmatched")
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
