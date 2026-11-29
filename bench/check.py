"""Check trajectory files before scoring or submitting them. Reads only timestamps.csv, never the reference.

  python -m bench.check methods/orbslam3/results/orbslam3_stereo          # a folder with seqNN.txt
  python -m bench.check colmap_sfm                                       # an approach's bench output
  python -m bench.check combo_best_v2 --seqs 01-20                       # all 20 recordings, as for submission

Each file must have one line per frame: timestamp_ms tx ty tz qx qy qz qw (metres, unit quaternion,
left-camera pose, timestamps from timestamps.csv within 1 ms). A header line and # comments are allowed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from .common.data import Recording
from .common.paths import OUTPUTS, ROOT, parse_seqs


def parse(path):
    rows, bad = [], []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        parts = line.replace(",", " ").split()
        if not parts or line.lstrip().startswith("#"):
            continue
        try:
            values = [float(x) for x in parts]
        except ValueError:
            if rows:
                bad.append(i)                      # text after data started: not a header
            continue
        if len(values) != 8:
            bad.append(i)
            continue
        rows.append(values)
    return np.asarray(rows, float).reshape(-1, 8), bad


def check_file(path, rec):
    """Returns (errors, warnings) for one recording."""
    if not path.exists():
        return [f"missing {path}"], []
    data, bad = parse(path)
    errs, warns = [], []
    if bad:
        errs.append(f"{len(bad)} lines without 8 numbers (first: line {bad[0]})")
    if len(data) == 0:
        return errs + ["no poses"], warns
    if not np.isfinite(data).all():
        errs.append("NaN or infinite values")
    t = data[:, 0]
    frames = rec.times_ms
    if t.max() < frames.min() / 100:
        errs.append(f"timestamps look like seconds (max {t.max():.3f}); use milliseconds from timestamps.csv")
    if len(np.unique(t)) != len(t):
        errs.append("duplicate timestamps")
    st = np.sort(t)
    if len(st) == 1:
        nearest = np.abs(st[0] - frames)
    else:
        idx = np.clip(np.searchsorted(st, frames), 1, len(st) - 1)
        nearest = np.minimum(np.abs(st[idx] - frames), np.abs(st[idx - 1] - frames))
    missing = int((nearest > 1.0).sum())
    if missing:
        (errs if missing > 0.05 * len(frames) else warns).append(
            f"{missing}/{len(frames)} frames have no pose within 1 ms (the scorer repeats the previous pose)")
    qn = np.linalg.norm(data[:, 4:], axis=1)
    if np.abs(qn - 1).max() > 1e-3:
        warns.append(f"quaternions not unit length (norm {qn.min():.4f}–{qn.max():.4f}); the bench normalizes them")
    span = np.ptp(data[:, 1:4], axis=0).max()
    if span > 50:
        errs.append(f"positions span {span:.0f} units: millimetres instead of metres?")
    elif span < 1e-3:
        warns.append("the camera never moves")
    return errs, warns


def resolve(target):
    """Folder path, or approach name -> folder holding its seqNN.txt."""
    p = Path(target)
    if p.is_dir():
        return p
    if (ROOT / p).is_dir():
        return ROOT / p
    if (OUTPUTS / target).is_dir():
        return OUTPUTS / target
    sys.exit(f"{target}: not a folder, and outputs/{target}/ does not exist (run the approach first)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="folder with seqNN.txt files, or an approach name")
    ap.add_argument("--seqs", default="01-10")
    args = ap.parse_args(argv)
    folder = resolve(args.target)
    seqs = parse_seqs(args.seqs, allow_hidden=True)          # only timestamps are read
    failed = 0
    for seq in seqs:
        errs, warns = check_file(folder / f"{seq}.txt", Recording(seq))
        status = "FAIL" if errs else ("warn" if warns else "ok  ")
        failed += bool(errs)
        print(f"{status} {seq}" + "".join(f"\n       error: {e}" for e in errs) + "".join(f"\n       note:  {w}" for w in warns))
    print(f"\n{folder}: {len(seqs) - failed}/{len(seqs)} recordings pass")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
