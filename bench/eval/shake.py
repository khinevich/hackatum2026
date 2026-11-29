"""Shake analysis: where does the camera shake (from the IMU), and is our error there?

  python -m bench.eval.shake combo_avgpos_ew_ori
  python -m bench.eval.shake combo_avgpos_ew_ori --plot seq10 --k 3

Per recording:
  - shaky frames: gyro jitter (rotation rate faster than ~1 Hz) above k x its median; IMU only
  - our mean error on shaky frames vs the rest, and the score if shaky frames were left out
    (diagnostic only: the jury scores every frame)
  - frame-to-frame jitter of our estimate and of the reference, and how much of it the accelerometer
    cannot explain (jitter the IMU did not feel is measurement noise, not motion)
Uses the reference, so it runs on seq01-seq10 only.
"""

import argparse

import numpy as np

from ..common.data import Recording
from ..common.geometry import read_trajectory, resample, split
from ..common.imu import accel_targets, estimate_time_offset, shake
from ..common.paths import OUTPUTS, parse_seqs
from .metrics import errors, read_reference


def _jitter(rec, track, offset):
    """RMS of frame-to-frame position change of speed (mm) and its part the accelerometer cannot explain."""
    t, p, R = split(resample(track, rec.times_ms))
    target, covered, D, _ = accel_targets(rec, t, R, offset, p)
    d = D @ p
    ok = covered > 0
    return (1000 * np.sqrt((d[ok] ** 2).sum(1).mean()), 1000 * np.sqrt(((d - target)[ok] ** 2).sum(1).mean()))


def analyse(approach, seq, k):
    rec, ref = Recording(seq), read_reference(seq)
    est = read_trajectory(OUTPUTS / approach / f"{seq}.txt")
    offset = estimate_time_offset(est, rec)["offset_ms"]
    motion = shake(rec, rec.times_ms, offset)
    jit = motion["gyro_jitter_deg_s"]
    shaky = jit > k * np.median(jit)
    pe, ae, _, _ = errors(est, ref)
    keep = ~shaky
    pk, ak, _, _ = errors(est[keep], ref[keep]) if keep.sum() > 10 else (pe, ae, 0, 0)
    return {"seq": seq, "offset_ms": offset, "motion": motion, "shaky": shaky, "pos_err_mm": 1000 * pe, "ang_err_deg": ae,
            "pos_shaky": 1000 * pe[shaky].mean() if shaky.any() else np.nan, "pos_rest": 1000 * pe[keep].mean(),
            "ang_shaky": ae[shaky].mean() if shaky.any() else np.nan, "ang_rest": ae[keep].mean(),
            "pos_without": 1000 * pk.mean(), "ang_without": ak.mean(),
            "jitter_est": _jitter(rec, est, offset), "jitter_ref": _jitter(rec, ref, offset)}


def plot(r, approach, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = (Recording(r["seq"]).times_ms - Recording(r["seq"]).times_ms[0]) / 1000
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    m = r["motion"]
    ax[0].plot(t, m["speed_deg_s"], color="#4a6fa5", lw=1, label="rotation speed")
    ax[0].plot(t, m["gyro_jitter_deg_s"], color="#d1495b", lw=1, label="shake (gyro jitter)")
    ax[0].set_ylabel("deg/s")
    ax[1].plot(t, r["pos_err_mm"], color="#2e7d32", lw=1)
    ax[1].set_ylabel("position error, mm")
    ax[2].plot(t, r["ang_err_deg"], color="#6a4c93", lw=1)
    ax[2].set_ylabel("orientation error, deg")
    ax[2].set_xlabel("time, s")
    for a in ax:
        for i in np.flatnonzero(r["shaky"]):
            a.axvspan(t[i] - 0.017, t[i] + 0.017, color="#d1495b", alpha=0.15, lw=0)
        a.grid(alpha=0.3)
    ax[0].legend(loc="upper right")
    ax[0].set_title(f"{r['seq']}  {approach}: shaky frames shaded ({int(r['shaky'].sum())}); "
                    f"error on shaky frames {r['pos_shaky']:.2f} mm vs rest {r['pos_rest']:.2f} mm")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approach")
    ap.add_argument("--seqs", default="01-10")
    ap.add_argument("--k", type=float, default=3.0, help="shaky = gyro jitter above k x median")
    ap.add_argument("--plot", nargs="*", default=[], help="recordings to plot, e.g. seq10")
    args = ap.parse_args(argv)
    rows = [analyse(args.approach, s, args.k) for s in parse_seqs(args.seqs)]
    print(f"{'':6s} {'shaky':>6s} | {'position mm':^22s} | {'orientation deg':^24s} | {'frame jitter mm (not explained by IMU)':^38s}")
    print(f"{'seq':6s} {'frames':>6s} | {'shaky':>6s} {'rest':>6s} {'w/o':>7s} | {'shaky':>7s} {'rest':>7s} {'w/o':>8s} | {'ours':>17s} {'reference':>18s}")
    for r in rows:
        print(f"{r['seq']:6s} {int(r['shaky'].sum()):6d} | {r['pos_shaky']:6.2f} {r['pos_rest']:6.2f} {r['pos_without']:7.3f} | "
              f"{r['ang_shaky']:7.3f} {r['ang_rest']:7.3f} {r['ang_without']:8.4f} | "
              f"{r['jitter_est'][0]:7.2f} ({r['jitter_est'][1]:.2f})    {r['jitter_ref'][0]:7.2f} ({r['jitter_ref'][1]:.2f})")
    mean = lambda key: np.nanmean([r[key] for r in rows])
    print(f"{'mean':6s} {np.mean([r['shaky'].sum() for r in rows]):6.0f} | {mean('pos_shaky'):6.2f} {mean('pos_rest'):6.2f} "
          f"{mean('pos_without'):7.3f} | {mean('ang_shaky'):7.3f} {mean('ang_rest'):7.3f} {mean('ang_without'):8.4f} |")
    full_p = np.mean([r["pos_err_mm"].mean() for r in rows])
    full_a = np.mean([r["ang_err_deg"].mean() for r in rows])
    print(f"\nall frames: {full_p:.3f} mm / {full_a:.4f} deg;  shaky frames left out: {mean('pos_without'):.3f} mm / "
          f"{mean('ang_without'):.4f} deg  (diagnostic only, the jury scores every frame)")
    for seq in args.plot:
        r = next(x for x in rows if x["seq"] == seq)
        path = OUTPUTS / "plots" / f"shake_{args.approach}_{seq}.png"
        plot(r, args.approach, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
