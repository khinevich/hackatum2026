"""Score approaches against the reference (seq01-seq10) and compare approaches with each other.

  python -m bench.eval.evaluate ew_saved_best colmap_sfm --seqs 01-10
  python -m bench.eval.evaluate --all
  python -m bench.eval.evaluate --pairwise ew_full colmap_sfm basalt_vio_dense --seqs 01-10
  python -m bench.eval.evaluate ew_saved_best colmap_sfm --plot seq10

Writes outputs/results.csv (one row per approach x recording) and outputs/report.md.
"""

import argparse
import csv
import statistics as st
from pathlib import Path

import numpy as np

from ..common.geometry import read_trajectory
from ..common.paths import OUTPUTS, PUBLIC, parse_seqs
from .metrics import errors, official_rank, read_reference, score_recording

COLUMNS = ["approach", "seq", "pos_mean_mm", "ang_mean_deg", "pos_rmse_mm", "ang_rmse_deg", "pos_max_mm",
           "ang_max_deg", "best_scale", "orient_joint_mean_deg", "rpe1_mm", "rpe12_mm", "rpe60_mm",
           "rre1_deg", "rre12_deg", "rre60_deg", "frames", "unmatched"]


def available(name, seqs):
    return [s for s in seqs if (OUTPUTS / name / f"{s}.txt").exists()]


def score(names, seqs):
    """{approach: {seq: row}} for every approach/recording that has an output and a reference."""
    refs = {s: read_reference(s) for s in seqs if s in PUBLIC}
    table = {}
    for name in names:
        rows = {}
        for s in available(name, refs):
            rows[s] = score_recording(read_trajectory(OUTPUTS / name / f"{s}.txt"), refs[s])
        table[name] = rows
    return table


def summarize(table, seqs):
    """Averages over recordings (official: plain mean of per-recording means) + jury-style ratio score.
    Only approaches covering all requested recordings are ranked."""
    summary = {}
    for name, rows in table.items():
        if not rows:
            continue
        complete = all(s in rows for s in seqs)
        pos = st.mean(r["pos_mean_mm"] for r in rows.values())
        ang = st.mean(r["ang_mean_deg"] for r in rows.values())
        worst = max(rows, key=lambda s: rows[s]["pos_mean_mm"])
        summary[name] = {"pos": pos, "ang": ang, "n": len(rows), "complete": complete, "worst": worst,
                         "worst_pos": rows[worst]["pos_mean_mm"]}
    ranked = [n for n, v in summary.items() if v["complete"]]
    if ranked:
        bp = min(summary[n]["pos"] for n in ranked)
        ba = min(summary[n]["ang"] for n in ranked)
        for n in ranked:
            s = summary[n]
            s["score"] = 0.5 * official_rank(s["pos"], bp, 0.1) + 0.5 * official_rank(s["ang"], ba, 0.01)
    return summary


def write_outputs(table, summary, seqs):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / "results.csv"
    old = []
    if path.exists():
        with path.open() as f:
            old = [r for r in csv.DictReader(f) if r["approach"] not in table]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(old)
        for name, rows in table.items():
            for s, r in rows.items():
                w.writerow({"approach": name, "seq": s, **{k: (round(v, 5) if isinstance(v, float) else v)
                                                           for k, v in r.items()}})
    lines = ["# Bench results", "",
             "Official metric: mean error per recording, averaged over recordings. "
             "Score = jury-style 0.5*min(1,best/own) per axis, among approaches listed here.", "",
             "| Approach | Rec. | Position mm | Orientation deg | Score | Worst recording |",
             "|---|---|---|---|---|---|"]
    for name, s in sorted(summary.items(), key=lambda kv: (-kv[1].get("score", -1), kv[1]["pos"])):
        sc = f"{s['score']:.3f}" if "score" in s else "incomplete"
        lines.append(f"| {_label(name)} | {s['n']} | {s['pos']:.3f} | {s['ang']:.4f} | {sc} | {s['worst']} ({s['worst_pos']:.2f} mm) |")
    for key, label in (("pos_mean_mm", "Position error per recording (mm)"),
                       ("ang_mean_deg", "Orientation error per recording (deg)")):
        lines += ["", f"## {label}", "", "| Approach | " + " | ".join(seqs) + " |", "|---" * (len(seqs) + 1) + "|"]
        for name, rows in table.items():
            if rows:
                lines.append(f"| {_label(name)} | " + " | ".join(f"{rows[s][key]:.3f}" if s in rows else "-" for s in seqs) + " |")
    (OUTPUTS / "report.md").write_text("\n".join(lines) + "\n")


def _label(name):
    try:
        from ..registry import label
        return label(name)
    except Exception:                                  # outputs of approaches no longer defined
        return name


def print_summary(summary):
    print(f"\n{'approach (id)':32s} {'rec':>3s} {'pos mm':>8s} {'ang deg':>8s} {'score':>6s}  worst")
    for name, s in sorted(summary.items(), key=lambda kv: (-kv[1].get("score", -1), kv[1]["pos"])):
        sc = f"{s['score']:.3f}" if "score" in s else "  -  "
        print(f"{_label(name):32s} {s['n']:3d} {s['pos']:8.3f} {s['ang']:8.4f} {sc:>6s}  {s['worst']} {s['worst_pos']:.2f} mm")


def pairwise(names, seqs):
    """Agreement between approaches without any reference (same alignment as the official metric).
    Small disagreement between independent methods is a sanity signal for seq11-seq20."""
    print(f"\nMean position disagreement (mm), averaged over {len(seqs)} recordings")
    print(" " * 26 + "".join(f"{n[:12]:>13s}" for n in names))
    for a in names:
        row = []
        for b in names:
            vals = []
            for s in seqs:
                fa, fb = OUTPUTS / a / f"{s}.txt", OUTPUTS / b / f"{s}.txt"
                if fa.exists() and fb.exists():
                    p, _, _, _ = errors(read_trajectory(fa), read_trajectory(fb))
                    vals.append(1000 * p.mean())
            row.append(f"{st.mean(vals):13.3f}" if vals else f"{'-':>13s}")
        print(f"{a[:26]:26s}" + "".join(row))


def plot(names, seq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = read_reference(seq)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    t = (ref[:, 0] - ref[0, 0]) / 1000
    for n in names:
        f = OUTPUTS / n / f"{seq}.txt"
        if f.exists():
            p, a, _, _ = errors(read_trajectory(f), ref)
            ax[0].plot(t, 1000 * p, label=n, lw=1)
            ax[1].plot(t, a, label=n, lw=1)
    ax[0].set_ylabel("position error (mm)")
    ax[1].set_ylabel("orientation error (deg)")
    ax[1].set_xlabel("time (s)")
    ax[0].legend(fontsize=8)
    out = OUTPUTS / f"errors_{seq}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"plot: {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approaches", nargs="*")
    ap.add_argument("--all", action="store_true", help="every folder under outputs/")
    ap.add_argument("--seqs", default="01-10")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--plot", metavar="SEQ")
    ap.add_argument("--allow-hidden", action="store_true", help="pairwise only: include seq11-seq20")
    args = ap.parse_args(argv)
    names = args.approaches
    if any(n.isdigit() for n in names):
        from ..registry import load_approaches, resolve
        names = resolve(names, load_approaches()[0])
    if args.all:
        names = sorted(d.name for d in OUTPUTS.iterdir() if d.is_dir() and any(d.glob("seq*.txt")))
    seqs = parse_seqs(args.seqs, allow_hidden=args.allow_hidden and args.pairwise)
    if args.pairwise:
        pairwise(names, seqs)
        return
    if args.plot:
        plot(names, args.plot)
        return
    table = score(names, seqs)
    summary = summarize(table, [s for s in seqs if s in PUBLIC])
    write_outputs(table, summary, [s for s in seqs if s in PUBLIC])
    print_summary(summary)
    print(f"\nwrote {OUTPUTS / 'results.csv'} and {OUTPUTS / 'report.md'}")


if __name__ == "__main__":
    main()
