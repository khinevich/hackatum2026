"""Run approaches on recordings, then score them.

  python -m bench.run --list
  python -m bench.run ew_saved_best gyro_saved_best --seqs 01-10
  python -m bench.run basalt_vio colmap_ba_ew --seqs 10 --dry-run     # print commands, run nothing
  python -m bench.run combo_ew_pos_basalt_ori --seqs 01-10             # builds its inputs first

Approaches live in bench/approaches.json. Outputs: outputs/<approach>/seqNN.txt (+ .json with config),
tool files: bench/work/. Results are cached by config hash; --force recomputes.
seq11-seq20 are refused unless --allow-hidden (final submission only).
"""

import argparse
import json
import sys
import traceback

from .common.data import Recording
from .common.paths import BENCH, PUBLIC, parse_seqs
from .eval import evaluate
from .methods import basalt, colmap, existing_work, imu_orientation, simple  # noqa: F401  (register kinds)
from .methods.base import KINDS, Context, dependencies


def load_approaches():
    raw = json.loads((BENCH / "approaches.json").read_text())
    approaches = {k: v for k, v in raw.items() if not k.startswith("_")}
    for name, cfg in approaches.items():
        if cfg.get("kind") not in KINDS:
            raise ValueError(f"{name}: unknown kind {cfg.get('kind')!r}; known: {sorted(KINDS)}")
        for dep in dependencies(cfg):
            if dep not in approaches:
                raise ValueError(f"{name}: depends on unknown approach {dep!r}")
    return approaches


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approaches", nargs="*")
    ap.add_argument("--seqs", default="01-10")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the external commands without running them")
    ap.add_argument("--force", action="store_true", help="recompute even if a cached result exists")
    ap.add_argument("--allow-hidden", action="store_true", help="allow seq11-seq20 (final run only)")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)

    approaches = load_approaches()
    if args.list or not args.approaches:
        for name, cfg in approaches.items():
            deps = dependencies(cfg)
            print(f"{name:28s} {cfg['kind']:17s} {('<- ' + ', '.join(deps)) if deps else '':40s} {cfg.get('note', '')}")
        return
    unknown = [a for a in args.approaches if a not in approaches]
    if unknown:
        sys.exit(f"Unknown approaches: {unknown}. See --list.")
    seqs = parse_seqs(args.seqs, allow_hidden=args.allow_hidden)
    ctx = Context(approaches, dry_run=args.dry_run, force=args.force)
    failed = []
    for seq in seqs:
        rec = Recording(seq)
        for name in args.approaches:
            try:
                ctx.get(name, rec)
            except Exception as e:                       # keep going: one failing tool must not stop the bench
                failed.append((name, seq, repr(e)))
                print(f"[{seq}] {name} FAILED: {e}")
                if not isinstance(e, (FileNotFoundError, ValueError, RuntimeError)):
                    traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} failures:")
        for f in failed:
            print("  ", *f)
    if not args.dry_run and not args.no_eval:
        scored = [s for s in seqs if s in PUBLIC]
        if scored:
            evaluate.main([*args.approaches, "--seqs", " ".join(scored)])


if __name__ == "__main__":
    main()
