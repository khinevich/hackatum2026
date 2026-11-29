"""Run approaches on recordings, then score them.

  python -m bench.run --list                                           # every approach with its id
  python -m bench.run 32 15 --seqs 01-10                               # approaches by id
  python -m bench.run ew_saved_best colmap_sfm --seqs 01-10
  python -m bench.run --method colmap --seqs 01-10                     # every approach of methods/colmap/
  python -m bench.run basalt_vio_dense colmap_sfm --seqs 10 --dry-run  # print commands, run nothing
  python -m bench.run combo_best_v2 --seqs 01-10                       # builds its inputs first

Approaches come from methods/<method>/approaches.json, plus one per folder in methods/<method>/results/
(trajectory files made elsewhere). Outputs: outputs/<approach>/seqNN.txt (+ .json with config); tool files:
bench/work/. Results are cached by config hash; --force recomputes.
seq11-seq20 are refused unless --allow-hidden (final submission only).
"""

import argparse
import sys
import traceback

from .base import Context, dependencies
from .common.data import Recording
from .common.paths import PUBLIC, parse_seqs
from .eval import evaluate
from .registry import all_ids, load_approaches, method_folders, next_id, resolve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approaches", nargs="*")
    ap.add_argument("--method", action="append", default=[], help="add every approach of methods/<METHOD>/")
    ap.add_argument("--seqs", default="01-10")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the external commands without running them")
    ap.add_argument("--force", action="store_true", help="recompute even if a cached result exists")
    ap.add_argument("--allow-hidden", action="store_true", help="allow seq11-seq20 (final run only)")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--next-id", action="store_true", help="print the id to give a new approach")
    args = ap.parse_args(argv)

    if args.next_id:
        print(next_id())
        return
    approaches, origin = load_approaches()
    ids = all_ids()
    names = resolve(args.approaches, approaches)
    for m in args.method:
        found = [n for n, o in origin.items() if o == m]
        if not found:
            sys.exit(f"methods/{m}/ has no approaches (folders: {[f.name for f in method_folders()]})")
        names += [n for n in found if n not in names]
    if args.list or not names:
        for name, cfg in sorted(approaches.items(), key=lambda kv: ids.get(kv[0], 10**6)):
            deps = dependencies(cfg)
            print(f"{ids.get(name, '-'):>3} {origin[name]:14s} {name:24s} {cfg['kind']:17s} "
                  f"{('<- ' + ', '.join(deps)) if deps else '':32s} {cfg.get('note', '')}")
        return
    unknown = [a for a in names if a not in approaches]
    if unknown:
        sys.exit(f"Unknown approaches: {unknown}. See --list.")
    seqs = parse_seqs(args.seqs, allow_hidden=args.allow_hidden)
    ctx = Context(approaches, dry_run=args.dry_run, force=args.force)
    failed = []
    for seq in seqs:
        rec = Recording(seq)
        for name in names:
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
            evaluate.main([*names, "--seqs", " ".join(scored)])


if __name__ == "__main__":
    main()
