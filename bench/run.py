"""Run approaches on recordings, then score them.

  python -m bench.run --list
  python -m bench.run ew_saved_best colmap_sfm --seqs 01-10
  python -m bench.run --method colmap --seqs 01-10                     # every approach of methods/colmap/
  python -m bench.run basalt_vio_dense colmap_sfm --seqs 10 --dry-run  # print commands, run nothing
  python -m bench.run combo_avgpos_ew_ori --seqs 01-10                 # builds its inputs first

Approaches come from methods/<method>/approaches.json, plus one per folder in methods/<method>/results/
(trajectory files made elsewhere). Outputs: outputs/<approach>/seqNN.txt (+ .json with config); tool files:
bench/work/. Results are cached by config hash; --force recomputes.
seq11-seq20 are refused unless --allow-hidden (final submission only).
"""

import argparse
import importlib
import json
import sys
import traceback

from .common.paths import METHODS, PUBLIC, ROOT, parse_seqs

if str(ROOT) not in sys.path:                     # so `methods` imports when run from another folder
    sys.path.insert(0, str(ROOT))

from . import kinds  # noqa: E402,F401  (registers saved, external)
from .base import KINDS, Context, dependencies  # noqa: E402
from .common.data import Recording  # noqa: E402
from .eval import evaluate  # noqa: E402


def method_folders():
    return sorted(p for p in METHODS.iterdir()
                  if p.is_dir() and (p / "__init__.py").exists() and not p.name.startswith("_"))


def load_approaches():
    """All approaches by name, and the method folder each comes from."""
    approaches, origin = {}, {}
    for folder in method_folders():
        importlib.import_module(f"methods.{folder.name}")        # registers the folder's kinds
        f = folder / "approaches.json"
        entries = {k: v for k, v in json.loads(f.read_text()).items() if not k.startswith("_")} if f.exists() else {}
        results = folder / "results"
        if results.is_dir():                                      # drop-in result files
            for d in sorted(p for p in results.iterdir() if p.is_dir() and any(p.glob("seq*.txt"))):
                entries.setdefault(d.name, {"kind": "saved", "path": str(d.relative_to(ROOT)),
                                            "note": f"result files in {d.relative_to(ROOT)}"})
        for name, cfg in entries.items():
            if name in approaches:
                raise ValueError(f"approach {name!r} is defined in both methods/{origin[name]} and methods/{folder.name}")
            approaches[name], origin[name] = cfg, folder.name
    for name, cfg in approaches.items():
        if cfg.get("kind") not in KINDS:
            raise ValueError(f"{name}: unknown kind {cfg.get('kind')!r}; known: {sorted(KINDS)}")
        for dep in dependencies(cfg):
            if dep not in approaches:
                raise ValueError(f"{name}: depends on unknown approach {dep!r}")
    return approaches, origin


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
    args = ap.parse_args(argv)

    approaches, origin = load_approaches()
    names = list(args.approaches)
    for m in args.method:
        found = [n for n, o in origin.items() if o == m]
        if not found:
            sys.exit(f"methods/{m}/ has no approaches (folders: {[f.name for f in method_folders()]})")
        names += [n for n in found if n not in names]
    if args.list or not names:
        for name, cfg in approaches.items():
            deps = dependencies(cfg)
            print(f"{origin[name]:14s} {name:24s} {cfg['kind']:17s} {('<- ' + ', '.join(deps)) if deps else '':32s} {cfg.get('note', '')}")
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
