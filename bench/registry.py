"""Finds every approach: methods/<method>/approaches.json, plus one per methods/<method>/results/<name>/ folder.

Every approach has a fixed integer id ("id" in its entry), unique across all method folders including
archived.json, so an id never changes when an approach is archived or brought back. New approaches take
the next free number (`python -m bench.run --next-id`). The id is not part of the cache key.
"""

import importlib
import json
import sys

from .common.paths import METHODS, ROOT

if str(ROOT) not in sys.path:                     # so `methods` imports when run from another folder
    sys.path.insert(0, str(ROOT))


def method_folders():
    return sorted(p for p in METHODS.iterdir()
                  if p.is_dir() and (p / "__init__.py").exists() and not p.name.startswith("_"))


def _entries(path):
    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")} if path.exists() else {}


def all_ids():
    """{approach: id} over approaches.json and archived.json of every method folder; checks uniqueness."""
    ids, where = {}, {}
    for folder in method_folders():
        for f in ("approaches.json", "archived.json"):
            for name, cfg in _entries(folder / f).items():
                if "id" not in cfg:
                    continue
                i = int(cfg["id"])
                if i in where and where[i] != name:
                    raise ValueError(f"id {i} is used by both {where[i]!r} and {name!r}")
                ids[name], where[i] = i, name
    return ids


def next_id():
    ids = all_ids()
    return max(ids.values(), default=0) + 1


def load_approaches():
    """All runnable approaches by name, and the method folder each comes from."""
    from .base import KINDS, dependencies
    from . import kinds  # noqa: F401  (registers saved, external)
    all_ids()                                                     # fail early on duplicate ids
    approaches, origin = {}, {}
    for folder in method_folders():
        importlib.import_module(f"methods.{folder.name}")        # registers the folder's kinds
        entries = _entries(folder / "approaches.json")
        results = folder / "results"
        if results.is_dir():                                      # drop-in result files
            for d in sorted(p for p in results.iterdir() if p.is_dir() and any(p.glob("seq*.txt"))):
                auto = {"kind": "saved", "path": str(d.relative_to(ROOT)), "note": f"result files in {d.relative_to(ROOT)}"}
                entries[d.name] = {**auto, **entries.get(d.name, {})}   # an entry may add "id" and "note"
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


def label(name, ids=None):
    """'combo_best_v2 (24)' -- the name with its fixed id."""
    ids = all_ids() if ids is None else ids
    return f"{name} ({ids[name]})" if name in ids else name


def resolve(tokens, approaches):
    """Approach names from names or ids ('24' -> 'combo_best_v2')."""
    by_id = {i: n for n, i in all_ids().items()}
    out = []
    for t in tokens:
        if t.isdigit():
            if int(t) not in by_id:
                raise SystemExit(f"no approach with id {t}")
            out.append(by_id[int(t)])
        else:
            out.append(t)
    return out
