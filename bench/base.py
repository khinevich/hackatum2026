"""Method registry and run context.

Each approach in approaches.json has a "kind". A kind is a function
    run(cfg: dict, rec: Recording, ctx: Context) -> (N, 8) trajectory at rec.times_ms
Refiners/combiners name other approaches in their config; ctx.get() builds those first (cached).
"""

import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from .common.geometry import read_trajectory, resample, write_trajectory
from .common.paths import OUTPUTS, WORK

KINDS = {}
ALWAYS_REBUILD = {"saved"}      # cheap imports: re-read every time so updated files are never served stale


def kind(name):
    def register(fn):
        old = KINDS.get(name)
        if old is not None and (old.__module__, old.__qualname__) != (fn.__module__, fn.__qualname__):
            raise ValueError(f"kind {name!r} is defined twice: {old.__module__} and {fn.__module__}; rename one")
        KINDS[name] = fn
        return fn
    return register


class Context:
    def __init__(self, approaches, dry_run=False, force=False, log=print):
        self.approaches = approaches
        self.dry_run = dry_run
        self.force = force
        self.log = log
        self._building = set()
        self._dry = {}

    # ---- identity / caching ----
    def config_hash(self, name):
        """Hash of an approach's config including everything it depends on."""
        cfg = {k: v for k, v in self.approaches[name].items() if k != "id"}   # the id is a label, not a setting
        deps = {d: self.config_hash(d) for d in dependencies(cfg)}
        blob = json.dumps({"cfg": cfg, "deps": deps}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def output_path(self, name, seq):
        return OUTPUTS / name / f"{seq}.txt"

    def workdir(self, name, seq):
        d = WORK / "runs" / name / seq
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get(self, name, rec):
        """Trajectory of approach `name` on recording `rec`, building it if needed."""
        if name not in self.approaches:
            raise KeyError(f"Unknown approach '{name}'")
        out = self.output_path(name, rec.name)
        meta = out.with_suffix(".json")
        h = self.config_hash(name)
        reread = self.approaches[name].get("kind") in ALWAYS_REBUILD
        if out.exists() and meta.exists() and not self.force and not reread:
            if json.loads(meta.read_text()).get("config_hash") == h:
                return read_trajectory(out)
        if self.dry_run:
            cached = self._dry.get((name, rec.name))
            if cached is not None:
                return cached
        if (name, rec.name) in self._building:
            raise RuntimeError(f"Dependency cycle at {name}")
        self._building.add((name, rec.name))
        try:
            cfg = self.approaches[name]
            fn = KINDS[cfg["kind"]]
            self.log(f"[{rec.name}] {name} ({cfg['kind']})")
            start = time.time()
            track = fn(dict(cfg, _name=name), rec, self)
            track = resample(track, rec.times_ms)          # exactly one pose per frame
            if self.dry_run:                                # never store placeholder results
                self._dry[(name, rec.name)] = track
                return track
            write_trajectory(out, track)
            meta.write_text(json.dumps({"approach": name, "config": cfg, "config_hash": h,
                                        "seconds": round(time.time() - start, 1)}, indent=2))
            return track
        finally:
            self._building.discard((name, rec.name))

    # ---- external commands ----
    def run_cmd(self, cmd, cwd=None, log_file=None, env=None):
        cmd = [str(c) for c in cmd]
        line = " ".join(shlex.quote(c) for c in cmd)
        if self.dry_run:
            self.log(f"  would run: {line}" + (f"   (in {cwd})" if cwd else ""))
            return
        self.log(f"  $ {line}")
        handle = open(log_file, "a") if log_file else None
        try:
            subprocess.run(cmd, cwd=cwd, check=True, env=env,
                           stdout=handle or None, stderr=subprocess.STDOUT if handle else None)
        finally:
            if handle:
                handle.close()

    def require(self, tool, what, hint):
        if tool is None:
            msg = f"{what} not found. {hint}"
            if self.dry_run:
                self.log(f"  MISSING: {msg}")
                return Path(what)
            raise FileNotFoundError(msg)
        return tool


def dependencies(cfg):
    deps = []
    for key in ("seed", "position", "orientation", "offset_from", "pairs_from"):
        if isinstance(cfg.get(key), str) and cfg[key] not in ("none", "zero"):
            deps.append(cfg[key])
    deps += list(cfg.get("members", []))
    return deps


def placeholder(rec):
    """Identity poses, used in --dry-run so downstream steps can print their commands."""
    n = len(rec.times_ms)
    return np.column_stack([rec.times_ms, np.zeros((n, 3)), np.tile([0, 0, 0, 1.0], (n, 1))])
