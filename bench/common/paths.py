"""Project locations and recording-ID rules shared by every bench module."""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
METHODS = ROOT / "methods"                                          # one folder per method
DATA = Path(os.environ.get("BENCH_DATA", ROOT / "Data"))
EXISTING = ROOT / "existing_work"
OUTPUTS = Path(os.environ.get("BENCH_OUTPUTS", ROOT / "outputs"))   # trajectories + results (not in git)
WORK = Path(os.environ.get("BENCH_WORK", BENCH / "work"))           # inputs, frames, tool files (not in git)

PUBLIC = tuple(f"seq{i:02d}" for i in range(1, 11))
HIDDEN = tuple(f"seq{i:02d}" for i in range(11, 21))


def parse_seqs(spec, allow_hidden=False):
    """'01-10', '3,7,10' or 'seq03 seq10' -> ['seq01', ...]. Hidden recordings need allow_hidden."""
    names = []
    for part in spec.replace(",", " ").split():
        part = part.replace("seq", "")
        if "-" in part:
            a, b = part.split("-")
            names += [f"seq{i:02d}" for i in range(int(a), int(b) + 1)]
        else:
            names.append(f"seq{int(part):02d}")
    names = list(dict.fromkeys(names))
    bad = [n for n in names if n not in PUBLIC + HIDDEN]
    if bad:
        raise ValueError(f"Unknown recordings: {bad}")
    hidden = [n for n in names if n in HIDDEN]
    if hidden and not allow_hidden:
        raise ValueError(f"{hidden} are submission recordings. Development uses seq01-seq10; "
                         "pass --allow-hidden only for the final run.")
    return names


def find_tool(name, env=None, extra_dirs=()):
    """Locate an executable: $ENV, PATH, then extra folders (e.g. ~/.local/bin for Basalt)."""
    if env and os.environ.get(env):
        candidate = Path(os.environ[env]).expanduser()
        if candidate.is_dir():
            candidate = candidate / name
        return candidate if candidate.exists() else None
    found = shutil.which(name)
    if found:
        return Path(found)
    for folder in extra_dirs:
        candidate = Path(folder).expanduser() / name
        if candidate.exists():
            return candidate
    return None
