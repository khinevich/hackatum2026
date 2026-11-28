"""Generic kinds that let any method plug in, whatever language or machine it runs on.

  saved      import trajectory files computed elsewhere (also used automatically for methods/*/results/<name>/)
  external   run any command once per recording; it reads the input folder and writes one trajectory file
"""

import sys

from .base import kind, placeholder
from .common.geometry import read_trajectory
from .common.paths import ROOT


@kind("saved")
def saved(cfg, rec, ctx):
    """cfg: {"path": "methods/orbslam3/results/orbslam3_stereo"}  (folder with seqNN.txt, relative to the project root).
    Re-read on every run, so replacing the files is enough to update the scores."""
    f = ROOT / cfg["path"] / f"{rec.name}.txt"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found (a results folder only covers the recordings it was run on)")
    return read_trajectory(f)


@kind("external")
def external(cfg, rec, ctx):
    """Run a program per recording.
    cfg: {"command": ["python", "methods/me/run.py", "--input", "{input}", "--output", "{output}"],
          "cwd": "methods/me"  (optional, relative to the project root)}
    Placeholders: {input} folder with the five allowed input files (never trajectory.txt), {output} file the
    program must write (timestamp_ms tx ty tz qx qy qz qw, one line per frame), {seq} recording name,
    {work} scratch folder for this run, {root} project root. A command starting with "python" uses the
    bench's own interpreter (.venv), so the script sees the same packages."""
    work = ctx.workdir(cfg["_name"], rec.name)
    out = work / f"{rec.name}.txt"
    subs = {"input": rec.input_dir(), "output": out, "seq": rec.name, "work": work, "root": ROOT}
    cmd = [str(part).format(**subs) for part in cfg["command"]]
    if cmd and cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    if out.exists() and not ctx.dry_run:
        out.unlink()
    ctx.run_cmd(cmd, cwd=ROOT / cfg.get("cwd", "."), log_file=work / "log.txt")
    if ctx.dry_run:
        return placeholder(rec)
    if not out.exists():
        raise RuntimeError(f"{cfg['_name']}: the command finished but wrote no {out} (log: {work / 'log.txt'})")
    return read_trajectory(out)
