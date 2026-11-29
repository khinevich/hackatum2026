"""Run the existing work's stereo pipeline (existing_work/*.py) without modifying it.

Stages, as in existing_work/tools/run_incumbent.py:
  retrack  stereo_retrack.py         stereo VO with row (epipolar) stereo matching
  fused    bidirectional.py          forward + backward VO, averaged
  graph    pose_graph.py             SIFT keyframe pose graph
  coarse   direct_stereo_window.py   photometric refinement, keyframes every 12 frames
  fine     direct_stereo_window.py   photometric refinement, keyframes every 4 frames
  window   window_bundle.py          per-frame refinement against +-1..3 neighbours
  imu      submillimeter_timing.py   gyro orientation filter + accelerometer smoothing (their best)
Each stage output is cached, so asking for "imu" after "graph" only runs the new stages.
Their scripts read only video, IMU, timestamps and calibration (we hand them a folder with
symlinks to exactly those files).
"""

import hashlib
import json
import sys
from pathlib import Path

from bench.common.geometry import read_trajectory
from bench.common.paths import EXISTING
from bench.base import kind, placeholder

STAGES = ("retrack", "fused", "graph", "coarse", "fine", "window", "imu")


def stage_commands(data, out, seq, cfg):
    """(stage, command, output file) in order. data/seq holds the inputs."""
    f = seq + ".txt"
    src = data / seq
    coarse_it = cfg.get("coarse_iterations", 5)
    fine_it = cfg.get("fine_iterations", 3)
    return [
        ("retrack", ["stereo_retrack.py", data, out / "retrack", seq], out / "retrack/row" / f),
        ("fused", ["bidirectional.py", src, out / "retrack/row" / f, out / "fused" / f, "--stereo", "row"],
         out / "fused" / f),
        ("graph", ["pose_graph.py", src, out / "fused" / f, out / "graph" / f, "--stereo", "row"], out / "graph" / f),
        ("coarse", ["direct_stereo_window.py", src, out / "graph" / f, out / "coarse",
                    "--stride", cfg.get("coarse_stride", 12), "--iterations", coarse_it],
         out / f"coarse/level{coarse_it}" / f),
        ("fine", ["direct_stereo_window.py", src, out / f"coarse/level{coarse_it}" / f, out / "fine",
                  "--stride", cfg.get("fine_stride", 4), "--iterations", fine_it],
         out / f"fine/level{fine_it}" / f),
        ("window", ["window_bundle.py", data, out / f"fine/level{fine_it}", out / "window", seq,
                    "--levels", cfg.get("window_levels", "1,2,3")], out / "window/level1" / f),
        imu_stage(data, out, seq, cfg),
    ]


WIDE = Path(__file__).parent / "wide_offset.py"


def imu_stage(data, out, seq, cfg):
    """Their gyro + accelerometer step. With "gyro_search_ms", run it through wide_offset.py so the
    camera/IMU time offset is searched wider than their hard-coded +-15 ms (their files stay unchanged)."""
    search = cfg.get("gyro_search_ms")
    folder = out / ("imu" if search is None else f"imu_search{int(search)}")
    args = ["submillimeter_timing.py", "--dataset", data, "--initial", out / "window/level1",
            "--output", folder, "--sequences", seq]
    cmd = args if search is None else [WIDE, search, *args]
    return "imu", cmd, folder / "acceleration" / f"{seq}.txt"


@kind("existing_work")
def existing_work(cfg, rec, ctx):
    """cfg: {"stage": "graph" | ... | "imu", "python": optional interpreter path,
             "gyro_search_ms": optional, widen their camera/IMU offset search (last stage only)}"""
    stage = cfg.get("stage", "imu")
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    python = cfg.get("python", sys.executable)
    data = rec.input_dir().parent                      # bench/work/inputs (holds <seq>/ symlinks)
    # Stage cache shared by all existing_work approaches with the same stage options,
    # so "graph" and "imu" approaches reuse each other's early stages.
    options = {k: v for k, v in cfg.items() if k not in ("kind", "stage", "python", "note", "gyro_search_ms", "_name", "id")}
    tag = hashlib.sha1(json.dumps(options, sort_keys=True).encode()).hexdigest()[:8]
    out = ctx.workdir(f"_existing_work_{tag}", rec.name)
    log = out / "run.log"
    result = None
    for name, cmd, output in stage_commands(data, out, rec.name, cfg):
        if not output.exists() or ctx.force:
            ctx.run_cmd([python, "-u", *cmd], cwd=EXISTING, log_file=log)
        result = output
        if name == stage:
            break
    if ctx.dry_run:
        return placeholder(rec)
    return read_trajectory(result)
