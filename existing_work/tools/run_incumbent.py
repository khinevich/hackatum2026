"""Reproduce the stereo/IMU incumbent and build a checked hidden submission on Windows or POSIX."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy

from check_submission import check_submission
from evaluate import read_trajectory
from research_data import HIDDEN, SENSORS, MOVIES, package
from research_eval import INCUMBENT, score

CHECK = ("seq03", "seq10")
ARCHIVE_SHA = "03987780e36a5ec47606d66284c37b23f97c6b96dab0c97c055f882a1a1f62a9"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        json.dump(data, temp, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(path)


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stages(data, out, seq):
    source = data / seq
    filename = seq + ".txt"
    return [
        ["stereo_retrack.py", data, out/"retrack", seq],
        ["bidirectional.py", source, out/"retrack/row"/filename, out/"fused"/filename, "--stereo", "row"],
        ["pose_graph.py", source, out/"fused"/filename, out/"graph"/filename, "--stereo", "row"],
        ["direct_stereo_window.py", source, out/"graph"/filename, out/"coarse", "--stride", "12", "--iterations", "5"],
        ["direct_stereo_window.py", source, out/"coarse/level5"/filename, out/"fine", "--stride", "4", "--iterations", "3"],
        ["window_bundle.py", data, out/"fine/level3", out/"window", seq, "--levels", "1,2,3"],
        ["submillimeter_timing.py", "--dataset", data, "--initial", out/"window/level1",
         "--output", out/"imu"/seq, "--sequences", seq],
    ]


def run_solver(seq, data, stages_root, poses, log):
    out = Path(mkdtemp(prefix=seq+"-", dir=stages_root))
    filename = seq + ".txt"
    expected = np.loadtxt(data/seq/"timestamps.csv", skiprows=1)
    start = time.monotonic()
    timings = []
    for args in stages(data, out, seq):
        stage_start = time.monotonic()
        print(f"{seq} {args[0]}", flush=True)
        log.write(f"\n{seq} {args[0]}\n")
        log.flush()
        subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT, stdout=log, stderr=log, check=True)
        timings.append({"stage": args[0], "seconds": time.monotonic()-stage_start})
    result = out/"imu"/seq/"acceleration"/filename
    if not np.array_equal(read_trajectory(result)[:, 0], expected):
        raise ValueError(f"{seq}: timestamps disagree")
    target = poses/filename
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp, result.open("rb") as src:
        shutil.copyfileobj(src, temp)
    Path(temp.name).replace(target)
    return {"sha256": sha(target), "frames": len(expected), "seconds": time.monotonic()-start,
            "attempt": out.name, "stages": timings}


def parity(poses):
    report = score(poses, list(CHECK))
    violations = []
    for name in CHECK:
        ref = report["baseline"]["per_sequence"][name]
        candidate = report["candidate"]["per_sequence"][name]
        for key, floor in (("position_rmse_mm", .05), ("orientation_rmse_deg", .01)):
            limit = max(floor, .05 * ref[key])
            if abs(candidate[key] - ref[key]) > limit:
                violations.append({"sequence": name, "metric": key, "limit": limit})
    return {"matched": not violations, "violations": violations, "report": report}


def solver_code():
    return {p.name: sha(p) for p in [Path(__file__).resolve(), *(ROOT/n for n in (
                  "estimate.py", "evaluate.py", "bundle.py", "pose_graph.py", "bidirectional.py", "stereo_retrack.py",
                  "direct_stereo_window.py", "window_bundle.py", "gyro_fusion.py", "submillimeter_timing.py",
                  "score_investigation.py", "check_submission.py", "research_data.py", "research_eval.py"))]}


def baseline_hashes():
    return {seq: sha(INCUMBENT / (seq + ".txt")) for seq in CHECK}


def run(args):
    import cv2
    source = args.dataset.resolve(strict=True)
    archive = source.is_file()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        raise ValueError("Use an alphanumeric run ID, dash or underscore")
    if args.submission is not None:
        if args.sequences or not re.fullmatch(r"[\w -]{1,64}", args.submission):
            raise ValueError("Submission mode takes a filename-safe team name and selects its own recordings")
        sequences = list(CHECK) + list(HIDDEN)
    else:
        sequences = args.sequences
        if not sequences or len(set(sequences)) != len(sequences) or any(
                not re.fullmatch(r"seq(0[1-9]|1[0-9]|20)", seq) for seq in sequences):
            raise ValueError("Supply distinct seq01..seq20 names or --submission TEAM")
    record = {"source": "organizer-zip" if archive else str(source),
              "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
              "submission": args.submission, "sequences": sequences,
              "metadata": sha(ROOT/"data/recording_metadata.zip"),
              "baseline": baseline_hashes(),
              "code": solver_code()}
    if archive and sha(source) != ARCHIVE_SHA:
        raise ValueError("Dataset does not match organizer archive SHA-256")
    out = ROOT/".work/runs"/args.run_id
    out.mkdir(parents=True, exist_ok=args.resume)
    with exclusive(out/"runner.lock"), (out/"run.log").open("a", encoding="utf-8") as log:
        manifest = out/"manifest.json"
        if manifest.exists() and record != json.loads(manifest.read_text()):
            raise ValueError("Inputs, source code, environment or selected recordings changed; choose a new run ID")
        write_json(manifest, record)
        (out/"poses").mkdir(exist_ok=True)
        (out/"receipts").mkdir(exist_ok=True)
        (out/"stages").mkdir(exist_ok=True)
        for seq in sequences:
            receipt = out/"receipts"/(seq+".json")
            target = out/"poses"/(seq+".txt")
            inputs = ARCHIVE_SHA if archive else {n: sha(source/seq/n) for n in SENSORS + MOVIES}
            old = json.loads(receipt.read_text()) if receipt.exists() else {}
            if old and old["inputs"] != inputs:
                raise ValueError(f"{seq}: input changed since earlier attempt")
            if not (target.exists() and old.get("sha256") == sha(target)):
                with TemporaryDirectory(dir=out, prefix="recording-") as tmp:
                    data = Path(tmp)
                    dest = data/seq
                    dest.mkdir()
                    if archive:
                        with ZipFile(source) as zipped:
                            for n in SENSORS + MOVIES:
                                with zipped.open(f"dataset_extracted/{seq}/{n}") as src, (dest/n).open("wb") as dst:
                                    shutil.copyfileobj(src, dst)
                    else:
                        for n in SENSORS + MOVIES:
                            shutil.copyfile(source/seq/n, dest/n)
                            if sha(dest/n) != inputs[n]:
                                raise ValueError(f"{seq}/{n}: input changed while preparing recording")
                    row = run_solver(seq, data, out/"stages", out/"poses", log)
                write_json(receipt, {"inputs": inputs, **row})
            if args.submission and seq == CHECK[-1]:
                verdict = parity(out/"poses")
                write_json(out/"reproduction.json", verdict)
                if not verdict["matched"]:
                    raise ValueError("Public reproduction differs from the handoff; inspect reproduction.json before using hidden poses")
        if args.submission:
            output = out/f"submission_task1_{args.submission}.zip"
            if output.exists():
                check_submission(output, ROOT/"data/recording_metadata.zip")
                with ZipFile(output) as packed:
                    if any(packed.read(seq+".txt") != (out/"poses"/(seq+".txt")).read_bytes() for seq in HIDDEN):
                        raise ValueError("Existing ZIP differs from current poses")
            else:
                package(out/"poses", output)
            print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("sequences", nargs="*")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--submission", metavar="TEAM")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
