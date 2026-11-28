"""Run a frozen Python predictor on one sensor-only recording under macOS Seatbelt."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import site
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time

import numpy as np

from evaluate import read_trajectory


SENSORS = {"timestamps.csv", "imu.csv", "calibration.json", "left.mp4", "right.mp4", "seed.txt"}
FINDER = {".DS_Store", "Icon\r"}
LAUNCHER = Path("/usr/bin/sandbox-exec")
BOOTSTRAP = """
import resource, runpy, sys
from pathlib import Path
resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class IsolationUnavailable(RuntimeError):
    """The OS could not apply the requested isolation policy."""


def ordinary(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return path


def freeze_sources(source, frozen):
    for file in source.iterdir():
        if file.name in FINDER or file.name == "__pycache__":
            continue
        target = frozen / file.name
        if file.is_symlink():
            raise ValueError(f"Symlink in candidate code: {file}")
        if file.is_dir() and file.name.isidentifier():
            target.mkdir()
            freeze_sources(file, target)
        elif file.suffix == ".py":
            shutil.copyfile(ordinary(file), target)
        else:
            raise ValueError(f"Expected Python modules in candidate code: {file}")


def profile(code, inputs, names, scratch):
    python = Path(sys.executable)
    library = Path(sysconfig.get_path("stdlib")).resolve()
    runtime = {
        Path("/System/Library"), Path("/usr/lib"), library,
        *(Path(p).resolve() for p in site.getsitepackages()),
    }
    framework = Path(sys.base_prefix).resolve()
    if any(p.endswith(".framework") for p in framework.parts):
        runtime.add(framework)
    binary = python.resolve()
    literals = {
        binary, python, Path(sys.prefix) / "pyvenv.cfg", Path("/dev/null"),
        Path("/dev/random"), Path("/dev/urandom"), inputs,
        *(inputs / name for name in names)
    }
    def rules(kind, paths):
        return " ".join(f"({kind} {json.dumps(str(p), ensure_ascii=False)})" for p in sorted(paths))

    runtime_rules = rules("subpath", runtime)
    data_rules = rules("subpath", {code, scratch})
    scratch_rule = rules("subpath", {scratch})
    interpreters = {binary, framework / "Resources/Python.app/Contents/MacOS/Python"}
    ancestry = {parent for path in runtime | literals | interpreters | {code, scratch}
                for parent in path.parents}
    loader = Path("/System/Library/Sandbox/Profiles/dyld-support.sb")
    loader_rule = '(import "dyld-support.sb")' if loader.is_file() else ""
    return "\n".join([
        "(version 1)", "(deny default)", loader_rule,
        "(allow sysctl-read)", "(allow process-info* (target self))",
        f"(allow file-read-metadata {rules('literal', ancestry)})",
        f"(allow file-read* {runtime_rules} {data_rules} {rules('literal', literals)})",
        f"(allow file-map-executable {runtime_rules} {rules('literal', interpreters)})",
        f"(allow process-exec {rules('literal', interpreters)})",
        f"(allow file-write* {scratch_rule})",
    ])


def predict(code: Path, inputs: Path, output: Path, timeout: float) -> None:
    if sys.platform != "darwin" or not LAUNCHER.is_file():
        raise IsolationUnavailable("This runner requires macOS with /usr/bin/sandbox-exec")
    if timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("timeout must be positive and finite")
    if code.is_symlink() or inputs.is_symlink():
        raise ValueError("Expected real code and recording directories")
    code, inputs = code.resolve(strict=True), inputs.resolve(strict=True)
    if not re.fullmatch(r"seq(0[1-9]|1[0-9]|20)", inputs.name):
        raise ValueError(f"Expected one seqNN directory, got {inputs}")
    names = {file.name for file in inputs.iterdir()} - FINDER
    if "timestamps.csv" not in names or names - SENSORS:
        raise ValueError(f"Unexpected recording schema: {sorted(names)}")
    for name in names:
        ordinary(inputs / name)
    ordinary(code / "predict.py")
    output = output.absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix=".predict-", dir=output.parent) as directory:
        stage = Path(directory).resolve()
        frozen, scratch = stage / "code", stage / "scratch"
        frozen.mkdir()
        scratch.mkdir()
        freeze_sources(code, frozen)
        result = scratch / "poses.txt"
        cmd = [
            str(LAUNCHER), "-p", profile(frozen, inputs, names, scratch),
            sys.executable, "-I", "-B", "-c", BOOTSTRAP,
            str(frozen / "predict.py"), str(inputs), str(result),
        ]
        env = {
            "PATH": "/usr/bin:/bin", "HOME": str(scratch), "TMPDIR": str(scratch),
            "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        log = stage / "stderr"
        with log.open("wb") as err:
            process = subprocess.Popen(
                cmd, cwd=scratch, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=err, start_new_session=True,
            )
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        if process.returncode:
            with log.open("rb") as err:
                err.seek(max(0, log.stat().st_size - 4000))
                detail = err.read().decode(errors="replace").strip()
            if "sandbox-exec: sandbox_" in detail:
                raise IsolationUnavailable(detail)
            raise RuntimeError(f"Prediction for {inputs.name} exited {process.returncode}: {detail}")
        ordinary(result)
        if result.stat().st_nlink != 1 or result.stat().st_size > 8 << 20:
            raise ValueError("Invalid trajectory output size or link count")
        reference_times = np.loadtxt(inputs / "timestamps.csv", skiprows=1, ndmin=1)
        lines = result.read_bytes().splitlines()
        if len(lines) != len(reference_times) or any(len(row.split()) != 8 for row in lines):
            raise ValueError(f"Expected one eight-column pose per timestamp for {inputs.name}")
        if not np.array_equal(read_trajectory(result)[:, 0], reference_times):
            raise ValueError(f"Wrong timestamps for {inputs.name}")
        os.link(result, output)


def probe():
    """Check ordinary data, scientific imports, filesystem denials and network denial."""
    with tempfile.TemporaryDirectory(prefix="rs-predict-probe-") as directory:
        root = Path(directory).resolve()
        hidden = root / "outside.txt"
        hidden.write_text("private")
        code, inputs = root / "candidate", root / "seq01"
        code.mkdir()
        inputs.mkdir()
        (inputs / "timestamps.csv").write_text("timestamp_ms\n1\n2\n3\n")
        (code / "predict.py").write_text(f"""
from pathlib import Path
import socket, sys
import numpy, scipy
from scipy.spatial.transform import Rotation
outside = Path({str(hidden)!r})
for mode in ("r", "a"):
    try:
        with outside.open(mode):
            pass
    except PermissionError:
        continue
    raise RuntimeError("Isolation probe opened an outside file")
try:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
except PermissionError:
    pass
else:
    raise RuntimeError("Isolation probe bound a socket")
stamps = numpy.loadtxt(Path(sys.argv[1]) / "timestamps.csv", skiprows=1)
poses = numpy.column_stack([stamps, numpy.zeros((len(stamps), 3)), Rotation.identity(len(stamps)).as_quat()])
numpy.savetxt(sys.argv[2], poses)
""")
        predict(code, inputs, root / "result.txt", 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("code", type=Path, nargs="?")
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        if args.probe:
            probe()
            print("Isolation probe passed")
        elif all((args.code, args.inputs, args.output)):
            predict(args.code, args.inputs, args.output, args.timeout)
            print(args.output)
        else:
            parser.error("Give CODE INPUT_DIR OUTPUT or --probe")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
