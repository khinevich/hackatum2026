"""Evaluate a sensor-only JavaScript predictor in a fresh macOS JavaScriptCore context."""

import argparse
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


FRAMEWORK = "/System/Library/Frameworks/JavaScriptCore.framework/JavaScriptCore"
IMU_COLUMNS = ["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz"]
MIB = 1024 * 1024
SERIALIZE = """
const isArray = Array.isArray, finite = Number.isFinite, numberText = String;
const count = data.times.length;
const result = produce(data);
if (!isArray(result) || result.length !== count) throw Error("Expected one pose per frame");
let text = "";
for (let i = 0; i < count; i++) {
    const row = result[i];
    if (!isArray(row) || row.length !== 8) throw Error("Each pose must have 8 columns");
    for (let k = 0; k < 8; k++) {
        const value = row[k];
        if (!finite(value)) throw Error("Each pose column must be a finite number");
        text += numberText(value) + (k === 7 ? "\\n" : " ");
    }
}
return text;
"""


def sensor_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != columns:
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = [[float(cell) for cell in row] for row in reader]
    if not rows or any(len(row) != len(columns) or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"Invalid sensor rows in {path.name}")
    return rows


def load_inputs(inputs):
    required = {"calibration.json", "timestamps.csv", "imu.csv"}
    entries = {p.name for p in inputs.iterdir()} - {".DS_Store", "Icon\r"}
    if not required <= entries or entries - required - {"seed.txt", "left.mp4", "right.mp4"}:
        raise ValueError("Expected one sensor-only recording")
    for name in entries:
        path = inputs / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file for {name}")
    times = [row[0] for row in sensor_rows(inputs / "timestamps.csv", ["timestamp_ms"])]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Frame timestamps must increase")
    imu = sensor_rows(inputs / "imu.csv", IMU_COLUMNS)
    calibration = json.loads((inputs / "calibration.json").read_text(encoding="utf-8-sig"))
    calibration.pop("serial_number", None)
    seed = None
    if "seed.txt" in entries:
        seed = parse_poses((inputs / "seed.txt").read_text(), times)
    return dict(times=times, imu=imu, calibration=calibration, seed=seed)


def parse_poses(text, times):
    lines = text.splitlines()
    if len(lines) != len(times):
        raise ValueError(f"Expected {len(times)} pose rows, got {len(lines)}")
    rows = []
    for i, (line, expected) in enumerate(zip(lines, times)):
        row = [float(cell) for cell in line.split()]
        if (len(row) != 8 or not all(map(math.isfinite, row)) or row[0] != expected
                or abs(math.hypot(*row[4:]) - 1) > 1e-5):
            raise ValueError(f"Invalid pose, quaternion or timestamp at frame {i}")
        rows.append(row)
    return rows


def resident_size(pid):
    info = ctypes.create_string_buffer(128)
    native = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    count = native.proc_pidinfo(pid, 4, 0, info, len(info))
    if count < 16:
        raise OSError(ctypes.get_errno(), "Could not measure JavaScript worker memory")
    return int.from_bytes(info[8:16], sys.byteorder)


def evaluate_js(source, data, planes=None):
    js = ctypes.CDLL(FRAMEWORK)
    ptr = ctypes.c_void_p

    def bind(name, result, *args):
        fn = getattr(js, name)
        fn.restype, fn.argtypes = result, list(args)
        return fn

    context_new = bind("JSGlobalContextCreate", ptr, ptr)
    context_free = bind("JSGlobalContextRelease", None, ptr)
    string_new = bind("JSStringCreateWithUTF8CString", ptr, ctypes.c_char_p)
    string_free = bind("JSStringRelease", None, ptr)
    length = bind("JSStringGetLength", ctypes.c_size_t, ptr)
    chars = bind("JSStringGetCharactersPtr", ptr, ptr)
    evaluate = bind("JSEvaluateScript", ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.POINTER(ptr))
    is_string = bind("JSValueIsString", ctypes.c_bool, ptr, ptr)
    to_string = bind("JSValueToStringCopy", ptr, ptr, ptr, ctypes.POINTER(ptr))
    def read_value(ctx, value, limit):
        string = to_string(ctx, value, None)
        if not string:
            raise ValueError("JavaScript value cannot be converted to text")
        try:
            units = length(string)
            if units > limit:
                raise ValueError("JavaScript response exceeds the size limit")
            return ctypes.string_at(chars(string), 2 * units).decode("utf-16-le", errors="replace")
        finally:
            string_free(string)

    bind_planes = "data.stereo.left = __rs_left; data.stereo.right = __rs_right;" if planes else ""
    code = ('(function(data, produce) { "use strict";\n' + bind_planes + SERIALIZE +
            '\n})(' + json.dumps(data, allow_nan=False, separators=(",", ":")) +
            ', function(data) { "use strict";\n' + source + '\n;return predict(data); })')
    ctx = context_new(None)
    script = string_new(code.encode())
    try:
        error = ptr()
        if planes:
            make_array = bind("JSObjectMakeTypedArray", ptr, ptr, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ptr))
            array_bytes = bind("JSObjectGetTypedArrayBytesPtr", ptr, ptr, ptr, ctypes.POINTER(ptr))
            global_object = bind("JSContextGetGlobalObject", ptr, ptr)(ctx)
            set_property = bind("JSObjectSetProperty", None, ptr, ptr, ptr, ptr, ctypes.c_uint, ctypes.POINTER(ptr))
            size = math.prod(data["stereo"][k] for k in ("width", "height", "count"))
            for side in ("left", "right"):
                values = make_array(ctx, 3, size, ctypes.byref(error))
                if error or not values:
                    raise ValueError("Could not allocate stereo pixels")
                key = string_new(("__rs_" + side).encode())
                set_property(ctx, global_object, key, values, 0, ctypes.byref(error))
                string_free(key)
                if error:
                    raise ValueError("Could not register stereo pixels")
                address = array_bytes(ctx, values, ctypes.byref(error))
                if error or not address:
                    raise ValueError("Could not access stereo array")
                with Path(planes[side]).open("rb") as handle:
                    target = (ctypes.c_uint8 * size).from_address(address)
                    if handle.readinto(target) != size or handle.read(1):
                        raise ValueError("Stereo byte count mismatch")
        value = evaluate(ctx, script, None, None, 1, ctypes.byref(error))
        if error:
            raise ValueError(read_value(ctx, error, 2000))
        if not value or not is_string(ctx, value):
            raise ValueError("JavaScript predictor returned an invalid result")
        return read_value(ctx, value, min(8 * MIB, 256 * len(data["times"])))
    finally:
        string_free(script)
        context_free(ctx)


def predict_js(source: str, inputs: Path, output: Path, timeout: float, *, videos=False) -> None:
    if sys.platform != "darwin":
        raise RuntimeError("The JavaScript sensor backend requires macOS JavaScriptCore")
    if not isinstance(source, str) or not 1 <= len(source) <= 200000 or "\0" in source:
        raise ValueError("Expected JavaScript source up to 200000 characters without NUL")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if inputs.is_symlink() or not inputs.is_dir():
        raise ValueError("Expected a real recording directory")
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    deadline = time.monotonic() + timeout
    data = load_inputs(inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".predict-js-", dir=output.parent) as temp:
        work = Path(temp)
        payload, result, log = work / "payload.json", work / "poses.txt", work / "error.txt"
        planes = None
        if videos:
            from research_video import stereo_recording
            data["stereo"], planes = stereo_recording(inputs, work, len(data["times"]), deadline)
        with payload.open("w") as handle:
            json.dump(dict(source=source, data=data, planes=planes), handle, allow_nan=False, separators=(",", ":"))
        with payload.open("rb") as src, result.open("wb") as dst, log.open("wb") as err:
            cmd = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--worker"]
            with subprocess.Popen(cmd, cwd=work, env={"LC_ALL": "C"}, stdin=src, stdout=dst, stderr=err) as child:
                try:
                    while child.poll() is None:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise TimeoutError("JavaScript prediction exceeded its time budget")
                        try:
                            rss = resident_size(child.pid)
                        except ProcessLookupError:
                            try:
                                child.wait(timeout=min(.1, left))
                            except subprocess.TimeoutExpired:
                                raise RuntimeError("Live JavaScript worker memory unavailable")
                            break
                        if rss > 512 * MIB:
                            raise ValueError("JavaScript worker exceeded 512 MiB resident memory")
                        try:
                            child.wait(timeout=min(left, 0.05))
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
        if child.returncode:
            with log.open("rb") as handle:
                detail = handle.read(4000).decode(errors="replace").strip()
            raise ValueError(f"JavaScript worker exited {child.returncode}: {detail}")
        parse_poses(result.read_text(), data["times"])
        os.link(result, output)


def probe_js():
    with tempfile.TemporaryDirectory(prefix="rs-js-probe-") as temp:
        root = Path(temp)
        inputs = root / "seq01"
        inputs.mkdir()
        (inputs / "timestamps.csv").write_text("timestamp_ms\n1\n2\n3\n")
        (inputs / "imu.csv").write_text(",".join(IMU_COLUMNS) + "\n1,0,0,0,0,0,0\n")
        (inputs / "calibration.json").write_text('{"baseline_m": 0.05}')
        program = """
function predict({times, imu, calibration, seed}) {
    for (const api of ["require", "process", "fetch", "XMLHttpRequest", "WebSocket",
                       "ObjC", "$", "File", "Worker", "readFile", "load"]) {
        if (typeof globalThis[api] !== "undefined") throw Error("Unexpected host API " + api);
    }
    if (imu.length !== 1 || calibration.baseline_m !== .05 || seed !== null) throw Error("Bad inputs");
    return times.map(t => [t, 0, 0, 0, 0, 0, 0, 1]);
}
"""
        predict_js(program, inputs, root / "poses.txt", 10)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (8 * MIB, 8 * MIB))
            payload = json.load(sys.stdin)
            sys.stdout.write(evaluate_js(payload["source"], payload["data"], payload.get("planes")))
        except (ValueError, OSError, TypeError) as error:
            sys.exit(str(error))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--probe", required=True, action="store_true")
        parser.parse_args()
        probe_js()
        print("JavaScriptCore sensor probe passed")
