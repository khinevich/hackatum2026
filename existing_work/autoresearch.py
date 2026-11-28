"""Coordinate bounded parallel Task 1 experiments and evaluate frozen candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
from threading import Lock
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import importlib.metadata
import importlib.util
import time
from zipfile import ZipFile

from research_data import DIAGNOSTIC, PUBLIC as PUBLIC_IDS
import research_budget as budget
from research_filter import filter_poses
from research_eval import score

ROOT = Path(__file__).resolve().parent
CAMPAIGNS = ROOT / ".work/autoresearch"
DIAG = list(DIAGNOSTIC)
PUBLIC = list(PUBLIC_IDS)
SEEDS = {
    "incumbent": ROOT / "experiments/submillimeter/timing/window_from_fine/acceleration",
    "graph": ROOT / "experiments/graph",
}
OBJECTIVE = """Recover camera-to-world poses (meters, unit xyzw) at the exact camera timestamps.
Use offline stereo, IMU, calibration and sensor-derived pose seeds. Compare position (mm) and
orientation (degrees) RMSE after one position-based rigid alignment per recording, fixed scale.
The incumbent uses bidirectional row stereo, graph optimization, direct windows and acceleration.
It scores 2.526 mm / 0.653 degrees on 6014 historically explored public frames. Development
uses the whole recordings listed in the frozen diagnostic split. Reserve its complement for final comparison;
the jury owns independent labels. Do not encode sequence IDs, per-record constants, lookup tables,
known target coordinates or reference poses. Shared routes/objects are possible. Camera/IMU
timing, rotation, geometry, robust correspondence, smoothness and new estimators are possible
directions. Return only the requested JSON. Do not open other files or invoke tools."""
MODULES = ("estimate", "evaluate", "bundle", "pose_graph", "bidirectional", "stereo_retrack",
           "direct_stereo_window", "window_bundle", "gyro_fusion", "submillimeter_timing", "score_investigation")
GATE = {"primary": ["position_rmse_mm", "orientation_rmse_deg"], "min_gain": "number",
        "max_position_loss_mm": "number", "max_angle_loss_deg": "number"}
VISUAL = {"stereo_geometry", "temporal_tracking", "global_map", "learned_matching"}
FAMILIES = ["stereo_geometry", "temporal_tracking", "global_map", "learned_matching",
            "sensor_calibration", "trajectory_prior", "other"]
TASK = {"family": FAMILIES, "hypothesis": "string", "experiment": "string", "stop_if": "string", "parent": "string"}
SPEC = {"kind": ["python", "javascript", "polynomial", "stop"], "seed": ["incumbent", "graph", "none"],
        "videos": "boolean", "window": "integer", "degree": "integer",
        "position_weight": "number", "angle_weight": "number", "source": "string", "reason": "string"}


def schema(fields):
    props = {}
    for key, val in fields.items():
        if isinstance(val, list):
            props[key] = {"type": "string", "enum": val}
        elif isinstance(val, dict):
            props[key] = val
        else:
            props[key] = {"type": val}
    return {"type": "object", "properties": props, "required": list(fields), "additionalProperties": False}


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("invocation budget expired; resume this campaign")
    return seconds


class Waiting(Exception):
    pass


class BackendError(Exception):
    pass


def ask(directory, prompt, contract, cfg, deadline, role):
    slot = budget.dispatch_lock if cfg["driver"] == "codex" else nullcontext()
    with slot:
        return request_model(directory, prompt, contract, cfg, deadline, role)


def request_model(directory, prompt, contract, cfg, deadline, role):
    directory.mkdir(parents=True, exist_ok=True)
    request = directory / "request.json"
    reply = directory / "reply.json"
    if not reply.exists():
        remaining(deadline)
        if request.is_file():
            prompt = read(request)["prompt"]
        attempt = budget.reserve(directory, cfg, prompt, role, save)
        effort = cfg["planner_effort"] if role == "planner_model" else cfg["worker_effort"]
        if not request.exists():
            save(request, {"prompt": prompt, "schema": contract, "model": cfg[role],
                           "effort": effort})
        if cfg["driver"] == "exchange":
            raise Waiting(str(request))
        with tempfile.TemporaryDirectory(prefix="rs-agent-") as tmp:
            work = Path(tmp)
            save(work / "schema.json", contract)
            cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                   "-s", "read-only", "--disable", "shell_tool", "--disable", "unified_exec",
                   "--disable", "apps", "--disable", "plugins", "--disable", "multi_agent",
                   "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"',
                   "-C", tmp, "--output-schema", str(work / "schema.json"),
                   "-o", str(work / "reply.json")]
            if cfg[role]:
                cmd += ["-m", cfg[role]]
            events = attempt.with_suffix(".jsonl")
            try:
                with (directory / "agent.log").open("ab") as log, events.open("wb") as output:
                    proc = subprocess.Popen(cmd + ["-"], stdin=subprocess.PIPE, stdout=output, stderr=log,
                                            start_new_session=True, cwd=tmp)
                    try:
                        proc.communicate(prompt.encode(), timeout=remaining(deadline))
                    finally:
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
            finally:
                budget.complete(attempt, events, save)
            if proc.returncode or not (work / "reply.json").is_file():
                raise BackendError(f"Codex failed; see {directory / 'agent.log'}")
            save(reply, read(work / "reply.json"))
    return read(reply)


def identifier(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("invalid campaign ID")
    return name


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("campaign is running in another process") from None
        yield


def code_hash():
    names = ("autoresearch.py", "research_data.py", "research_eval.py", "research_predict.py",
             "research_filter.py", "research_budget.py", "benchmark_submillimeter.py", "evaluate.py", "score_investigation.py", "check_submission.py")
    names += ("research_js.py", "research_video.py", "tools/run_incumbent.sh", "tools/run_incumbent.py")
    return {n: digest(ROOT / n) for n in set(names) | {m + ".py" for m in MODULES}}


def freeze(job, spec, contract):
    if set(spec) != set(SPEC) or spec["kind"] not in SPEC["kind"] or spec["seed"] not in SPEC["seed"]:
        raise ValueError("invalid candidate specification")
    if type(spec["videos"]) != bool or not isinstance(spec["reason"], str):
        raise ValueError("invalid candidate fields")
    if spec["kind"] == "javascript" and (not isinstance(spec["source"], str) or not 1 <= len(spec["source"]) <= 200000):
        raise ValueError("JavaScript candidate requires a source body")
    if spec["kind"] == "python":
        source = spec["source"]
        if not isinstance(source, str) or not 1 <= len(source) <= 200000:
            raise ValueError("invalid predictor source")
        compile(source, "predict.py", "exec")
        code = job / "code"
        code.mkdir(exist_ok=True)
        (code / "predict.py").write_text(source)
    if spec["kind"] == "polynomial" and (spec["seed"] == "none" or spec["videos"]):
        raise ValueError("polynomial requires a seed and no videos")
    save(job / "frozen.json", {"candidate": spec, "task": contract})
    save(job / "fingerprint.json", {"frozen_sha256": digest(job / "frozen.json")})


def frozen(job):
    if digest(job / "frozen.json") != read(job / "fingerprint.json")["frozen_sha256"]:
        raise ValueError("frozen candidate changed")
    spec = read(job / "frozen.json")["candidate"]
    if spec["kind"] == "python" and (job / "code/predict.py").read_text() != spec["source"]:
        raise ValueError("predictor differs from frozen source")
    return spec


_archive_lock = Lock()
_verified_archive = None


def verify_video_archive(identity, deadline):
    from research_data import DATA
    global _verified_archive
    if not _archive_lock.acquire(timeout=remaining(deadline)):
        raise TimeoutError("Budget expired while waiting for archive validation")
    try:
        if identity == _verified_archive:
            return
        checksum = hashlib.sha256()
        with DATA.open("rb") as source:
            while chunk := source.read(8 * 1024 * 1024):
                remaining(deadline)
                checksum.update(chunk)
        if checksum.hexdigest() != "03987780e36a5ec47606d66284c37b23f97c6b96dab0c97c055f882a1a1f62a9":
            raise ValueError("Full dataset differs from verified handoff")
        _verified_archive = identity
    finally:
        _archive_lock.release()


def checked_seed_set(poses):
    from tools.run_incumbent import ARCHIVE_SHA, CHECK, HIDDEN, baseline_hashes, parity, solver_code
    root = poses.parent
    manifest = read(root / "manifest.json")
    if (manifest.get("source") != "organizer-zip" or manifest.get("code") != solver_code()
            or manifest.get("baseline") != baseline_hashes()
            or manifest.get("metadata") != digest(ROOT / "data/recording_metadata.zip")
            or manifest.get("sequences") != [*CHECK, *HIDDEN]):
        raise ValueError("Hidden seeds must come from the matching ZIP release pipeline")
    for seq in (*CHECK, *HIDDEN):
        receipt = read(root / "receipts" / (seq + ".json"))
        if receipt.get("inputs") != ARCHIVE_SHA or receipt.get("sha256") != digest(poses / (seq + ".txt")):
            raise ValueError(f"Invalid seed receipt for {seq}")
    if not read(root / "reproduction.json").get("matched") or not parity(poses)["matched"]:
        raise ValueError("Hidden seed set did not reproduce both public controls")
    return poses


def hidden_incumbents(job, deadline):
    from research_data import DATA
    run_id = "seeds-" + hashlib.sha256(str(job.resolve()).encode()).hexdigest()[:16]
    run = ROOT / ".work/runs" / run_id
    if not (run / "submission_task1_seeds.zip").is_file():
        if not importlib.util.find_spec("cv2"):
            raise ValueError("OpenCV required to reproduce and build hidden incumbent seeds")
        cmd = [sys.executable, str(ROOT / "tools/run_incumbent.py"), str(DATA),
               run_id, "--submission", "seeds", "--resume"]
        with (job / "seed-build.log").open("ab") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
            try:
                if proc.wait(timeout=remaining(deadline)):
                    raise RuntimeError(f"Seed construction failed; see {job / 'seed-build.log'}")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    return run / "poses"


def generate(job, sequences, out, deadline, hidden_seed=None):
    from research_data import prepare
    from research_predict import predict
    spec = frozen(job)
    if spec["videos"] or (spec["seed"] == "incumbent" and hidden_seed is None and any(n not in PUBLIC for n in sequences)):
        from research_data import DATA
        stat = DATA.stat()
        verify_video_archive((stat.st_ino, stat.st_size, stat.st_mtime_ns), deadline)
    out.mkdir(parents=True, exist_ok=True)
    if spec["seed"] == "incumbent" and any(n not in PUBLIC for n in sequences):
        hidden_seed = checked_seed_set(hidden_seed or hidden_incumbents(job, deadline))
    for name in sequences:
        remaining(deadline)
        target = out / (name + ".txt")
        receipt = out / (name + ".json")
        seed = None
        if spec["seed"] != "none":
            seed_root = SEEDS[spec["seed"]]
            if name not in PUBLIC and spec["seed"] == "incumbent":
                seed_root = hidden_seed
            seed = seed_root / (name + ".txt")
            if not seed.is_file():
                raise ValueError(f"missing sensor seed {seed}")
        origin = {"frozen_sha256": digest(job / "frozen.json"), "seed_sha256": digest(seed) if seed else None}
        if target.is_file() and receipt.is_file():
            recorded = read(receipt)
            if any(recorded.get(k) != v for k, v in origin.items()):
                raise ValueError(f"prediction inputs changed for {name}; use a fresh run")
            if digest(target) == recorded["sha256"]:
                continue
        with tempfile.TemporaryDirectory(dir=job, prefix="work-") as temp:
            tmp = Path(temp)
            result = tmp / "pose.txt"
            if spec["kind"] == "polynomial":
                filter_poses(seed, result, spec)
            else:
                inputs = tmp / "inputs"
                prepare(inputs, [name], spec["videos"])
                if seed is not None:
                    shutil.copyfile(seed, inputs / name / "seed.txt")
                if spec["kind"] == "javascript":
                    from research_js import predict_js
                    predict_js(spec["source"], inputs / name, result, remaining(deadline), videos=spec["videos"])
                else:
                    code = tmp / "code"
                    code.mkdir()
                    (code / "predict.py").write_text(spec["source"])
                    for module in MODULES:
                        shutil.copyfile(ROOT / f"{module}.py", code / f"{module}.py")
                    predict(code, inputs / name, result, remaining(deadline))
            from evaluate import read_trajectory
            import numpy as np
            poses = read_trajectory(result)
            with ZipFile(ROOT / "data/recording_metadata.zip") as archive:
                with archive.open(f"dataset_extracted/{name}/timestamps.csv") as handle:
                    expected = np.loadtxt(handle, skiprows=1)
            if not np.array_equal(poses[:, 0], expected):
                raise ValueError(f"invalid frame times: {name}")
            result.replace(target)
            save(receipt, {"sha256": digest(target), **origin})


def task_context(root, index):
    rows = []
    for p in sorted(root.glob("round-*/job-*/result.json")):
        if int(p.parents[1].name[6:]) < index:
            rows.append({"id": str(p.parent.relative_to(root)), **read(p)})
    return rows


def diagnostic_intervals(directory, names):
    import numpy as np
    from benchmark_submillimeter import relative_displacements
    from evaluate import read_trajectory
    from research_eval import reference_tracks
    observations = {}
    for name, ref in reference_tracks(names).items():
        poses = read_trajectory(directory / (name + ".txt"))
        gaps = {}
        for gap in (1, 12, 60):
            diff = relative_displacements(poses, gap) - relative_displacements(ref, gap)
            err = 1000 * np.linalg.norm(diff, axis=1)
            i = int(np.argmax(err))
            gaps[str(gap)] = {"rmse_mm": float(np.sqrt(np.mean(err ** 2))),
                              "worst_frames": [i, i + gap], "max_mm": float(err[i])}
        observations[name] = gaps
    return observations


def valid_gate(gate):
    return (isinstance(gate, dict) and set(gate) == set(GATE) and gate["primary"] in GATE["primary"]
            and all(type(gate[k]) in (int, float) and math.isfinite(gate[k]) and gate[k] >= 0
                    for k in GATE if k != "primary"))


def passes(gate, deltas):
    gain = -deltas["pooled"][gate["primary"]]
    return (gain > 1e-9 and gain >= gate["min_gain"]
            and all(d["position_rmse_mm"] <= gate["max_position_loss_mm"] + 1e-9
                    and d["orientation_rmse_deg"] <= gate["max_angle_loss_deg"] + 1e-9
                    for d in deltas["per_sequence"].values()))


def changed_frames(directory, seed_name, names):
    if seed_name == "none":
        return {}
    import numpy as np
    from scipy.spatial.transform import Rotation
    from evaluate import read_trajectory
    result = {}
    for name in names:
        base = read_trajectory(SEEDS[seed_name] / (name + ".txt"))
        new = read_trajectory(directory / (name + ".txt"))
        shift = np.linalg.norm(new[:, 1:4] - base[:, 1:4], axis=1) * 1000
        angle = np.rad2deg((Rotation.from_quat(base[:, 4:]).inv() * Rotation.from_quat(new[:, 4:])).magnitude())
        result[name] = {"total": len(base), "changed": int(np.count_nonzero((shift > 1e-6) | (angle > 1e-7))),
                        "max_shift_mm": float(shift.max()), "max_turn_deg": float(angle.max())}
    return result


def worker(job, task, root, index, cfg, deadline, supplied=None):
    if (job / "result.json").exists():
        return read(job / "result.json")
    job.mkdir(parents=True, exist_ok=True)
    try:
        if supplied is not None and not (job / "fingerprint.json").exists():
            freeze(job, supplied, task)
        if not (job / "fingerprint.json").exists():
            parent = task["parent"]
            previous = ""
            if parent:
                if parent not in {row["id"] for row in task_context(root, index)}:
                    raise ValueError("parent must refer to a completed earlier trial")
                if (root / parent / "frozen.json").exists():
                    previous = json.dumps(frozen(root / parent), ensure_ascii=False)
            prompt = OBJECTIVE + """
Implement one compact candidate for the assigned hypothesis. Reuse the listed trusted Python
modules whenever their functions cover the task. Keep bespoke source under 120 lines and omit optional
diagnostics, configuration systems, and prose. If support is insufficient return kind=stop. The trusted polynomial backend fits a local
polynomial in actual timestamp, positions and SO(3) tangent rotations; window odd 3..31, degree
0..4 < window, weights 0..1. For NEW sensor-only algorithms use kind=javascript without videos: provide
function predict({times,imu,calibration,seed}) { ... return rows; } as source. times is ms per
video frame; imu rows [t_ms,ax,ay,az,gx,gy,gz], seed is null or trajectory rows as numbers.
On a verified stereo pixel path, use kind=javascript, videos=true for vision algorithms.
predict({times,imu,calibration,seed,stereo}) gets two Uint8Array planes stereo.left and stereo.right.
Index = (frame*stereo.height+y)*stereo.width+x. width/height describe sampled images; divide original
fx,fy,cx,cy by stereo.step for rectified projection. Rectified grayscale is point-sampled, not averaged.
Stereo evidence, temporal feature tracks and global cross-frame constraints are valid research directions.
Bare ECMAScript supports standard math and typed arrays, and has no disk or network bindings.
For raw video, NumPy/SciPy, or OpenCV use kind=python with a complete standalone predict.py
in source: python predict.py INPUT_DIR OUTPUT_FILE. Inputs: calibration.json, timestamps.csv, imu.csv
(timestamp_ms,ax,ay,az,gx,gy,gz in m/s^2 and deg/s), optional left/right.mp4 (rectified) and
optional seed.txt (8 columns timestamp_ms x y z qx qy qz qw). Use only declared inputs,
NumPy/SciPy or installed OpenCV. The listed Python modules are available beside predict.py.
Use output.parent for scratch and remove scratch files if needed. Never invoke donor or scoring paths. Output exactly one finite pose per original timestamp, quaternion
unit xyzw. Input folder may have any name. No training on target GT. A seed can be incumbent,
graph or none; reproducing hidden incumbent seeds costs compute. Stop if unsupported. Fill unused
fields with false, 0 or empty string as appropriate. Implement the task or justify stopping.
""" + json.dumps({"task": task, "parent_spec": previous, "environment": cfg["environment"],
                  "diagnostic_evidence": next((r for r in task_context(root, index) if r["id"] == parent),
                                              cfg["baseline_intervals"]),
                  "sensor_example": {"left":cfg["sensor_example"]["calibration"]["left"],"baseline_m":cfg["sensor_example"]["calibration"]["baseline_m"]},
                  "python_modules": list(MODULES) if "python" in cfg["environment"]["available_backends"] else []}, ensure_ascii=False)
            spec = ask(job / "author", prompt, schema(SPEC), cfg, deadline, "worker_model")
            freeze(job, spec, task)
        spec = frozen(job)
        if spec["kind"] != "stop" and spec["kind"] not in cfg["environment"]["available_backends"]:
            raise ValueError("backend unavailable: " + spec["kind"])
        if spec["kind"] == "javascript" and spec["videos"] and not cfg["environment"].get("stereo_decoder"):
            raise ValueError("No stereo decoder available for JavaScript")
        if spec["kind"] != "stop" and task["family"] in VISUAL and not spec["videos"]:
            raise ValueError("visual family needs actual stereo input")
        row = {"task": task, "kind": spec["kind"], "reason": spec["reason"]}
        if spec["kind"] != "stop":
            generate(job, cfg["diagnostic"], job / "poses", deadline)
            report = score(job / "poses", cfg["diagnostic"])
            save(job / "diagnostic.json", report)
            row.update(pooled=report["candidate"]["pooled"], deltas=report["deltas"],
                       intervals=diagnostic_intervals(job / "poses", cfg["diagnostic"]),
                       changed_from_seed=changed_frames(job / "poses", spec["seed"], cfg["diagnostic"]),
                       status="measured", gate_pass=passes(task["gate"], report["deltas"]))
        else:
            row["status"] = "stopped"
    except (Waiting, budget.BudgetExhausted, TimeoutError, BackendError, subprocess.TimeoutExpired):
        raise
    except (ValueError, RuntimeError, OSError, SyntaxError, TypeError) as exc:
        row = {"status": "failed", "task": task, "error": str(exc)[:2000]}
    save(job / "result.json", row)
    return row


def all_results(root, cfg):
    return task_context(root, cfg["rounds"] + 1 + bool(cfg.get("fallback_plan")))


def finalize(root, cfg, deadline):
    history = all_results(root, cfg)
    measured = [row for row in history if row["status"] == "measured"]
    keys = ("position_rmse_mm", "orientation_rmse_deg")
    shortlist = []
    for key in keys:
        eligible = [row for row in measured if row["gate_pass"] and row["deltas"]["pooled"][key] < -1e-9]
        if eligible:
            best = min(eligible, key=lambda row: row["pooled"][key])["id"]
            if best not in shortlist:
                shortlist.append(best)
    shortlist_file = root / "shortlist.json"
    if not shortlist_file.exists():
        save(shortlist_file, shortlist)
    if read(shortlist_file) != shortlist:
        raise ValueError("shortlist changed after freeze")
    reports = {}
    previous = read(root / "final.json")["reports"] if (root / "final.json").exists() else {}
    for name in shortlist:
        if "public" in previous.get(name, {}):
            reports[name] = previous[name]
            continue
        job = root / name
        try:
            generate(job, cfg["transfer"], job / "poses", deadline)
            reports[name] = {label: score(job / "poses", seqs)
                             for label, seqs in [("transfer", cfg["transfer"]), ("public", PUBLIC)]}
            gate = read(job / "frozen.json")["task"]["gate"]
            passed = passes(gate, reports[name]["transfer"]["deltas"])
            reports[name]["release"] = "retained" if passed else "rejected"
        except (TimeoutError, subprocess.TimeoutExpired):
            raise
        except (ValueError, OSError, RuntimeError) as error:
            reports[name] = {"error": str(error)}
    final = {"trials": len(history), "measured": len(measured), "shortlist": shortlist,
             "reports": reports, "status": "finished" if measured else "no_measured_candidates"}
    if any("error" in report for report in reports.values()):
        final["status"] = "partial"
    save(root / "final.json", final)
    return final


def planner_history(history):
    rows = []
    for result in history:
        keys = ("id", "status", "pooled", "deltas", "gate_pass", "error")
        row = {k: result[k] for k in keys if k in result}
        row.update(family=result["task"]["family"], hypothesis=result["task"]["hypothesis"])
        if result.get("changed_from_seed"):
            row["changed"] = sum(r["changed"] for r in result["changed_from_seed"].values())
        rows.append(row)
    return rows


def plan_tasks(plan, cfg, index):
    tasks = plan["tasks"]
    if not isinstance(tasks, list) or len(tasks) > cfg["width"]:
        raise ValueError("plan exceeds available slots")
    if not all(isinstance(t, dict) and set(t) == set(TASK) | {"gate"} and valid_gate(t["gate"]) and
               all(isinstance(t[k], str) for k in TASK) for t in tasks):
        raise ValueError("invalid task")
    if any(t["family"] not in FAMILIES for t in tasks):
        raise ValueError("unknown method family")
    if cfg["mode"] == "breadth" and index == 1 and cfg["width"] > 1 and tasks:
        families = {t["family"] for t in tasks}
        if len(families) < 2:
            raise ValueError("opening parallel tasks must explore distinct families")
        if cfg["environment"]["visual_backends"] and families.isdisjoint(VISUAL):
            raise ValueError("opening round with stereo available needs a visual hypothesis")
    return tasks


def campaign(root, cfg, deadline):
    for index in range(1, cfg["rounds"] + 1):
        history = task_context(root, index)
        prompt = OBJECTIVE + """
You are the coordinator. Read the portfolio and previous DIAGNOSTIC outcomes.
Use the requested campaign mode. In breadth mode start with distinct physical routes to improved pose estimates. Explicitly classify each task by family.
For two or more first-round slots include a pixel-based stereo, temporal or global-map experiment when
a decoder is available; select a second independent family. Same mechanism with a different knob is the
same family. A blocked GPU route belongs in the portfolio; never substitute IMU evidence for a GPU trial.
A filter with zero changed frames measures nonactivation, not whether the correction would help. Allocate independent experiments
to the available slots. Propose broad mechanisms, pursue evidence-backed refinements, or stop
early if budget would be wasted. Each task has hypothesis, experiment, stop_if and parent
(previous trial ID for refinement, otherwise ""). Return at most the requested number of tasks;
an empty array ends exploration. Trials use current sensor-only seeds or raw inputs; use the
supported polynomial family when adequate, JavaScript for original sensor algorithms, Python for raw video. No transfer
feedback until the shortlist freezes. Set a structured gate before evaluation: primary, min_gain in its units, maximum allowed
per-record increases in mm and degrees. This is the binding numeric STOP rule. Selection among passing tasks: lowest diagnostic position and
lowest diagnostic angle among trials improving that metric vs incumbent (max two). Explain tradeoffs.
""" + json.dumps({"round": index, "slots": cfg["width"], "history": planner_history(history), "mode": cfg["mode"], "portfolio": cfg["portfolio"], "diagnostic": cfg["diagnostic"],
                  "environment": cfg["environment"], "baseline": cfg["baseline"]["pooled"], "baseline_intervals": cfg["baseline_intervals"]}, ensure_ascii=False)
        rd = root / f"round-{index:02}"
        opening = index == 1 and cfg.get("first_plan") is not None
        if opening:
            plan = cfg["first_plan"]
        else:
            plan = ask(rd / "planner", prompt, schema({"tasks": {"type": "array", "items": schema({**TASK, "gate": schema(GATE)})}}),
                       cfg, deadline, "planner_model")
        tasks = plan_tasks(plan, cfg, index)
        candidates = plan.get("candidates", [None]*len(tasks)) if opening else [None]*len(tasks)
        if not tasks:
            break
        with ThreadPoolExecutor(max_workers=cfg["width"]) as pool:
            futures = [pool.submit(worker, rd / f"job-{j:02}", t, root, index, cfg, deadline, candidates[j-1])
                       for j, t in enumerate(tasks, 1)]
            pending = []
            exhausted = None
            for f in futures:
                try:
                    f.result()
                except Waiting as exc:
                    pending.append(str(exc))
                except budget.BudgetExhausted as exc:
                    exhausted = exc
            if pending:
                raise Waiting("\n".join(pending))
            if exhausted:
                raise exhausted


def fallback_round(root, cfg, deadline):
    plan = cfg.get("fallback_plan")
    if plan is None:
        return
    index = cfg["rounds"] + 1
    round_dir = root / f"round-{index:02}"
    with ThreadPoolExecutor(max_workers=cfg["width"]) as pool:
        pending = [pool.submit(worker, round_dir / f"job-{slot:02}", task, root,
                               index, cfg, deadline, spec)
                   for slot, (task, spec) in enumerate(zip(plan["tasks"], plan["candidates"]), 1)]
        for process in pending:
            process.result()


def load_prepared_plan(path, cfg, index, *, complete=False):
    if path is None:
        return None
    plan = read(path)
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
        raise ValueError("Prepared plan requires a tasks array")
    tasks = plan_tasks(plan, cfg, index)
    candidates = plan.get("candidates", [None] * len(tasks))
    if not isinstance(candidates, list) or len(candidates) != len(tasks):
        raise ValueError("Prepared candidates must line up with tasks")
    for task, spec in zip(tasks, candidates):
        if spec is None:
            if complete:
                raise ValueError("Each fallback task requires a frozen implementation")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            freeze(Path(tmp), spec, task)
        if spec["kind"] == "stop":
            continue
        if spec["kind"] not in cfg["environment"]["available_backends"]:
            raise ValueError("Prepared candidate backend unavailable")
        if task["family"] in VISUAL and not spec["videos"]:
            raise ValueError("Prepared visual candidate requires stereo")
    return {**plan, "candidates": candidates}


def environment():
    import importlib.util
    import numpy
    import scipy
    from research_predict import probe
    try:
        probe()
        isolation = "verified"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        isolation = str(exc)[:400]
    from research_js import probe_js
    backends = ["polynomial"]
    try:
        probe_js()
        js = "verified"
        backends.append("javascript")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        js = str(exc)[:400]
    if isolation == "verified":
        backends.append("python")
    from research_video import backend
    from research_data import DATA
    decoder = backend() if js == "verified" and DATA.is_file() else None
    opencv = importlib.util.find_spec("cv2") is not None
    visual = ["javascript"] if decoder else []
    if isolation == "verified" and opencv and DATA.is_file():
        visual.append("python")
    return {"stereo_decoder": decoder, "visual_backends": visual, "js_runtime": js,
            "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "opencv_installed": opencv,
            "python_isolation": isolation,
            "available_backends": backends}


def campaign_inputs():
    return {"metadata": digest(ROOT / "data/recording_metadata.zip"),
            "public_seeds": {name: {seq: digest(path / (seq + ".txt")) for seq in PUBLIC}
                             for name, path in SEEDS.items()}}


def status(root):
    cfg = read(root / "config.json")
    rows = all_results(root, cfg)
    pending = [str(p.relative_to(root)) for p in sorted(root.glob("round-*/**/request.json"))
               if not (p.parent / "reply.json").exists()]
    final = read(root / "final.json") if (root / "final.json").is_file() else {}
    return {"campaign": root.name, "driver": cfg["driver"], "pending": pending,
            "usage": budget.summary(root) if "max_calls" in cfg else None,
            "limits": {k:cfg[k] for k in ("max_calls","max_prompt_chars","stop_after_tokens") if k in cfg},
            "budget_stop": read(root/"budget-stop.json") if (root/"budget-stop.json").exists() else None,
            "results": [{"id": r["id"], "status": r["status"], "pooled": r.get("pooled"), "gate_pass": r.get("gate_pass"),
                         "reason": r.get("error", r.get("reason"))} for r in rows],
            "final": final.get("status"), "shortlist": final.get("shortlist")}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    new = subs.add_parser("start", help="create and launch a campaign")
    new.add_argument("--driver", choices=["codex", "exchange"], default="codex")
    new.add_argument("--diagnostic", nargs="+", choices=PUBLIC, default=DIAG, metavar="seqNN",
                     help="public recordings selected before model work; the others form the transfer set")
    new.add_argument("--mode", choices=["breadth", "focused"], default="breadth")
    new.add_argument("--prepare-only", action="store_true", help="freeze and validate inputs without starting model or predictor work")
    new.add_argument("--first-plan", type=Path, help="frozen first-round plan JSON; uses no planner call")
    new.add_argument("--fallback-plan", type=Path, help="frozen experiments to run before final scoring even if the model budget is exhausted")
    new.add_argument("--stop-after-tokens", type=int, help="stop new calls once observed uncached input plus output reaches this value; default 30000 with codex")
    new.add_argument("--max-calls", type=int, help="hard campaign cap including failed CLI attempts")
    new.add_argument("--max-prompt-chars", type=int, default=60000, help="hard campaign cap on submitted brief characters")
    new.add_argument("--planner-effort", choices=("low","medium","high"), default="low")
    new.add_argument("--worker-effort", choices=("low","medium","high"), default="low")
    new.add_argument("--rounds", type=int, default=2)
    new.add_argument("--width", type=int, default=2)
    new.add_argument("--planner-model", default="gpt-6.2-sol")
    new.add_argument("--worker-model", default="gpt-6.2-sol")
    again = subs.add_parser("resume")
    inspect = subs.add_parser("status")
    release = subs.add_parser("package", help="generate hidden poses for a frozen finalist and verify its ZIP")
    release.add_argument("id", type=identifier)
    release.add_argument("trial", help="round-NN/job-NN from shortlist")
    release.add_argument("output", type=Path)
    release.add_argument("--hidden-incumbent", type=Path,
                         help="poses dir, receipts and public controls from a verified tools/run_incumbent.py ZIP release")
    for p in (new, again, inspect, release):
        if p != release:
            p.add_argument("id", type=identifier)
        if p != inspect:
            p.add_argument("--minutes", type=float, default=60, help="wall-clock budget for this invocation")
    subs.add_parser("doctor")
    args = parser.parse_args()
    if args.action == "doctor":
        from research_data import fallback
        print(json.dumps({"environment": environment(), "codex": shutil.which("codex"),
                          "fallback": fallback(), "archive": (ROOT / "data/dataset_extracted.zip").is_file()},
                         indent=2))
        return
    root = CAMPAIGNS / args.id
    if args.action == "status":
        print(json.dumps(status(root), ensure_ascii=False, indent=2))
        return
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("minutes must be positive and finite")
    deadline = time.monotonic() + args.minutes * 60
    if args.action != "start" and not (root / "config.json").is_file():
        parser.error("unknown campaign")
    with lock(root):
        config_path = root / "config.json"
        if args.action == "start":
            if config_path.exists():
                parser.error("campaign already exists; use resume")
            if not (1 <= args.width <= 8 and 1 <= args.rounds <= 50):
                parser.error("width must be 1..8 and rounds 1..50")
            if len(set(args.diagnostic)) != len(args.diagnostic) or not 2 <= len(args.diagnostic) < len(PUBLIC):
                parser.error("choose at least two unique diagnostic recordings and reserve at least one")
            if any(x is not None and x < 0 for x in (args.max_calls, args.max_prompt_chars, args.stop_after_tokens)):
                parser.error("campaign caps must be nonnegative")
            transfer = [seq for seq in PUBLIC if seq not in args.diagnostic]
            with ZipFile(ROOT / "data/recording_metadata.zip") as archive:
                prefix = f"dataset_extracted/{args.diagnostic[0]}/"
                calibration = json.loads(archive.read(prefix + "calibration.json"))
                calibration.pop("serial_number", None)
                sample = {"calibration": calibration, "imu_header":
                          archive.read(prefix + "imu.csv").splitlines()[0].decode()}
            cfg = {"driver": args.driver, "mode": args.mode, "rounds": args.rounds, "width": args.width,
                   "planner_model": args.planner_model, "worker_model": args.worker_model,
                   "stop_after_tokens": args.stop_after_tokens if args.stop_after_tokens is not None else (30000 if args.driver == "codex" else None),
                   "max_calls":args.max_calls if args.max_calls is not None else args.rounds*(1+args.width),
                   "max_prompt_chars":args.max_prompt_chars, "planner_effort":args.planner_effort, "worker_effort":args.worker_effort,
                   "environment": environment(), "sources": code_hash(), "inputs": campaign_inputs(),
                   "portfolio": (ROOT / "research/PORTFOLIO.md").read_text(),
                   "diagnostic": args.diagnostic, "transfer": transfer,
                   "sensor_example": sample, "baseline_intervals": diagnostic_intervals(SEEDS["incumbent"], args.diagnostic),
                   "baseline": score(SEEDS["incumbent"], args.diagnostic)["baseline"]}
            cfg["first_plan"] = load_prepared_plan(args.first_plan, cfg, 1)
            cfg["fallback_plan"] = load_prepared_plan(args.fallback_plan, cfg, args.rounds + 1, complete=True)
            save(config_path, cfg)
            if args.prepare_only:
                print(json.dumps(status(root), indent=2))
                return
        else:
            cfg = read(config_path)
            versions = {pkg: importlib.metadata.version(pkg) for pkg in ("numpy", "scipy")}
            if any(cfg["environment"][k] != v for k, v in versions.items()):
                parser.error("scientific runtime changed; start a new campaign")
            if cfg["sources"] != code_hash() or cfg["inputs"] != campaign_inputs():
                parser.error("controller, evaluator or inputs changed; start a new campaign")
        if args.action == "package":
            from research_data import package, HIDDEN
            final = read(root / "final.json")
            if final["reports"].get(args.trial, {}).get("release") != "retained":
                parser.error("choose a successfully evaluated finalist")
            job = root / args.trial
            out = job / "hidden"
            generate(job, HIDDEN, out, deadline, args.hidden_incumbent)
            package(out, args.output)
            print(args.output)
            return
        if not (root / "final.json").exists() or read(root / "final.json")["status"] == "partial":
            if not (root / "budget-stop.json").exists():
                try:
                    campaign(root, cfg, deadline)
                except budget.BudgetExhausted as exc:
                    save(root / "budget-stop.json", {"reason": str(exc)})
            fallback_round(root, cfg, deadline)
            finalize(root, cfg, deadline)
        print(json.dumps(status(root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        cli()
    except Waiting as exc:
        print(f"Waiting for agent replies. Requests:\n{exc}")
    except (BackendError, OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
