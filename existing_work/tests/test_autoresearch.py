"""CLI regression tests. Only the model replies are scripted; scoring uses actual Task 1 labels."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INCUMBENT = Path("experiments/submillimeter/timing/window_from_fine/acceleration")
GRAPH = Path("experiments/graph")
CAMPAIGN = "cli-test"


def read(path):
    return json.loads(path.read_text())


def task(name, parent="", min_gain=0.001):
    return {
        "family": "trajectory_prior" if name == "graph-identity" else "sensor_calibration",
        "hypothesis": name, "experiment": "Test fixture using an existing graph seed.",
        "stop_if": "Apply the preregistered numeric gate.", "parent": parent,
        "gate": {"primary": "position_rmse_mm", "min_gain": min_gain,
                 "max_position_loss_mm": 1.0, "max_angle_loss_deg": 180.0},
    }


def fixture_codex():
    fixture = Path(os.environ["RESEARCH_CLI_TEST_FIXTURE"])
    if not (fixture / "omit-usage").exists():
        print(json.dumps({"type":"turn.completed","usage":{"input_tokens":120,"cached_input_tokens":80,"output_tokens":10}}))
    payload = json.loads(sys.stdin.read().strip().splitlines()[-1])
    if "round" in payload:
        if payload["round"] == 1:
            result = {"tasks": [task("graph-identity"), task("strict-gate", min_gain=1e6)]}
        else:
            history = payload["history"]
            assert len(history) == 2 and all(row["status"] == "measured" for row in history)
            assert all(row["pooled"]["frames"] == 1203 for row in history)
            assert all(set(row["deltas"]["per_sequence"]) == {"seq08", "seq10"} for row in history)
            assert all("transfer" not in row for row in history)
            result = {"tasks": [task("finish-after-measurement", parent=history[0]["id"])]}
            if (fixture / "interrupt-once").exists():
                (fixture / "interrupt-once").unlink()
                sys.exit("scripted transient provider failure")
    else:
        name = payload["task"]["hypothesis"]
        stop = name == "finish-after-measurement"
        if stop:
            assert json.loads(payload["parent_spec"])["seed"] == "graph"
            assert payload["diagnostic_evidence"]["pooled"]["frames"] == 1203
        result = dict(kind="stop" if stop else "polynomial", seed="graph", videos=False,
                      window=3, degree=2, position_weight=0, angle_weight=0, source="",
                      reason="Scripted CLI fixture; no scientific result is presumed.")
    reply = Path(sys.argv[sys.argv.index("-o") + 1])
    reply.write_text(json.dumps(result))


class CampaignCLI(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="rs-cli-test-")
        self.addCleanup(scratch.cleanup)
        self.temp = Path(scratch.name)
        self.repo = self.temp / "task1"
        self.repo.mkdir()
        for pattern in ("*.py", "*.js", "*.mjs", "*.wasm"):
            for source in ROOT.glob(pattern):
                shutil.copyfile(source, self.repo / source.name)
        (self.repo / "research").mkdir()
        shutil.copyfile(ROOT / "research/PORTFOLIO.md", self.repo / "research/PORTFOLIO.md")
        (self.repo / "tools").mkdir()
        for name in ("run_incumbent.sh", "run_incumbent.py"):
            shutil.copyfile(ROOT / "tools" / name, self.repo / "tools" / name)
        (self.repo / "data").mkdir()
        shutil.copyfile(ROOT / "data/recording_metadata.zip", self.repo / "data/recording_metadata.zip")
        for folder in (INCUMBENT, GRAPH):
            target = self.repo / folder
            target.mkdir(parents=True)
            for source in (ROOT / folder).glob("seq??.txt"):
                shutil.copyfile(source, target / source.name)
        self.campaign = self.repo / ".work/autoresearch" / CAMPAIGN
        self.fixture = self.temp / "fixture"
        self.fixture.mkdir()
        binary = self.temp / "bin/codex"
        binary.parent.mkdir()
        binary.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
        binary.chmod(0o755)
        self.env = dict(os.environ, PATH=str(binary.parent) + os.pathsep + os.environ["PATH"],
                        RESEARCH_CLI_TEST_FIXTURE=str(self.fixture))

    def cli(self, *args, ok=True):
        process = subprocess.run([sys.executable, "autoresearch.py", *args], cwd=self.repo,
                                 env=self.env, text=True, capture_output=True, timeout=90)
        if ok:
            self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        else:
            self.assertNotEqual(process.returncode, 0, process.stdout)
        return process

    def test_model_loop_uses_real_diagnostics_and_keeps_completed_work_on_retry(self):
        (self.fixture / "interrupt-once").touch()
        interrupted = self.cli("start", CAMPAIGN, "--driver", "codex",
                               "--width", "2", "--rounds", "2", ok=False)
        self.assertIn("Codex failed", interrupted.stderr)
        first = self.campaign / "round-01"
        filenames = [p for p in first.rglob("*") if p.is_file() and p.suffix in {".json", ".txt"}]
        snapshot = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in filenames}
        self.assertTrue((first / "job-01/diagnostic.json").exists())
        partial = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertIn("round-02/planner/request.json", partial["pending"])
        self.assertEqual(len(partial["results"]), 2)
        self.cli("resume", CAMPAIGN)
        self.assertEqual(snapshot, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in snapshot})
        self.cli("start", CAMPAIGN, ok=False)
        status = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(status["final"], "finished")
        self.assertEqual(status["usage"]["calls"], 6)
        self.assertEqual(status["usage"]["uncached_input_plus_output"], 300)
        self.assertEqual(status["pending"], [])
        self.assertEqual([r["status"] for r in status["results"]], ["measured", "measured", "stopped"])
        self.assertEqual(status["shortlist"], [])
        report = read(first / "job-01/diagnostic.json")
        self.assertEqual(report["candidate"]["pooled"]["frames"], 1203)
        self.assertAlmostEqual(report["candidate"]["per_sequence"]["seq10"]["position_rmse_mm"],
                               24.942, places=3)
        self.assertAlmostEqual(report["baseline"]["per_sequence"]["seq10"]["position_rmse_mm"],
                               6.538, places=3)
        self.assertFalse(status["results"][1]["gate_pass"])
        job = first / "job-01"
        self.assertEqual(hashlib.sha256((job / "frozen.json").read_bytes()).hexdigest(),
                         read(job / "fingerprint.json")["frozen_sha256"])
        self.assertFalse((job / "poses/seq01.txt").exists())
        output = self.temp / "submission_task1_FIXTURE.zip"
        self.cli("package", CAMPAIGN, "round-01/job-02", str(output), ok=False)
        self.assertFalse(output.exists())

    def test_breadth_split_and_visual_contract_through_exchange(self):
        (self.repo / "data/dataset_extracted.zip").touch()
        self.cli("start", CAMPAIGN, "--driver", "exchange", "--rounds", "1", "--width", "2",
                 "--diagnostic", "seq03", "seq08", "seq10")
        config = read(self.campaign / "config.json")
        self.assertEqual(config["diagnostic"], ["seq03", "seq08", "seq10"])
        self.assertTrue(set(config["diagnostic"]).isdisjoint(config["transfer"]))
        self.assertEqual(len(config["transfer"]), 7)
        first = self.campaign / "round-01"
        plan = first / "planner/reply.json"
        a, b = task("strict-gate"), task("graph-identity")
        for proposals in ([a], [a, a]):
            plan.write_text(json.dumps({"tasks": proposals}))
            result = self.cli("resume", CAMPAIGN, ok=False)
            self.assertIn("distinct families", result.stderr)
        if config["environment"]["visual_backends"]:
            plan.write_text(json.dumps({"tasks": [a, b]}))
            self.assertIn("visual hypothesis", self.cli("resume", CAMPAIGN, ok=False).stderr)
        b["family"] = "stereo_geometry"
        plan.write_text(json.dumps({"tasks": [a, b]}))
        self.cli("resume", CAMPAIGN)
        spec = dict(kind="stop", seed="graph", videos=False, window=3, degree=2, position_weight=0,
                    angle_weight=0, source="", reason="Scripted exchange reply")
        (first / "job-01/author/reply.json").write_text(json.dumps(spec))
        spec["kind"] = "polynomial"
        (first / "job-02/author/reply.json").write_text(json.dumps(spec))
        self.cli("resume", CAMPAIGN)
        row = read(first / "job-02/result.json")
        self.assertEqual(row["status"], "failed")
        self.assertIn("actual stereo input", row["error"])
        self.assertFalse((first / "job-02/poses").exists())

    def test_stop_threshold_uses_observed_uncached_tokens(self):
        self.cli("start", CAMPAIGN, "--rounds", "1", "--stop-after-tokens", "50")
        snapshot = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(snapshot["usage"]["calls"], 1)
        self.assertEqual(snapshot["usage"]["uncached_input_plus_output"], 50)
        self.assertIn("token threshold", snapshot["budget_stop"]["reason"])
        self.cli("resume", CAMPAIGN)
        self.assertEqual(snapshot, json.loads(self.cli("status", CAMPAIGN).stdout))

    def test_token_threshold_blocks_second_author_and_runs_frozen_fallback(self):
        fallback = self.temp / "fallback.json"
        spec = dict(kind="polynomial", seed="graph", window=3, degree=2,
                    videos=False, source="", position_weight=0, angle_weight=0,
                    reason="Frozen fallback fixture")
        fallback.write_text(json.dumps({"tasks": [task("fallback")], "candidates": [spec]}))
        self.cli("start", CAMPAIGN, "--rounds", "1", "--width", "2",
                 "--stop-after-tokens", "120", "--fallback-plan", str(fallback))
        status = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(status["usage"]["calls"], 2)
        self.assertEqual(status["usage"]["uncached_input_plus_output"], 100)
        self.assertEqual(len(list((self.campaign / "round-01").glob("job-*/author/attempt-*.json"))), 1)
        self.assertIn("Remaining token allowance", status["budget_stop"]["reason"])
        self.assertEqual(status["final"], "finished")
        self.assertEqual([row["status"] for row in status["results"]], ["measured", "measured"])
        self.assertEqual(status["results"][-1]["id"], "round-02/job-01")
        self.assertFalse((self.campaign / "round-02/job-01/author").exists())

    def test_missing_usage_stops_new_calls(self):
        (self.fixture / "omit-usage").touch()
        self.cli("start", CAMPAIGN, "--rounds", "1")
        snapshot = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(snapshot["usage"]["calls"], 1)
        self.assertEqual(snapshot["usage"]["unmetered"], 1)
        self.assertIn("receipt unavailable", snapshot["budget_stop"]["reason"])

    def test_frozen_opening_needs_zero_calls_and_survives_resume(self):
        plan = self.temp / "opening.json"
        spec = dict(kind="polynomial", seed="graph", window=3, degree=2, videos=False,
                    source="", position_weight=0, angle_weight=0, reason="Frozen fixture")
        plan.write_text(json.dumps({"tasks":[task("graph-identity")], "candidates":[spec]}))
        self.cli("start", CAMPAIGN, "--first-plan", str(plan), "--width", "1", "--rounds", "1",
                 "--max-calls", "0", "--max-prompt-chars", "0", "--prepare-only")
        plan.unlink()
        self.assertFalse((self.campaign / "round-01").exists())
        self.cli("resume", CAMPAIGN)
        snapshot = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(snapshot["usage"]["calls"], 0)
        self.assertEqual(snapshot["results"][0]["pooled"]["frames"], 1203)
        self.assertIsNone(snapshot["budget_stop"])
        self.assertFalse(list(self.campaign.rglob("request.json")))

    def test_exchange_reservation_and_global_caps(self):
        self.cli("start", CAMPAIGN, "--driver","exchange", "--max-calls","1", "--rounds","1")
        self.cli("resume", CAMPAIGN)
        snapshot = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(snapshot["usage"]["calls"], 1)
        plan = self.campaign/"round-01/planner/reply.json"
        (plan.parent / "usage.json").write_text("{")
        plan.write_text(json.dumps({"tasks":[task("graph-identity"),task("strict-gate")]}))
        self.cli("resume", CAMPAIGN)
        snapshot = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertIn("model-call limit",snapshot["budget_stop"]["reason"])
        self.assertEqual(snapshot["usage"]["calls"], 1)
        result=self.cli("start", "too-small", "--max-prompt-chars","1")
        self.assertIn("prompt-character limit",result.stdout)
        self.assertEqual(json.loads(result.stdout)["usage"]["calls"],0)

    def test_parallel_authors_share_one_remaining_call(self):
        plan = self.temp / "plan.json"
        plan.write_text(json.dumps({"tasks": [task("graph-identity"), task("strict-gate")]}))
        self.cli("start", CAMPAIGN, "--driver", "exchange", "--first-plan", str(plan),
                 "--width", "2", "--rounds", "1", "--max-calls", "1")
        status = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertEqual(status["usage"]["calls"], 1)
        self.assertEqual(len(status["pending"]), 1)
        request = self.campaign / status["pending"][0]
        spec = dict(kind="stop", seed="graph", window=3, degree=2, videos=False,
                    source="", position_weight=0, angle_weight=0, reason="Fixture complete")
        request.with_name("reply.json").write_text(json.dumps(spec))
        self.cli("resume", CAMPAIGN)
        status = json.loads(self.cli("status", CAMPAIGN).stdout)
        self.assertIn("model-call limit", status["budget_stop"]["reason"])
        self.assertEqual(len(list(self.campaign.rglob("attempt-*.json"))), 1)

    def inject_translation_jitter(self, paths, amplitude):
        for path in paths:
            poses = np.loadtxt(path)
            poses[::2, 1] += amplitude
            poses[1::2, 1] -= amplitude
            np.savetxt(path, poses, fmt="%.12f")

    def test_evaluated_finalist_can_ship_and_edited_spec_cannot(self):
        self.inject_translation_jitter((self.repo / INCUMBENT).glob("seq??.txt"), 0.25)
        self.cli("start", CAMPAIGN, "--driver", "codex", "--width", "2", "--rounds", "2")
        final = read(self.campaign / "final.json")
        winner = "round-01/job-01"
        self.assertEqual(final["shortlist"], [winner])
        self.assertEqual(final["reports"][winner]["transfer"]["candidate"]["pooled"]["frames"], 4811)
        self.assertEqual(final["reports"][winner]["public"]["candidate"]["pooled"]["frames"], 6014)
        self.assertEqual(final["reports"][winner]["release"], "retained")
        self.assertFalse(read(self.campaign / "round-01/job-02/result.json")["gate_pass"])
        output = self.temp / "submission_task1_FIXTURE.zip"
        self.cli("package", CAMPAIGN, "round-01/job-02", str(output), ok=False)
        self.assertFalse(output.exists())
        self.cli("package", CAMPAIGN, winner, str(output))
        with ZipFile(output) as archive:
            self.assertEqual(sorted(archive.namelist()), [f"seq{i:02d}.txt" for i in range(11, 21)])
            for name in archive.namelist():
                with archive.open(name) as f:
                    actual = np.loadtxt(f)
                original = np.loadtxt(self.repo / GRAPH / name)
                np.testing.assert_allclose(actual, original, rtol=0, atol=1e-8)
        archive_bytes = output.read_bytes()
        self.cli("package", CAMPAIGN, winner, str(output), ok=False)
        self.assertEqual(output.read_bytes(), archive_bytes)
        path = self.campaign / winner / "frozen.json"
        edited = read(path)
        edited["candidate"]["degree"] = 0
        path.write_text(json.dumps(edited))
        different = self.temp / "changed.zip"
        self.cli("package", CAMPAIGN, winner, str(different), ok=False)
        self.assertFalse(different.exists())

    def test_transfer_gate_rejects_one_regression_despite_large_pooled_gain(self):
        self.inject_translation_jitter((self.repo / INCUMBENT).glob("seq??.txt"), 0.25)
        self.inject_translation_jitter([self.repo / GRAPH / "seq01.txt"], 0.60)
        self.cli("start", CAMPAIGN, "--driver", "codex", "--width", "2", "--rounds", "1")
        finalist = "round-01/job-01"
        final = read(self.campaign / "final.json")
        self.assertEqual(final["shortlist"], [finalist])
        report = final["reports"][finalist]
        self.assertLess(report["transfer"]["deltas"]["pooled"]["position_rmse_mm"], 0)
        self.assertGreater(report["transfer"]["deltas"]["per_sequence"]["seq01"]["position_rmse_mm"], 1)
        self.assertEqual(report["release"], "rejected")
        output = self.temp / "submission_task1_REGRESSION.zip"
        self.cli("package", CAMPAIGN, finalist, str(output), ok=False)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "codex":
        fixture_codex()
    else:
        unittest.main()
