"""The matrix must never turn failed validation into successful timings."""
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.make_plan import make_plan
from experiments.run_matrix import command_for, main, run_job


class MatrixTests(unittest.TestCase):
    def test_command_uses_literal_argv(self):
        job = {"kind": "throughput", "args": {"patient": "$(touch /tmp/never);x", "compile": True}}
        argv = command_for(job, "/python", "/reference", "/output")
        self.assertIn("$(touch /tmp/never);x", argv)
        self.assertIn("--compile", argv)
        self.assertNotIn("--reference-python", command_for({"kind": "ppo", "args": {}}, "/python", "/reference", "/output"))

    def test_plans_gate_every_glucoenv_job(self):
        for profile in ("cpu-smoke", "gpu-pilot", "gpu-full"):
            plan = make_plan(profile, include_compile=True, include_convergence=True)
            seen = set()
            for job in plan["jobs"]:
                self.assertNotIn(job["id"], seen)
                self.assertTrue(set(job.get("requires", [])).issubset(seen))
                if job["kind"] == "ppo" or job["args"].get("backend") == "glucoenv":
                    self.assertTrue(job["requires"])
                seen.add(job["id"])

    def test_coarse_probes_are_opt_in(self):
        for profile in ("cpu-smoke", "gpu-pilot", "gpu-full"):
            normal = make_plan(profile)
            self.assertFalse(any(job["id"].startswith("convergence-") for job in normal["jobs"]))
            probes = make_plan(profile, include_convergence=True)
            self.assertTrue(any(job["id"].startswith("convergence-") for job in probes["jobs"]))
            self.assertTrue(all(job["args"]["substeps"] == 32 for job in normal["jobs"]
                                if job["args"].get("solver") == "rk4"))

    def test_failed_gate_blocks_dependent_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            plan.write_text(json.dumps({"jobs": [
                {"id": "gate", "kind": "reference", "args": {}},
                {"id": "timing", "kind": "throughput", "args": {}, "requires": ["gate"]},
            ]}))
            output = root / "output"
            calls = []

            def failed_run(argv, **kwargs):
                calls.append(argv)
                Path(argv[argv.index("--output") + 1]).write_text('{"status":"failed"}')
                return SimpleNamespace(returncode=0)

            arguments = ["run_matrix", "--plan", str(plan), "--output", str(output), "--reference-python", "/reference"]
            with patch("sys.argv", arguments), patch("experiments.run_matrix.run_job", failed_run):
                self.assertEqual(main(), 1)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len(calls), 1)
            self.assertEqual([job["status"] for job in manifest["jobs"]], ["failed", "blocked_by_validation"])
            self.assertEqual(manifest["status"], "failed")
            self.assertTrue((output / "source.tar.gz").is_file())

    def test_budget_marks_every_unrun_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            plan.write_text(json.dumps({"jobs": [{"id": "gate", "kind": "reference", "args": {}}]}))
            output = root / "output"
            arguments = ["run_matrix", "--plan", str(plan), "--output", str(output),
                         "--reference-python", "/reference", "--max-wall-seconds", "0.000000001"]
            with patch("sys.argv", arguments), patch("experiments.run_matrix.run_job") as runner:
                self.assertEqual(main(), 1)
            runner.assert_not_called()
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["jobs"][0]["status"], "not_run_budget")
            self.assertEqual(manifest["status"], "failed")

    def test_cuda_capacity_is_not_a_successful_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            plan.write_text(json.dumps({"jobs": [
                {"id": "small", "kind": "throughput", "args": {"device": "cuda"}, "capacity_group": "gpu"},
                {"id": "large", "kind": "throughput", "args": {"device": "cuda"}, "capacity_group": "gpu"}]}))
            output = root / "output"

            def oom_run(argv, **kwargs):
                kwargs["stdout"].write("CUDA out of memory")
                kwargs["stdout"].flush()
                return SimpleNamespace(returncode=1)

            arguments = ["run_matrix", "--plan", str(plan), "--output", str(output), "--reference-python", "/reference"]
            with patch("sys.argv", arguments), patch("experiments.run_matrix.run_job", oom_run):
                self.assertEqual(main(), 0)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual([job["status"] for job in manifest["jobs"]], ["capacity_limit", "skipped_after_capacity_limit"])

    def test_nonobject_json_does_not_abort_independent_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            plan.write_text(json.dumps({"jobs": [
                {"id": "bad", "kind": "reference", "args": {}},
                {"id": "good", "kind": "reference", "args": {}}]}))
            output = root / "output"

            def result_run(argv, **kwargs):
                path = Path(argv[argv.index("--output") + 1])
                path.write_text("[]" if path.stem == "bad" else '{"status":"passed"}')
                return SimpleNamespace(returncode=0)

            arguments = ["run_matrix", "--plan", str(plan), "--output", str(output), "--reference-python", "/reference"]
            with patch("sys.argv", arguments), patch("experiments.run_matrix.run_job", result_run):
                self.assertEqual(main(), 1)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual([job["status"] for job in manifest["jobs"]], ["failed", "passed"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Uses Linux process-state evidence")
    def test_timeout_kills_descendant_that_ignores_term(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            child = ("import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                     f"open({str(pid_path)!r},'w').write(str(os.getpid())); time.sleep(30)")
            leader = ("import subprocess,sys,time; "
                      f"subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(30)")
            with self.assertRaises(subprocess.TimeoutExpired):
                run_job([sys.executable, "-c", leader], timeout=2, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertTrue(pid_path.exists(), "The ignoring descendant must have started before timeout")
            pid = int(pid_path.read_text())
            stat = Path(f"/proc/{pid}/stat")
            deadline = time.monotonic() + 1
            while stat.exists() and stat.read_text().split()[2] != "Z" and time.monotonic() < deadline:
                time.sleep(0.01)
            if stat.exists():
                # A dead child may briefly remain a zombie until init reaps it.
                self.assertEqual(stat.read_text().split()[2], "Z")


if __name__ == "__main__":
    unittest.main()
