"""Execute an explicit experiment plan without a shell, retaining every outcome."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
MODULES = {"reference": "benchmarks.reference", "throughput": "benchmarks.throughput", "ppo": "benchmarks.ppo", "pool": "benchmarks.pool"}


def command_for(job, python, reference_python, output):
    if job["kind"] not in MODULES:
        raise ValueError(f"Unknown job kind: {job['kind']}")
    command = [str(python), "-m", MODULES[job["kind"]]]
    if job["kind"] != "ppo":
        command += ["--reference-python", str(reference_python)]
    for key, value in job["args"].items():
        if not key.replace("-", "").isalnum():
            raise ValueError(f"Invalid option name: {key}")
        if isinstance(value, bool):
            if value:
                command.append("--" + key)
        elif isinstance(value, (str, int, float)):
            command.extend(["--" + key, str(value)])
        else:
            raise ValueError(f"Unsupported option value for {key}")
    if job["kind"] == "reference" and "reference-cache" not in job["args"]:
        command.extend(["--reference-cache", str(Path(output).parent / "reference-cache")])
    return command + ["--output", str(output)]


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


def run_job(command, **kwargs):
    """Terminate the whole benchmark process group on timeout/interruption."""
    timeout = kwargs.pop("timeout")
    kwargs.pop("check", None)
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        return subprocess.CompletedProcess(command, process.wait(timeout=timeout))
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # A leader can exit while descendants ignore TERM. Kill the group even
        # if wait() already returned, so timeouts cannot leave paid work behind.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory, never overwrite a previous run")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hourly-rate", type=float, help="Optional quoted machine price; no price lookup or purchase")
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--timeout", type=float, default=3600, help="Timeout per job in seconds")
    parser.add_argument("--max-wall-seconds", type=float, help="Stop launching jobs after this runner wall-time budget")
    args = parser.parse_args()
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate < 0):
        parser.error("hourly-rate must be finite and nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if args.max_wall_seconds is not None and (not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0):
        parser.error("max-wall-seconds must be finite and positive")
    plan = json.loads(args.plan.read_text())
    jobs = plan["jobs"]
    ids = [job["id"] for job in jobs]
    if len(set(ids)) != len(ids) or any(not value or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in value) for value in ids):
        parser.error("Job IDs must be unique safe filenames")
    seen = set()
    for job in jobs:
        if not set(job.get("requires", [])).issubset(seen):
            parser.error(f"Dependencies must name earlier jobs: {job['id']}")
        seen.add(job["id"])
        command_for(job, args.python, args.reference_python, args.output / (job["id"] + ".json"))
    if args.dry_run:
        for job in jobs:
            print(json.dumps({"id": job["id"], "requires": job.get("requires", []),
                              "argv": command_for(job, args.python, args.reference_python,
                                                  args.output / (job["id"] + ".json"))}))
        return 0
    if args.output.exists():
        parser.error("Output exists; preserve prior evidence and choose a new directory")
    args.output.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    (args.output / "source.patch").write_bytes(diff)
    status = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT, text=True)
    # HEAD plus a diff omits untracked experiment code during development. Store
    # exactly the tracked/nonignored source files too, excluding ignored files.
    source_files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).split(b"\0")
    archive = args.output / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for raw_name in source_files:
            if not raw_name:
                continue
            name = os.fsdecode(raw_name)
            source = ROOT / name
            if source.is_file() and not source.is_symlink() and not source.resolve().is_relative_to(args.output.resolve()):
                stream.add(source, arcname=name, recursive=False)
    manifest = {"schema_version": 1, "status": "running", "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "commit": commit, "git_status": status, "python": str(args.python),
                "reference_python": str(args.reference_python), "platform": platform.platform(),
                "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "plan": plan, "jobs": [], "hourly_rate": args.hourly_rate, "currency": args.currency,
                "execution_limits": {"job_timeout_seconds": args.timeout, "max_wall_seconds": args.max_wall_seconds}}
    manifest_path = args.output / "manifest.json"
    write_manifest(manifest_path, manifest)
    results = {}
    capacity_limits = set()
    start = time.perf_counter()
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        for job in jobs:
            record = {"id": job["id"], "kind": job["kind"], "args": job["args"]}
            dependencies = job.get("requires", [])
            remaining = args.max_wall_seconds - (time.perf_counter() - start) if args.max_wall_seconds is not None else float("inf")
            if remaining <= 0:
                record["status"] = "not_run_budget"
            elif any(results[name] != "passed" for name in dependencies):
                record["status"] = "blocked_by_validation"
            elif job.get("capacity_group") in capacity_limits:
                record["status"] = "skipped_after_capacity_limit"
            else:
                output = args.output / (job["id"] + ".json")
                log = args.output / (job["id"] + ".log")
                command = command_for(job, args.python, args.reference_python, output)
                record.update(argv=command, log=log.name, result=output.name)
                job_start = time.perf_counter()
                print(f"Running {job['id']}", flush=True)
                with log.open("w") as stream:
                    try:
                        completed = run_job(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                            timeout=min(args.timeout, remaining), check=False)
                        record["returncode"] = completed.returncode
                        payload = json.loads(output.read_text()) if output.exists() else None
                        record["status"] = "passed" if completed.returncode == 0 and isinstance(payload, dict) and payload.get("status") == "passed" else "failed"
                        if isinstance(payload, dict):
                            record["result_status"] = payload.get("status")
                        elif payload is not None:
                            record["error"] = "Result JSON must contain an object"
                        if completed.returncode and job["args"].get("device") == "cuda":
                            diagnostic = log.read_text().lower()
                            if "out of memory" in diagnostic:
                                record["status"] = "capacity_limit"
                                if "capacity_group" in job:
                                    capacity_limits.add(job["capacity_group"])
                    except subprocess.TimeoutExpired:
                        record["status"] = "timed_out"
                    except (OSError, ValueError) as error:
                        record["status"] = "failed"
                        record["error"] = str(error)
                record["wall_seconds"] = time.perf_counter() - job_start
            results[job["id"]] = record["status"]
            manifest["jobs"].append(record)
            write_manifest(manifest_path, manifest)
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    finally:
        elapsed = time.perf_counter() - start
        manifest["elapsed_seconds"] = elapsed
        if args.hourly_rate is not None:
            manifest["estimated_run_cost"] = elapsed / 3600 * args.hourly_rate
            manifest["cost_scope"] = "Runner wall time only; excludes setup, billing minimums, storage, and transfer."
        manifest["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if manifest["status"] != "interrupted":
            bad = any(record["status"] not in {"passed", "capacity_limit", "skipped_after_capacity_limit"} for record in manifest["jobs"])
            manifest["status"] = "failed" if bad or len(manifest["jobs"]) != len(jobs) else "complete"
        write_manifest(manifest_path, manifest)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
