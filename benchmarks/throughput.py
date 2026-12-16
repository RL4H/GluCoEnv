"""Isolated CPU/GPU throughput measurements for patient and environment pipelines.

Run ``python -m benchmarks.throughput --help``.  This file deliberately imports
only the standard library until a worker selects its backend, so the independent
Simglucose virtual environment does not need PyTorch or GluCoEnv installed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=("glucoenv", "simglucose", "legacy"), default="glucoenv")
    cli.add_argument("--reference-python", default="/workspace/.venvs/simglucose/bin/python")
    cli.add_argument("--legacy-root", type=Path, default=Path("/workspace/glucoenv-baseline"))
    cli.add_argument("--legacy-ref", default="ceee3ae96e647979af8bee80c7f3a8df0b9a88b2")
    cli.add_argument("--mode", choices=("patient", "env"), default="patient")
    cli.add_argument("--patient", default="adolescent#001")
    cli.add_argument("--n-envs", type=positive_int, default=1)
    cli.add_argument("--steps", type=positive_int, default=100)
    cli.add_argument("--warmup", type=nonnegative_int, default=5,
                     help="additional untimed steps after a separately timed cold first step")
    cli.add_argument("--repetitions", type=positive_int, default=3)
    cli.add_argument("--solver", choices=("dopri5", "rk4"), default="dopri5")
    cli.add_argument("--substeps", type=positive_int, default=32)
    cli.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--threads", type=positive_int, default=1)
    cli.add_argument("--seed", type=nonnegative_int, default=0)
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return cli


def _git(root, *arguments):
    run = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else None


def metadata(args, source_root):
    versions = {}
    for package in ("torch", "torchdiffeq", "numpy", "scipy", "simglucose", "glucoenv"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    torch_module = sys.modules.get('torch')
    math_settings = None
    if torch_module is not None:
        math_settings = {
            'float32_matmul_precision': torch_module.get_float32_matmul_precision(),
            'cuda_matmul_allow_tf32': torch_module.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch_module.backends.cudnn.allow_tf32,
            'cudnn_benchmark': torch_module.backends.cudnn.benchmark,
            'deterministic_algorithms': torch_module.are_deterministic_algorithms_enabled(),
        }
    digest = hashlib.sha256()
    simulator_root = source_root / "glucoenv"
    if args.backend == "simglucose":
        import simglucose
        simulator_root = Path(simglucose.__file__).resolve().parent
    source_files = sorted(simulator_root.rglob("*.py"))
    for path in source_files:
        digest.update(str(path.relative_to(simulator_root)).encode())
        digest.update(path.read_bytes())
    legacy_verified = None
    if args.backend == "legacy":
        benchmark_root = Path(__file__).resolve().parents[1]
        listing = subprocess.run(["git", "-C", str(benchmark_root), "ls-tree", "-r", "--name-only",
                                  args.legacy_ref, "glucoenv"], capture_output=True, text=True, check=True)
        expected = hashlib.sha256()
        for name in sorted(line for line in listing.stdout.splitlines() if line.endswith(".py")):
            content = subprocess.run(["git", "-C", str(benchmark_root), "show", f"{args.legacy_ref}:{name}"],
                                     capture_output=True, check=True).stdout
            expected.update(str(Path(name).relative_to("glucoenv")).encode())
            expected.update(content)
        legacy_verified = expected.hexdigest() == digest.hexdigest()
        if not legacy_verified:
            raise ValueError("legacy source files do not match --legacy-ref; refuse to mislabel the measured baseline")
    cpu_model = platform.processor()
    cpu_info = Path("/proc/cpuinfo")
    if not cpu_model and cpu_info.is_file():
        cpu_model = next((line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
                          if line.startswith("model name")), "unknown")
    dirty_status = _git(source_root, "status", "--porcelain")
    return {
        "python": sys.version,
        "torch_math_settings": math_settings,
        "platform": platform.platform(),
        "processor": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "versions": versions,
        "source_root": str(source_root),
        "simulator_source_root": str(simulator_root),
        "source_commit": args.legacy_ref if args.backend == "legacy" else _git(source_root, "rev-parse", "HEAD"),
        "source_dirty": None if args.backend == "legacy" or dirty_status is None else bool(dirty_status),
        "legacy_source_matches_ref": legacy_verified,
        "python_source_sha256": digest.hexdigest(),
        "worker_pid": os.getpid(),
    }


def _torch_backend(args, source_root):
    import numpy as np
    import torch

    if args.backend == "legacy":
        sys.path.insert(0, str(source_root))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from glucoenv.env.patient import T1DCohort

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch/runtime has no available CUDA device")
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if args.mode == "patient":
        import pandas as pd
        rows = pd.read_csv(source_root / "glucoenv/env/params/vpatient_params.csv")
        matches = rows.loc[rows.Name == args.patient]
        if len(matches) != 1:
            raise ValueError(f"unknown patient: {args.patient}")
        row = matches.iloc[0]
        params = [{key: torch.tensor([value], device=device, dtype=dtype)
                   for key, value in row.items() if key != "Name"}
                  for _ in range(args.n_envs)]
        kwargs = dict(device=device, params=params, n_patients=args.n_envs, seed=args.seed)
        if args.backend != "legacy":
            kwargs.update(solver=args.solver, substeps=args.substeps, dtype=dtype, compile=args.compile)
        elif args.solver != "dopri5" or args.compile:
            raise ValueError("the legacy implementation supports adaptive dopri5 without compilation")
        model = T1DCohort(**kwargs)
        basal = float(row.u2ss * row.BW / 6000)
        action = {"CHO": torch.zeros(args.n_envs, 1, device=device, dtype=dtype),
                  "insulin": torch.full((args.n_envs, 1), basal, device=device, dtype=dtype)}
        def advance():
            model.step(action)
        def finite():
            return bool(torch.isfinite(model.states).all().item())
        minutes_per_step = 1
        notes = ["No meals; patient basal insulin u2ss*BW/6000 U/min; no sensor, pump, reward, policy or reset."]
    else:
        from glucoenv import T1DEnv
        # Legacy modules mutate the global default dtype while importing.
        # Set it after importing the complete environment dependency graph.
        torch.set_default_dtype(dtype)
        options = dict(env=[args.patient], n_env=args.n_envs, env_type="eval",
                       scenario="moderate", device=str(device), seed=args.seed)
        if args.backend != "legacy":
            # The public factory forwards solver controls through keyword arguments.
            options.update(solver=args.solver, substeps=args.substeps, dtype=dtype, compile=args.compile)
        elif args.solver != "dopri5" or args.compile:
            raise ValueError("the legacy implementation supports adaptive dopri5 without compilation")
        model = T1DEnv.make(**options)
        model.scenario.meals.zero_()
        action = torch.full((args.n_envs, 1), 0.01, device=device)
        def advance():
            model.step(action)
        def finite():
            return bool(torch.isfinite(model.env.states).all().item())
        minutes_per_step = int(model.sample_time.item())
        notes = ["Full environment with GuardianRT/Insulet, no meals, fixed 0.01 U/min action.",
                 "Sensor RNG streams and reward implementations differ from Simglucose; this is a throughput profile, not trajectory parity.",
                 "Environment termination and autoreset behavior is included and can differ between implementations."]
    notes.append("Adaptive GluCoEnv uses rtol=1e-8, atol=1e-8; RK4 uses the configured fixed substeps. Native Simglucose uses different solver tolerances.")
    cuda = {}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        cuda = {"name": props.name, "total_memory_bytes": props.total_memory,
                "capability": [props.major, props.minor], "runtime": torch.version.cuda}
    def reset_memory():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    def memory():
        return {"peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None}
    return advance, finite, synchronize, reset_memory, memory, minutes_per_step, notes, cuda, torch.inference_mode


def _simglucose_backend(args):
    if args.device != "cpu" or args.compile or args.solver != "dopri5":
        raise ValueError("native Simglucose runs on CPU using its own adaptive dopri5 solver without torch.compile")
    import contextlib
    import numpy as np
    from simglucose.patient.t1dpatient import T1DPatient, Action as PatientAction
    np.random.seed(args.seed)
    if args.mode == "patient":
        patients = [T1DPatient.withName(args.patient, random_init_bg=False, seed=args.seed + i)
                    for i in range(args.n_envs)]
        actions = [PatientAction(CHO=0, insulin=float(p._params.u2ss * p._params.BW / 6000)) for p in patients]
        def advance():
            for patient, action in zip(patients, actions):
                patient.step(action)
        def finite():
            return all(np.isfinite(p.state).all() for p in patients)
        minutes_per_step = 1
        notes = ["Native sequential Simglucose patients; no meals; basal insulin u2ss*BW/6000 U/min."]
    else:
        from datetime import datetime
        from simglucose.sensor.cgm import CGMSensor
        from simglucose.actuator.pump import InsulinPump
        from simglucose.simulation.env import T1DSimEnv
        from simglucose.simulation.scenario import CustomScenario
        from simglucose.controller.base import Action
        patients = [T1DPatient.withName(args.patient, random_init_bg=False, seed=args.seed + i)
                    for i in range(args.n_envs)]
        environments = [T1DSimEnv(patient=p, sensor=CGMSensor.withName("GuardianRT", seed=args.seed + i),
                                 pump=InsulinPump.withName("Insulet"),
                                 scenario=CustomScenario(start_time=datetime(2020, 1, 1), scenario=[])) for i, p in enumerate(patients)]
        action = Action(basal=0.01, bolus=0)
        def advance():
            for environment in environments:
                environment.step(action)
        def finite():
            return all(np.isfinite(p.state).all() for p in patients)
        minutes_per_step = int(environments[0].sample_time)
        notes = ["Native sequential Simglucose full environments; GuardianRT/Insulet; no meals; 0.01 U/min basal.",
                 "Sensor RNG streams, reward and termination differ from GluCoEnv; this is not a trajectory parity test.",
                 "Simglucose always uses float64 state and its native solver tolerances; requested dtype is recorded separately."]
    integrator = patients[0]._odesolver._integrator
    notes.append(f"Native adaptive Simglucose solver tolerances: rtol={integrator.rtol}, atol={integrator.atol}; GluCoEnv Dopri5 uses rtol=atol=1e-8.")
    return advance, finite, lambda: None, lambda: None, lambda: {
        "peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None}, minutes_per_step, notes, {}, contextlib.nullcontext


def run_worker(args):
    source_root = args.legacy_root.resolve() if args.backend == "legacy" else Path(__file__).resolve().parents[1]
    started = time.perf_counter()
    parts = _simglucose_backend(args) if args.backend == "simglucose" else _torch_backend(args, source_root)
    advance, finite, synchronize, reset_memory, memory, minutes_per_step, notes, cuda, inference = parts
    synchronize()
    init_seconds = time.perf_counter() - started
    with inference():
        synchronize()
        begin = time.perf_counter()
        advance()
        synchronize()
        cold_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        for _ in range(args.warmup):
            advance()
        synchronize()
        warmup_seconds = time.perf_counter() - begin
        samples = []
        for repetition in range(args.repetitions):
            reset_memory()
            synchronize()
            cpu_begin = time.process_time()
            begin = time.perf_counter()
            for _ in range(args.steps):
                advance()
            synchronize()
            seconds = time.perf_counter() - begin
            cpu_seconds = time.process_time() - cpu_begin
            if not finite():
                raise RuntimeError(f"nonfinite physiological state in repetition {repetition}")
            transitions = args.steps * args.n_envs
            samples.append({"repetition": repetition, "seconds": seconds,
                            "process_cpu_seconds": cpu_seconds,
                            "transitions": transitions, "transitions_per_second": transitions / seconds,
                            "simulated_patient_minutes_per_second": transitions * minutes_per_step / seconds,
                            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                            **memory()})
    config = vars(args).copy()
    config.pop("worker")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    result = {"schema_version": 1, "status": "passed", "config": config,
              "effective_dtype": "float64" if args.backend == "simglucose" else args.dtype,
              "minutes_per_transition": minutes_per_step, "init_seconds": init_seconds,
              "cold_first_step_seconds": cold_seconds, "warmup_seconds": warmup_seconds,
              "repetition_state": "continuing trajectory; no reset between timed repetitions",
              "samples": samples,
              "summary": {"median_seconds": statistics.median(item["seconds"] for item in samples),
                          "median_transitions_per_second": statistics.median(item["transitions_per_second"] for item in samples),
                          "min_seconds": min(item["seconds"] for item in samples),
                          "max_seconds": max(item["seconds"] for item in samples)},
              "metadata": metadata(args, source_root), "cuda": cuda, "notes": notes}
    return result


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv=None):
    args = parser().parse_args(argv)
    if not args.worker:
        executable = args.reference_python if args.backend == "simglucose" else sys.executable
        command = [str(executable), str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]), "--worker"]
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                           MKL_NUM_THREADS=str(args.threads))
        cache = Path(tempfile.gettempdir()) / "glucoenv-benchmark-cache"
        cache.mkdir(parents=True, exist_ok=True)
        environment.setdefault("MPLBACKEND", "Agg")
        environment.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
        environment.setdefault("XDG_CACHE_HOME", str(cache))
        try:
            completed = subprocess.run(command, env=environment)
        except OSError as error:
            write_result(args.output, {"schema_version": 1, "status": "failed", "error_type": type(error).__name__, "error": str(error)})
            print(str(error), file=sys.stderr)
            return 1
        return completed.returncode
    try:
        result = run_worker(args)
    except Exception as error:
        result = {"schema_version": 1, "status": "failed", "error_type": type(error).__name__, "error": str(error)}
        write_result(args.output, result)
        print(json.dumps(result), file=sys.stderr)
        return 1
    write_result(args.output, result)
    print(json.dumps({"status": result["status"], "backend": args.backend, "mode": args.mode,
                      "output": str(args.output), **result["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
