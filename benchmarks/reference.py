"""Compare deterministic, minute-resolution patient trajectories with Simglucose.

The reference runs in a separate interpreter. No CGM noise, pump quantisation,
controller policy, random meals or automatic episode resets are compared here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PATIENT_FILE = ROOT / "glucoenv/env/params/vpatient_params.csv"
PROTOCOLS = ("basal", "meal", "challenge")
STATES = [f"x0_{i:2d}" for i in range(1, 14)]


def patient_rows(path=PATIENT_FILE):
    with Path(path).open(newline="") as stream:
        return {row["Name"]: row for row in csv.DictReader(stream)}


def selected_subjects(value, rows):
    subjects = list(rows) if value == "all" else value.split(",")
    if not subjects or len(subjects) != len(set(subjects)) or any(s not in rows for s in subjects):
        raise ValueError("subjects must be all or unique comma-separated canonical patient names")
    return subjects


def prescribed_inputs(rows, subjects, protocol, minutes):
    """CHO is announced grams; insulin is U/min; patients consume at 5 g/min."""
    import numpy as np

    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol}")
    cho = np.zeros((minutes, len(subjects)), dtype=np.float64)
    basal = np.asarray([float(rows[s]["u2ss"]) * float(rows[s]["BW"]) / 6000 for s in subjects])
    insulin = np.broadcast_to(basal, cho.shape).copy()
    if protocol != "basal":
        meals = [(30, 45), (360, 70), (720, 80)]
        if protocol == "challenge":
            meals += [(35, 10), (1080, 20)]
        for minute, grams in meals:
            if minute < minutes:
                cho[minute, :] += grams
    if protocol == "challenge":
        insulin[60:min(80, minutes), :] += 0.02
        insulin[800:min(820, minutes), :] *= 0.5
    return cho, insulin


def trajectory_metrics(actual, reference, vg):
    import numpy as np

    if actual.shape != reference.shape or actual.ndim != 3 or actual.shape[-1] != 13:
        raise ValueError("trajectories must have matching (minute, patient, 13) dimensions")
    error = np.asarray(actual, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    bg_error = error[..., 12] / np.asarray(vg)
    normalized = np.abs(error) / np.maximum(1.0, np.abs(reference))
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    def scalar(value):
        return float(value) if np.isfinite(value) else None
    return {
        "finite": finite,
        "bg_max_abs_mg_dl": scalar(np.max(np.abs(bg_error))),
        "bg_rmse_mg_dl": scalar(np.sqrt(np.mean(bg_error**2))),
        "state_max_abs": [scalar(v) for v in np.max(np.abs(error), axis=(0, 1))],
        "state_rmse": [scalar(v) for v in np.sqrt(np.mean(error**2, axis=(0, 1)))],
        "state_normalized_max": scalar(np.max(normalized)),
        "normalization": "absolute error / max(1, abs(reference state))",
        "initial_state_max_abs": scalar(np.max(np.abs(error[0]))),
    }


def run_reference_worker(request_path, trajectory_path):
    """Runs using the pinned Simglucose interpreter, which need not have Torch."""
    import importlib.metadata
    import numpy as np
    import pandas as pd
    from simglucose.patient.t1dpatient import Action, PATIENT_PARA_FILE, T1DPatient

    request = json.loads(Path(request_path).read_text())
    if importlib.metadata.version("simglucose") != "0.2.11":
        raise RuntimeError("Reference environment must install simglucose==0.2.11")
    table = pd.read_csv(PATIENT_PARA_FILE).set_index("Name", drop=False)
    subjects = request["subjects"]
    patients = [T1DPatient(table.loc[name], random_init_bg=False, seed=request["seed"]) for name in subjects]
    if request.get("reference_rtol") is not None:
        for patient in patients:
            patient._odesolver.set_integrator("dopri5", rtol=request["reference_rtol"],
                                              atol=request["reference_atol"])
    cho, insulin = prescribed_inputs(patient_rows(PATIENT_PARA_FILE), subjects, request["protocol"], request["minutes"])
    states = np.empty((request["minutes"] + 1, len(patients), 13), dtype=np.float64)
    states[0] = np.stack([p.state for p in patients])
    start = time.perf_counter()
    for minute in range(request["minutes"]):
        for i, patient in enumerate(patients):
            patient.step(Action(CHO=float(cho[minute, i]), insulin=float(insulin[minute, i])))
            if not patient._odesolver.successful():
                raise RuntimeError(f"Simglucose ODE failed: {subjects[i]} minute {minute}")
            states[minute + 1, i] = patient.state
    elapsed = time.perf_counter() - start
    # Include every numerical parameter for an independent input-data check.
    numeric_columns = [c for c in table.columns if c != "Name"]
    np.savez_compressed(trajectory_path, states=states, cho=cho, insulin=insulin,
                        parameters=table.loc[subjects, numeric_columns].to_numpy(dtype=np.float64),
                        parameter_columns=np.asarray(numeric_columns), elapsed_seconds=elapsed,
                        reference_rtol=float(np.asarray(patients[0]._odesolver._integrator.rtol).max()),
                        reference_atol=float(np.asarray(patients[0]._odesolver._integrator.atol).max()))
    print(json.dumps({"status": "completed", "simglucose_version": "0.2.11", "elapsed_seconds": elapsed}))


def run_glucoenv(rows, subjects, protocol, args):
    import numpy as np
    import torch
    if args.backend == "legacy":
        sys.path.insert(0, str(args.legacy_root.resolve()))
    from glucoenv.env.patient import T1DCohort

    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    parameters = [{key: torch.tensor([float(value)], dtype=dtype, device=args.device)
                   for key, value in rows[s].items() if key != "Name"} for s in subjects]
    cho, insulin = prescribed_inputs(rows, subjects, protocol, args.minutes)
    options = {} if args.backend == "legacy" else dict(solver=args.solver, substeps=args.substeps,
                                                        rtol=args.rtol, atol=args.atol, dtype=dtype, compile=args.compile)
    cohort = T1DCohort(args.device, parameters, len(subjects), **options)
    # Input schedules stay resident on the selected device throughout stepping.
    cho_device = torch.as_tensor(cho, device=args.device, dtype=dtype)
    insulin_device = torch.as_tensor(insulin, device=args.device, dtype=dtype)
    states = torch.empty((args.minutes + 1, len(subjects), 13), device=args.device, dtype=dtype)
    states[0].copy_(cohort.states)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for minute in range(args.minutes):
            cohort.step({"CHO": cho_device[minute, :, None], "insulin": insulin_device[minute, :, None]})
            states[minute + 1].copy_(cohort.states)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return states.cpu().numpy(), cho, insulin, elapsed


def code_identity():
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=True)
        return p.stdout.strip()
    tracked = git("diff", "HEAD")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "tracked_diff_sha256": hashlib.sha256(tracked.encode()).hexdigest()}


def reference_identity(python):
    """Probe the actual reference installation before accepting cached science."""
    script = """import hashlib, importlib.metadata, inspect, json, platform
from pathlib import Path
from simglucose.patient.t1dpatient import T1DPatient, PATIENT_PARA_FILE
print(json.dumps({'simglucose':importlib.metadata.version('simglucose'),
 'numpy':importlib.metadata.version('numpy'),'scipy':importlib.metadata.version('scipy'),
 'python':platform.python_version(),'platform':platform.platform(),
 'patient_table_sha256':hashlib.sha256(Path(PATIENT_PARA_FILE).read_bytes()).hexdigest(),
 'patient_code_sha256':hashlib.sha256(Path(inspect.getsourcefile(T1DPatient)).read_bytes()).hexdigest()}))
"""
    probe = subprocess.run([python, "-c", script], text=True, capture_output=True, check=True)
    identity = json.loads(probe.stdout)
    if identity["simglucose"] != "0.2.11":
        raise RuntimeError("Reference environment must install simglucose==0.2.11")
    identity["worker_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_reference(args, request, request_path, trajectory_path, identity):
    """Get an exact native trajectory; cache corruption triggers an explicit rerun."""
    import numpy as np

    inputs = {"request": request, "reference_identity": identity}
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    info = {"enabled": args.reference_cache is not None, "hit": False,
            "fingerprint": fingerprint, "origin": None, "invalid_cache_reason": None}
    cache = args.reference_cache
    entry = manifest = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        entry = cache / (fingerprint + ".npz")
        manifest = cache / (fingerprint + ".json")
        info["origin"] = str(entry.resolve())
        if entry.exists() or manifest.exists():
            try:
                record = json.loads(manifest.read_text())
                if record["fingerprint"] != fingerprint or record["inputs"] != inputs:
                    raise ValueError("cache request/identity manifest mismatch")
                if file_sha256(entry) != record["trajectory_sha256"]:
                    raise ValueError("cache trajectory digest mismatch")
                with np.load(entry, allow_pickle=False) as data:
                    for key in ("states", "cho", "insulin", "parameters", "parameter_columns",
                                "elapsed_seconds", "reference_rtol", "reference_atol"):
                        data[key]  # Force ZIP checksum/array decoding before accepting a hit.
                    if data["states"].shape != (request["minutes"] + 1, len(request["subjects"]), 13):
                        raise ValueError("cache trajectory shape mismatch")
                shutil.copyfile(entry, trajectory_path)
                info["hit"] = True
                return info
            except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile) as error:
                info["invalid_cache_reason"] = f"{type(error).__name__}: {error}"
                print(f"Invalid reference cache; regenerating: {info['invalid_cache_reason']}", file=sys.stderr)
    command = [args.reference_python, "-m", "benchmarks.reference", "--worker",
               "--request", str(request_path), "--trajectory", str(trajectory_path)]
    worker = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if worker.returncode:
        raise RuntimeError(f"Simglucose worker failed ({worker.returncode}):\n{worker.stderr}")
    if cache is not None:
        # Both files are written completely before atomic replacement. A crash
        # between replacements leaves a detectable digest mismatch, not a hit.
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temp:
            temporary_entry = Path(temp.name)
        try:
            shutil.copyfile(trajectory_path, temporary_entry)
            record = {"schema_version": 1, "fingerprint": fingerprint, "inputs": inputs,
                      "trajectory_sha256": file_sha256(temporary_entry)}
            with tempfile.NamedTemporaryFile(dir=cache, mode="w", suffix=".json", delete=False) as temp:
                temporary_manifest = Path(temp.name)
                json.dump(record, temp, sort_keys=True, indent=2)
            os.replace(temporary_entry, entry)
            os.replace(temporary_manifest, manifest)
        finally:
            temporary_entry.unlink(missing_ok=True)
            if "temporary_manifest" in locals():
                temporary_manifest.unlink(missing_ok=True)
    return info


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-python", default="/workspace/.venvs/simglucose/bin/python")
    p.add_argument("--backend", choices=("glucoenv", "legacy"), default="glucoenv")
    p.add_argument("--legacy-root", type=Path, default=Path("/workspace/glucoenv-baseline"))
    p.add_argument("--subjects", default="all")
    p.add_argument("--protocol", choices=(*PROTOCOLS, "all"), default="all")
    p.add_argument("--minutes", type=int, default=1440)
    p.add_argument("--solver", choices=("dopri5", "rk4"), default="dopri5")
    p.add_argument("--substeps", type=int, default=32)
    p.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    p.add_argument("--device", default="cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rtol", type=float, default=1e-8)
    p.add_argument("--atol", type=float, default=1e-8)
    p.add_argument("--reference-rtol", type=float, default=1e-10,
                   help="independent Simglucose Dopri5 relative tolerance; accuracy-oriented reference")
    p.add_argument("--reference-atol", type=float, default=1e-12)
    p.add_argument("--bg-max-tolerance", type=float, default=0.5)
    p.add_argument("--state-relative-tolerance", type=float, default=0.002)
    p.add_argument("--output", type=Path, default=Path("results/reference.json"))
    p.add_argument("--save-trajectories", action="store_true")
    p.add_argument("--reference-cache", type=Path,
                   help="opt-in exact native trajectory cache with source/request fingerprints and SHA256 verification")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--request", help=argparse.SUPPRESS)
    p.add_argument("--trajectory", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.worker:
        run_reference_worker(args.request, args.trajectory)
        return 0
    if min(args.minutes, args.substeps, args.threads) <= 0:
        raise ValueError("minutes, substeps and threads must be positive")
    if min(args.rtol, args.atol, args.reference_rtol, args.reference_atol,
           args.bg_max_tolerance, args.state_relative_tolerance) <= 0:
        raise ValueError("numerical tolerances must be positive")
    if args.backend == "legacy" and (args.solver != "dopri5" or args.compile):
        raise ValueError("Legacy supports adaptive dopri5 without compilation only")
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rows = patient_rows()
    subjects = selected_subjects(args.subjects, rows)
    protocols = PROTOCOLS if args.protocol == "all" else (args.protocol,)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    native_identity = reference_identity(args.reference_python) if args.reference_cache else None
    results = []
    with tempfile.TemporaryDirectory(prefix="gluco-reference-") as temporary:
        for protocol in protocols:
            request_path = Path(temporary) / "request.json"
            trajectory_path = Path(temporary) / "reference.npz"
            request = {"subjects": subjects, "protocol": protocol,
                                                "minutes": args.minutes, "seed": args.seed,
                                                "reference_rtol": args.reference_rtol,
                                                "reference_atol": args.reference_atol}
            request_path.write_text(json.dumps(request))
            cache_info = cached_reference(args, request, request_path, trajectory_path, native_identity)
            with np.load(trajectory_path, allow_pickle=False) as reference:
                expected_parameters = np.asarray([[float(rows[s][c]) for c in reference["parameter_columns"]]
                                                   for s in subjects])
                if not np.array_equal(expected_parameters, reference["parameters"]):
                    raise RuntimeError("GluCoEnv and Simglucose patient parameter tables differ")
                actual, cho, insulin, elapsed = run_glucoenv(rows, subjects, protocol, args)
                if not (np.array_equal(cho, reference["cho"]) and np.array_equal(insulin, reference["insulin"])):
                    raise RuntimeError("The compared simulations received different prescribed inputs")
                metrics = trajectory_metrics(actual, reference["states"], [float(rows[s]["Vg"]) for s in subjects])
                passed = (metrics["finite"] and metrics["bg_max_abs_mg_dl"] <= args.bg_max_tolerance
                          and metrics["state_normalized_max"] <= args.state_relative_tolerance)
                per_patient = {name: trajectory_metrics(actual[:, i:i+1], reference["states"][:, i:i+1],
                                                         [float(rows[name]["Vg"])]) for i, name in enumerate(subjects)}
                result = {"protocol": protocol, "passed": passed, "metrics": metrics,
                          "per_patient": per_patient, "glucoenv_seconds": elapsed,
                          "simglucose_seconds": float(reference["elapsed_seconds"]),
                          "reference_cache": cache_info,
                          "simglucose_solver": {"method": "scipy.integrate.ode dopri5",
                                                "rtol": float(reference["reference_rtol"]),
                                                "atol": float(reference["reference_atol"])},
                          "timing_scope": "trajectory collection, no steady-state warmup; use throughput CLI for speed claims"}
                if args.save_trajectories:
                    destination = args.output.with_name(args.output.stem + f"-{protocol}.npz")
                    np.savez_compressed(destination, glucoenv=actual, simglucose=reference["states"],
                                        cho=cho, insulin=insulin, subjects=np.asarray(subjects))
                    result["trajectory_file"] = str(destination)
            results.append(result)
            print(f"{protocol}: {'PASS' if passed else 'FAIL'} BG max={metrics['bg_max_abs_mg_dl']} mg/dL, "
                  f"state normalized max={metrics['state_normalized_max']}", flush=True)
    document = {"schema_version": 1, "status": "passed" if all(r["passed"] for r in results) else "failed",
                "scope": "deterministic patient dynamics, no CGM/pump/controller/episode resets",
                "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                           if key not in ("worker", "request", "trajectory")},
                "subjects": subjects, "results": results,
                "metadata": {**code_identity(), "python": platform.python_version(), "torch": torch.__version__,
                             "simglucose": "0.2.11", "numpy": np.__version__, "platform": platform.platform(),
                             "patient_source_root": str(args.legacy_root.resolve() if args.backend == "legacy" else ROOT),
                             "patient_source_sha256": hashlib.sha256(((args.legacy_root.resolve() if args.backend == "legacy" else ROOT) / "glucoenv/env/patient.py").read_bytes()).hexdigest(),
                             "cuda_device": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None},
                "limitations": ["Engineering parity thresholds, not clinical validation.",
                                "Float32 or fixed-step/compiled modes require their own independent gates.",
                                "Reference uses explicit SciPy Dopri5 tolerances; throughput benchmarks retain native defaults.",
                                "Meal protocol includes events at minutes30,360,720; challenge adds35,1080 and insulin perturbations."]}
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return 0 if document["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
