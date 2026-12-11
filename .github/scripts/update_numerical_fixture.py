"""Explicitly regenerate small golden checkpoints using native Simglucose only.

Run with a separate, pinned reference interpreter. CI consumes the committed
fixture and never regenerates expected values as part of a test run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PATIENT_FILE = ROOT / "glucoenv/env/params/vpatient_params.csv"
PATIENT_TABLE_SHA256 = "662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50"
NATIVE_PATIENT_CODE_SHA256 = "7ad1302fbf064805e2294bbcffd482e55448e37e48b63e629a1ed7f11c701547"
PROFILES = {
    "short": {"subjects": ["adolescent#001", "adult#001", "child#007"], "minutes": 120,
              "checkpoints": [0, 30, 31, 36, 61, 81, 120], "protocols": ["meal", "challenge"]},
    "roundoff": {"subjects": ["adult#003"], "minutes": 900,
                 "checkpoints": [0, 30, 60, 795, 800, 805, 820, 900], "protocols": ["challenge"]},
}


def array_digest(*arrays):
    """Hash shapes and C-order little-endian float64 values unambiguously."""
    import numpy as np

    digest = hashlib.sha256()
    for array in arrays:
        values = np.asarray(array, dtype="<f8", order="C")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def verified_sha256(path, expected, label):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"{label} does not match the reviewed SHA256 pin: {actual}")
    return actual


def native_fixture(profile):
    # This branch imports only native reference dependencies, never GluCoEnv or
    # benchmarks.reference: protocol construction is independently specified.
    import importlib.metadata
    import inspect
    import platform

    import numpy as np
    import pandas as pd
    from simglucose.patient.t1dpatient import Action, PATIENT_PARA_FILE, T1DPatient

    if importlib.metadata.version("simglucose") != "0.2.11":
        raise RuntimeError("Fixture generation requires simglucose==0.2.11")
    table_hash = verified_sha256(PATIENT_PARA_FILE, PATIENT_TABLE_SHA256, "Native patient table")
    code_hash = verified_sha256(inspect.getsourcefile(T1DPatient), NATIVE_PATIENT_CODE_SHA256,
                               "Native patient implementation")
    settings = PROFILES[profile]
    subjects, minutes, checkpoints = settings["subjects"], settings["minutes"], settings["checkpoints"]
    table = pd.read_csv(PATIENT_PARA_FILE).set_index("Name", drop=False)
    columns = [name for name in table.columns if name != "Name"]
    selected = table.loc[subjects, columns].to_numpy(dtype=np.float64)
    result = {
        "schema_version": 1,
        "status": "passed",
        "profile": profile,
        "origin": "independent native Simglucose, not GluCoEnv output",
        "subjects": subjects,
        "minutes": minutes,
        "seed": 0,
        "checkpoints": checkpoints,
        "state_names": [f"x0_{index:2d}" for index in range(1, 14)],
        "state_labels": ["stomach_solid", "stomach_liquid", "gut", "plasma_glucose",
                         "tissue_glucose", "plasma_insulin", "insulin_action_utilization",
                         "insulin_action_production_1", "insulin_action_production_2",
                         "liver_insulin", "subcutaneous_insulin_1", "subcutaneous_insulin_2",
                         "subcutaneous_glucose"],
        "axes": {"checkpoint_states": ["checkpoint_minute", "subject", "state"],
                 "inputs": ["minute_interval", "subject"]},
        "units": {"time": "min", "carbohydrate_input": "announced g at start of minute",
                  "insulin_input": "U/min", "glucose_output": "mg/dL",
                  "states": ["mg", "mg", "mg", "mg/kg", "mg/kg", "pmol/kg", "pmol/L",
                             "pmol/L", "pmol/L", "pmol/kg", "pmol/kg", "pmol/kg", "mg/kg"]},
        "reference_solver": {"method": "scipy.integrate.ode dopri5", "rtol": 1e-10, "atol": 1e-12},
        "native_identity": {
            "python": platform.python_version(),
            "versions": {name: importlib.metadata.version(name) for name in ("simglucose", "numpy", "scipy")},
            "patient_table_sha256": table_hash,
            "patient_code_sha256": code_hash,
        },
        "parameter_columns": columns,
        "selected_parameters": selected.tolist(),
        "selected_parameters_sha256": array_digest(selected),
        "protocols": {},
    }
    for protocol in settings["protocols"]:
        patients = [T1DPatient(table.loc[name], random_init_bg=False, seed=0) for name in subjects]
        for patient in patients:
            patient._odesolver.set_integrator("dopri5", rtol=1e-10, atol=1e-12)
        carbohydrate = np.zeros((minutes, len(subjects)), dtype=np.float64)
        for minute, grams in ((30, 45.0), (360, 70.0), (720, 80.0)):
            if minute < minutes:
                carbohydrate[minute] = grams
        basal = np.asarray([float(table.loc[name, "u2ss"]) * float(table.loc[name, "BW"]) / 6000
                            for name in subjects])
        insulin = np.broadcast_to(basal, carbohydrate.shape).copy()
        if protocol == "challenge":
            for minute, grams in ((35, 10.0), (1080, 20.0)):
                if minute < minutes:
                    carbohydrate[minute] = grams
            insulin[60:min(80, minutes)] += 0.02
            insulin[800:min(820, minutes)] *= 0.5
        states = [np.stack([patient.state for patient in patients])]
        for minute in range(minutes):
            for index, patient in enumerate(patients):
                patient.step(Action(CHO=float(carbohydrate[minute, index]), insulin=float(insulin[minute, index])))
                if not patient._odesolver.successful():
                    raise RuntimeError(f"Native solver failed for {subjects[index]} at minute {minute}")
            if minute + 1 in checkpoints:
                states.append(np.stack([patient.state for patient in patients]))
        values = np.asarray(states)
        if values.shape != (len(checkpoints), len(subjects), 13) or not np.isfinite(values).all():
            raise RuntimeError("Incomplete or nonfinite native golden checkpoints")
        result["protocols"][protocol] = {
            "inputs_sha256": array_digest(carbohydrate, insulin),
            "inputs": {"carbohydrate_g": carbohydrate.tolist(), "insulin_u_per_minute": insulin.tolist()},
            "checkpoint_states": values.tolist(),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", help="Separate interpreter with pinned Simglucose dependencies")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="short")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace a previously reviewed fixture")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        parser.error("Output exists; choose a new path or explicitly use --overwrite")
    if args.worker:
        document = native_fixture(args.profile)
    else:
        if not args.reference_python:
            parser.error("--reference-python is required")
        local_table_hash = verified_sha256(PATIENT_FILE, PATIENT_TABLE_SHA256, "Local patient table")
        with tempfile.TemporaryDirectory(prefix="native-golden-") as directory:
            native_output = Path(directory) / "native.json"
            subprocess.run([args.reference_python, str(Path(__file__).resolve()), "--worker",
                            "--profile", args.profile, "--output", str(native_output)], check=True)
            document = json.loads(native_output.read_text())
        with PATIENT_FILE.open(newline="") as stream:
            local_rows = {row["Name"]: row for row in csv.DictReader(stream)}
        expected = [[float(local_rows[name][column]) for column in document["parameter_columns"]]
                    for name in document["subjects"]]
        if expected != document.pop("selected_parameters"):
            raise RuntimeError("Local and native selected patient parameters differ; refusing fixture generation")
        document["local_patient_table_sha256"] = local_table_hash
        document["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w" if args.overwrite else "x") as stream:
        stream.write(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "output": str(args.output),
                      "subjects": len(document["subjects"]), "protocols": list(document["protocols"]),
                      "checkpoints_per_protocol": len(document["checkpoints"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
