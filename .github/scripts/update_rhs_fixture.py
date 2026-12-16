"""Explicit offline generation of immutable native Simglucose RHS expectations.

Run using the separately pinned reference interpreter, never as part of CI.
This program deliberately does not import GluCoEnv or its benchmark helpers.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform

NATIVE_VERSION = "0.2.11"
NATIVE_CODE_SHA256 = "7ad1302fbf064805e2294bbcffd482e55448e37e48b63e629a1ed7f11c701547"
PARAMETER_TABLE_SHA256 = "662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "tests/fixtures/native-rhs.json")
    cli.add_argument("--replace", action="store_true", help="explicitly replace an existing reviewed golden file")
    args = cli.parse_args()
    if args.output.exists() and not args.replace:
        raise FileExistsError(f"{args.output} already exists; regenerating a golden file requires --replace and review")

    import numpy as np
    import pandas as pd
    from simglucose.patient.t1dpatient import Action, PATIENT_PARA_FILE, T1DPatient

    version = importlib.metadata.version("simglucose")
    source = Path(inspect.getsourcefile(T1DPatient))
    code_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    table_hash = hashlib.sha256(Path(PATIENT_PARA_FILE).read_bytes()).hexdigest()
    if (version, code_hash, table_hash) != (NATIVE_VERSION, NATIVE_CODE_SHA256, PARAMETER_TABLE_SHA256):
        raise RuntimeError("Native reference version/code/parameter identity differs from the reviewed generator pins")
    table = pd.read_csv(PATIENT_PARA_FILE)
    numeric_columns = [column for column in table.columns if column != "Name"]
    subjects = table.Name.tolist()
    if len(subjects) != 30 or len(set(subjects)) != 30:
        raise RuntimeError("The reference must contain the canonical 30 unique patients")

    cases = []
    for case_name in ("basal", "fed_gastric", "renal", "negative_state_guards"):
        states, inputs, expected = [], [], []
        for _, row in table.iterrows():
            state = np.asarray(row.iloc[2:15], dtype=np.float64).copy()
            basal = float(row.u2ss * row.BW / 6000)
            cho, insulin, last_qsto, last_foodtaken = 0.0, basal, float(state[0] + state[1]), 0.0
            if case_name == "fed_gastric":
                state[:3] = [2000.0, 1000.0, 1500.0]
                cho, insulin, last_qsto, last_foodtaken = 5.0, basal + 0.01, 500.0, 12.5
            elif case_name == "renal":
                state[3] = float(row.ke2) + 50.0
            elif case_name == "negative_state_guards":
                state[:3] = [20.0, 30.0, 0.0]
                state[3], state[4], state[6] = -0.5, -0.25, -0.1
                state[[5, 9, 10, 11, 12]] = -0.125
                last_qsto = 50.0
            action = Action(CHO=cho, insulin=insulin)
            derivative = T1DPatient.model(0.0, state, action, row, last_qsto, last_foodtaken)
            if not np.isfinite(derivative).all():
                raise RuntimeError(f"Nonfinite native derivative for {row.Name}, {case_name}")
            states.append(state.tolist())
            inputs.append({"CHO": cho, "insulin": insulin, "last_Qsto": last_qsto,
                           "last_foodtaken": last_foodtaken})
            expected.append(derivative.tolist())
        cases.append({"name": case_name, "states": states, "inputs": inputs, "expected_rhs": expected})

    document = {
        "schema_version": 1,
        "metadata": {
            "origin": "Independent native simglucose.patient.t1dpatient.T1DPatient.model, no GluCoEnv imports",
            "native_version": version, "native_code_sha256": code_hash,
            "parameter_table_sha256": table_hash,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": importlib.metadata.version("scipy"),
            "seed": 0, "randomness": "none; fixed physiological inputs and states",
            "solver": "none; direct algebraic RHS evaluation in NumPy float64",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "state_columns": [f"x0_{i:2d}" for i in range(1, 14)],
            "state_units": ["mg", "mg", "mg", "mg/kg", "mg/kg", "pmol/kg", "pmol/L",
                            "pmol/L", "pmol/L", "pmol/kg", "pmol/kg", "pmol/kg", "mg/kg"],
            "derivative_units": "corresponding state units per minute",
            "input_units": {"CHO": "grams consumed per minute (not queued announced meal)", "insulin": "U/min",
                            "last_Qsto": "mg", "last_foodtaken": "g"},
            "limitations": "Synthetic branch coverage is an algebraic conformance test, not trajectory or clinical validation",
        },
        "subjects": subjects,
        "parameter_columns": numeric_columns,
        "parameters": table[numeric_columns].to_numpy(dtype=np.float64).tolist(),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(f"Generated {args.output}: {len(subjects)} patients x {len(cases)} cases x 13 derivatives")
    print("Fixture SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest())
    print("Review this expected-data change and explicitly update its digest in tests/test_ci_rhs.py; CI never regenerates it.")


if __name__ == "__main__":
    main()
