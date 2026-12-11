"""Immutable, independent Simglucose RHS conformance checks for ordinary CI.

Expected values were generated offline by native Simglucose, never by the code
under test. CI requires only the normal GluCoEnv environment and performs no
reference downloads, fixture regeneration, or expected-value updates.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from glucoenv.env.patient import T1DCohort

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_FILE = ROOT / "tests/fixtures/native-rhs.json"
GOLDEN_SHA256 = "850404069222b5c99a7bac03ee8d79ab9f58211a267462d52c1ac0c1a4932f7f"
PARAMETER_SHA256 = "662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50"
NATIVE_CODE_SHA256 = "7ad1302fbf064805e2294bbcffd482e55448e37e48b63e629a1ed7f11c701547"
CASES = ("basal", "fed_gastric", "renal", "negative_state_guards")

# Fixed derivative tolerances account for arithmetic precision and the existing
# 1e-7 safe denominator. They are not read from replaceable fixture metadata.
TOLERANCES = {torch.float64: (1e-8, 2e-8), torch.float32: (2e-5, 5e-5)}


@pytest.fixture(scope="module")
def golden():
    raw = GOLDEN_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == GOLDEN_SHA256, "Native golden fixture changed; review independently"
    result = json.loads(raw)
    assert result["schema_version"] == 1
    metadata = result["metadata"]
    assert metadata["native_version"] == "0.2.11"
    assert metadata["native_code_sha256"] == NATIVE_CODE_SHA256
    assert metadata["parameter_table_sha256"] == PARAMETER_SHA256
    assert [case["name"] for case in result["cases"]] == list(CASES)
    assert len(result["subjects"]) == len(set(result["subjects"])) == 30
    assert len(metadata["state_columns"]) == len(metadata["state_units"]) == 13
    return result


def test_native_parameter_identity_and_branch_coverage(golden):
    path = ROOT / "glucoenv/env/params/vpatient_params.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PARAMETER_SHA256, "Patient data changed from native reference"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["Name"] for row in rows] == golden["subjects"]
    values = [[float(row[key]) for key in golden["parameter_columns"]] for row in rows]
    np.testing.assert_array_equal(values, golden["parameters"])
    guards = np.asarray(golden["cases"][-1]["expected_rhs"])
    assert np.all(guards[:, [3, 4, 5, 9, 10, 11, 12]] == 0)
    assert all(case["last_foodtaken"] > 0 for case in golden["cases"][1]["inputs"])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("case_name", CASES)
def test_all30_native_rhs(golden, dtype, case_name):
    parameters = [dict(zip(golden["parameter_columns"], row)) for row in golden["parameters"]]
    cohort = T1DCohort("cpu", parameters, len(parameters), dtype=dtype)
    case = next(value for value in golden["cases"] if value["name"] == case_name)
    states = torch.tensor(case["states"], dtype=dtype)
    expected = torch.tensor(case["expected_rhs"], dtype=dtype)
    def inputs(key):
        return torch.tensor([[row[key]] for row in case["inputs"]], dtype=dtype)
    with torch.inference_mode():
        actual = cohort._tensor_rhs(states, inputs("CHO"), inputs("insulin"),
                                    inputs("last_Qsto"), inputs("last_foodtaken"))
    assert actual.shape == expected.shape == (30, 13)
    assert torch.isfinite(actual).all()
    rtol, atol = TOLERANCES[dtype]
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
