"""Small independently generated native checkpoints complement live CI comparisons.

Do not regenerate this fixture during tests. Data/protocol changes require an
explicit reviewed fixture update; thresholds remain in this test, not the data.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.reference import patient_rows, prescribed_inputs
from glucoenv.env.core import setup_envs


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/numerical-reference.json"
ROUNDOFF_FIXTURE = ROOT / "tests/fixtures/roundoff-reference.json"
PATIENT_FILE = ROOT / "glucoenv/env/params/vpatient_params.csv"
BG_LIMIT_MG_DL = 0.5
NORMALIZED_STATE_LIMIT = 0.002
PATIENT_TABLE_SHA256 = "662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50"
NATIVE_PATIENT_CODE_SHA256 = "7ad1302fbf064805e2294bbcffd482e55448e37e48b63e629a1ed7f11c701547"
# Updating expected results requires an explicit, reviewed source-pin update;
# metadata embedded in a modified fixture cannot authorize its own replacement.
FIXTURE_SHA256 = {
    "numerical-reference.json": "752f0d338734eb882956f41c8910643be13fb89b94ba4a4cca8a26316ad15697",
    "roundoff-reference.json": "ba5a499012f0dd785aaa06bbb2d3d5a47a05fff86458f1c6a4d38ff0315b496d",
}


def input_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        values = np.asarray(array, dtype="<f8", order="C")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def load_document(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FIXTURE_SHA256[path.name], "Golden fixture changed; review its regeneration and update the independent pin"
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1 and data["status"] == "passed"
    assert data["native_identity"]["versions"]["simglucose"] == "0.2.11"
    assert data["native_identity"]["patient_table_sha256"] == PATIENT_TABLE_SHA256
    assert data["native_identity"]["patient_code_sha256"] == NATIVE_PATIENT_CODE_SHA256
    assert data["reference_solver"]["rtol"] == 1e-10
    assert data["reference_solver"]["atol"] == 1e-12
    assert data["seed"] == 0
    assert len(data["state_names"]) == 13
    assert data["axes"]["checkpoint_states"] == ["checkpoint_minute", "subject", "state"]
    assert len(data["units"]["states"]) == 13
    assert hashlib.sha256(PATIENT_FILE.read_bytes()).hexdigest() == PATIENT_TABLE_SHA256
    assert data["local_patient_table_sha256"] == PATIENT_TABLE_SHA256
    return data


def load_fixture():
    data = load_document(FIXTURE)
    assert data["profile"] == "short" and data["minutes"] == 120
    assert data["subjects"] == ["adolescent#001", "adult#001", "child#007"]
    assert set(data["protocols"]) == {"meal", "challenge"}
    return data


def test_authoritative_fixture_pins_patient_data_and_prescribed_inputs():
    data = load_fixture()
    assert hashlib.sha256(PATIENT_FILE.read_bytes()).hexdigest() == data["local_patient_table_sha256"]
    for protocol, expected in data["protocols"].items():
        inputs = prescribed_inputs(patient_rows(), data["subjects"], protocol, data["minutes"])
        assert input_digest(*inputs) == expected["inputs_sha256"], "Prescribed protocol changed; review the fixture update"
        frozen = expected["inputs"]
        carbohydrate = np.asarray(frozen["carbohydrate_g"], dtype=np.float64)
        insulin = np.asarray(frozen["insulin_u_per_minute"], dtype=np.float64)
        assert carbohydrate.shape == insulin.shape == (120, 3)
        assert input_digest(carbohydrate, insulin) == expected["inputs_sha256"]
        values = np.asarray(expected["checkpoint_states"])
        assert values.shape == (len(data["checkpoints"]), 3, 13) and np.isfinite(values).all()


@pytest.mark.parametrize("solver,dtype", [("dopri5", torch.float64), ("dopri5", torch.float32),
                                         ("rk4", torch.float64), ("rk4", torch.float32)])
@pytest.mark.parametrize("protocol", ["meal", "challenge"])
def test_all_physiological_states_match_independent_native_checkpoints(solver, dtype, protocol):
    data = load_fixture()
    assert_frozen_trajectory(data, solver, dtype, protocol)


def assert_frozen_trajectory(data, solver, dtype, protocol):
    rows = patient_rows()
    # Simulate frozen native inputs. A bug shared with the live protocol helper
    # cannot silently change both this test's actual and expected trajectories.
    frozen = data["protocols"][protocol]["inputs"]
    carbohydrate = np.asarray(frozen["carbohydrate_g"], dtype=np.float64)
    insulin = np.asarray(frozen["insulin_u_per_minute"], dtype=np.float64)
    assert input_digest(carbohydrate, insulin) == data["protocols"][protocol]["inputs_sha256"]
    cohort = setup_envs("cpu", data["subjects"], len(data["subjects"]), data["seed"],
                        solver=solver, substeps=32, dtype=dtype, rtol=1e-8, atol=1e-8)
    actual = [cohort.states.detach().numpy().copy()]
    for minute in range(data["minutes"]):
        cohort.step({"CHO": torch.as_tensor(carbohydrate[minute, :, None], dtype=dtype),
                     "insulin": torch.as_tensor(insulin[minute, :, None], dtype=dtype)})
        if minute + 1 in data["checkpoints"]:
            actual.append(cohort.states.detach().numpy().copy())
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(data["protocols"][protocol]["checkpoint_states"], dtype=np.float64)
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all(), "Nonfinite physiological state"
    error = np.abs(actual - expected)
    normalized_error = error / np.maximum(1.0, np.abs(expected))
    vg = np.asarray([float(rows[name]["Vg"]) for name in data["subjects"]])
    bg_error = error[..., 12] / vg
    assert normalized_error.max() <= NORMALIZED_STATE_LIMIT, f"Worst normalized state error: {normalized_error.max()}"
    assert bg_error.max() <= BG_LIMIT_MG_DL, f"Worst glucose error: {bg_error.max()} mg/dL"


def test_float32_rk4_retains_insulin_relaxation_after_late_challenge():
    data = load_document(ROUNDOFF_FIXTURE)
    assert data["profile"] == "roundoff" and data["minutes"] == 900
    assert data["subjects"] == ["adult#003"] and set(data["protocols"]) == {"challenge"}
    assert data["checkpoints"] == [0, 30, 60, 795, 800, 805, 820, 900]
    current_inputs = prescribed_inputs(patient_rows(), data["subjects"], "challenge", data["minutes"])
    assert input_digest(*current_inputs) == data["protocols"]["challenge"]["inputs_sha256"]
    # The previously uncompensated float32 RK4 code failed at minute805 in
    # adult#003's insulin-action state despite a passing glucose-only check.
    assert_frozen_trajectory(data, "rk4", torch.float32, "challenge")
