import numpy as np
import pytest
import json
from pathlib import Path
from types import SimpleNamespace

from benchmarks.reference import patient_rows, prescribed_inputs, selected_subjects, trajectory_metrics
from benchmarks.reference import cached_reference


def test_inputs_cover_meals_and_insulin_switches():
    rows = patient_rows()
    subjects = ["adolescent#001", "child#001"]
    cho, insulin = prescribed_inputs(rows, subjects, "challenge", 1440)
    assert cho.shape == insulin.shape == (1440, 2)
    assert cho[:, 0].sum() == 225
    assert cho[30, 0] == 45 and cho[35, 1] == 10
    assert np.allclose(insulin[60] - insulin[0], 0.02)
    assert np.allclose(insulin[800], insulin[0] / 2)
    assert np.all(cho >= 0) and np.all(insulin >= 0)


def test_subjects_are_all30_and_validate_names():
    rows = patient_rows()
    assert len(selected_subjects("all", rows)) == 30
    assert selected_subjects("adolescent#001,adult#010", rows) == ["adolescent#001", "adult#010"]
    with pytest.raises(ValueError):
        selected_subjects("adolescent#001,adolescent#001", rows)
    with pytest.raises(ValueError):
        selected_subjects("missing", rows)


def test_metrics_detect_state_error_and_convert_bg_units():
    reference = np.ones((2, 2, 13))
    actual = reference.copy()
    actual[1, 1, 12] += 4
    metrics = trajectory_metrics(actual, reference, [1, 2])
    assert metrics["bg_max_abs_mg_dl"] == 2
    assert metrics["bg_rmse_mg_dl"] == 1
    assert metrics["state_normalized_max"] == 4
    assert metrics["state_max_abs"][12] == 4
    actual[1, 0, 0] = float("nan")
    assert not trajectory_metrics(actual, reference, [1, 2])["finite"]


def test_metrics_reject_different_trajectory_shapes():
    with pytest.raises(ValueError):
        trajectory_metrics(np.zeros((3, 1, 13)), np.zeros((2, 1, 13)), [1])


def test_verified_reference_cache_hit_miss_and_corruption(tmp_path, monkeypatch):
    args = SimpleNamespace(reference_cache=tmp_path / "cache", reference_python="reference-python")
    request = {"minutes": 2, "subjects": ["adult#001"], "seed": 0}
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request))
    trajectory = tmp_path / "trajectory.npz"
    calls = []
    def worker(command, **kwargs):
        calls.append(command)
        destination = Path(command[command.index("--trajectory") + 1])
        np.savez_compressed(destination, states=np.zeros((3, 1, 13)), cho=np.zeros((2, 1)),
                            insulin=np.zeros((2, 1)), parameters=np.zeros((1, 1)),
                            parameter_columns=np.asarray(["BW"]), elapsed_seconds=0.2,
                            reference_rtol=1e-10, reference_atol=1e-12)
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr("benchmarks.reference.subprocess.run", worker)
    identity = {"simglucose": "0.2.11", "worker_code_sha256": "test-fixture"}
    first = cached_reference(args, request, request_path, trajectory, identity)
    assert first["enabled"] and not first["hit"] and len(calls) == 1
    second = cached_reference(args, request, request_path, trajectory, identity)
    assert second["hit"] and len(calls) == 1
    assert second["fingerprint"] == first["fingerprint"]
    Path(second["origin"]).write_bytes(b"corrupted")
    third = cached_reference(args, request, request_path, trajectory, identity)
    assert not third["hit"] and "digest mismatch" in third["invalid_cache_reason"]
    assert len(calls) == 2
    changed = cached_reference(args, {**request, "seed": 1}, request_path, trajectory, identity)
    assert not changed["hit"] and changed["fingerprint"] != first["fingerprint"]
    assert len(calls) == 3
