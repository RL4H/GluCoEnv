"""Reject invalid scientific comparisons before reporting throughput speedups."""
import json
from pathlib import Path

import pytest

from benchmarks.summarize import summarize


EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/results/cpu"


@pytest.fixture
def records(tmp_path):
    paths = []
    for source in sorted(EVIDENCE.glob("robust-*-patient-*-float64.json")):
        target = tmp_path / source.name
        target.write_bytes(source.read_bytes())
        paths.append(target)
    assert len(paths) == 9, "The retained CPU comparison requires all nine raw records"
    return paths


def change(path, mutation):
    data = json.loads(path.read_text())
    mutation(data)
    path.write_text(json.dumps(data))


def test_retained_comparison_has_expected_matched_results(records):
    rows, speedups, warnings = summarize(records)
    assert len(rows) == 9 and len(speedups) == 6 and warnings == []
    native_32 = next(row for row in speedups if row["n_envs"] == 32 and row["baseline"] == "simglucose")
    assert native_32["ratio_of_median_throughputs"] == pytest.approx(9.79963279031655)
    assert {row["effective_dtype"] for row in rows} == {"float64"}


@pytest.mark.parametrize("mutation,message", [
    (lambda d: d.update(status="failed"), "passed"),
    (lambda d: d.update(effective_dtype="float32"), "precision"),
    (lambda d: d["config"].update(dtype="float32"), "precision"),
    (lambda d: d["config"].update(mode="env"), "patient mode"),
    (lambda d: d["config"].update(device="cuda"), "CPU"),
    (lambda d: d.update(notes=["Different inputs, including meals"]), "protocol"),
    (lambda d: d["config"].update(seed=19), "unmatched seed"),
    (lambda d: d["summary"].update(median_transitions_per_second=1.0), "median"),
    (lambda d: d["samples"][0].update(seconds=float("nan")), "finite"),
])
def test_invalid_record_cannot_create_a_speedup(records, mutation, message):
    change(records[0], mutation)
    with pytest.raises(ValueError, match=message):
        summarize(records)


def test_missing_backend_is_not_a_partial_success(records):
    with pytest.raises(ValueError, match="all three backends"):
        summarize(records[:-1])


def test_duplicate_backend_cannot_replace_a_result(records):
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*records, records[0]])


def test_legacy_identity_requires_a_verified_source_hash_witness(records):
    for path in records:
        if "-legacy-" in path.name:
            change(path, lambda d: d["metadata"].update(legacy_source_matches_ref=None))
    with pytest.raises(ValueError, match="verified-ref witness"):
        summarize(records)


def test_source_variation_is_reported_instead_of_hidden(records):
    change(records[0], lambda d: d["metadata"].update(python_source_sha256="1" * 64))
    _, _, warnings = summarize(records)
    assert len(warnings) == 1 and "multiple simulator source hashes" in warnings[0]
