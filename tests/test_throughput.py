"""Protect workload accounting and failure outcomes in published timings."""
import contextlib
import json

from benchmarks import throughput


def fake_backend(counter, is_finite=True):
    def advance():
        counter.append(1)
    return (advance, lambda: is_finite, lambda: None, lambda: None,
            lambda: {"peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None},
            5, ["test workload"], {}, contextlib.nullcontext)


def test_workload_accounting_excludes_cold_and_warmup(monkeypatch, tmp_path):
    args = throughput.parser().parse_args([
        "--n-envs", "3", "--steps", "7", "--warmup", "2", "--repetitions", "2",
        "--output", str(tmp_path / "timing.json"),
    ])
    counter = []
    monkeypatch.setattr(throughput, "_torch_backend", lambda *_: fake_backend(counter))
    monkeypatch.setattr(throughput, "metadata", lambda *_: {})
    clock = iter(range(100))
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: next(clock))
    result = throughput.run_worker(args)
    assert len(counter) == 1 + 2 + 7 * 2
    assert len(result["samples"]) == 2
    for sample in result["samples"]:
        assert sample["transitions"] == 21
        assert sample["seconds"] == 1
        assert sample["transitions_per_second"] == 21
        assert sample["simulated_patient_minutes_per_second"] == 105


def test_failed_state_cannot_produce_successful_timing(monkeypatch, tmp_path):
    output = tmp_path / "failure.json"
    monkeypatch.setattr(throughput, "_torch_backend", lambda *_: fake_backend([], is_finite=False))
    outcome = throughput.main(["--worker", "--steps", "1", "--repetitions", "1",
                               "--output", str(output)])
    assert outcome == 1
    result = json.loads(output.read_text())
    assert result["status"] == "failed"
    assert "nonfinite" in result["error"]
