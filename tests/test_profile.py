"""The diagnostic profiler must not overwrite runs or hide invalid workloads."""
import pytest

from benchmarks import profile


def test_existing_output_refused_before_backend_setup(monkeypatch, tmp_path):
    def forbidden(*args):
        raise AssertionError("existing output must be rejected before model initialization")
    monkeypatch.setattr(profile.throughput, "_torch_backend", forbidden)
    args = profile.parser().parse_args(["--output-dir", str(tmp_path)])
    with pytest.raises(FileExistsError):
        profile.capture(args)


@pytest.mark.parametrize("option", ["--n-envs", "--steps", "--threads", "--substeps"])
def test_profile_rejects_zero_workload(option, tmp_path):
    with pytest.raises(SystemExit):
        profile.parser().parse_args([option, "0", "--output-dir", str(tmp_path / "run")])
