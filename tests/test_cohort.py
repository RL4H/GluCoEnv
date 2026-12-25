"""Regression checks for the portable PPO cohort example."""

import json

import numpy as np
import pytest
import torch

from benchmarks.cohort_inputs import PATIENTS, SAMPLES, SEEDS, UPDATES, cohort, history, meals, streams
from benchmarks import ppo_cohort
from glucoenv.learning.batch_memory import GIB, estimate_batch_memory
from glucoenv.learning.policy import load_policy


@pytest.mark.parametrize("lanes,steps", [(16, 256), (32, 128)])
def test_cohort_budget_and_streams(lanes, steps):
    rows = cohort(lanes)
    assert len(rows) == 60
    assert sum(r.total_transitions for r in rows) == 48168960
    assert {(r.patients[0], r.seed) for r in rows} == {(p, s) for p in PATIENTS for s in SEEDS}
    assert all(r.validate().horizon == steps and r.n_envs * steps == SAMPLES for r in rows)
    assert all(r.total_transitions == SAMPLES * UPDATES and r.gamma == r.gae_lambda == 1 for r in rows)
    seeds = [s for row in rows for s in streams(row).values()]
    assert len(seeds) == len(set(seeds))


def test_meals_are_lane_local_and_calibration_uses_the_held_measurement():
    np.testing.assert_array_equal(meals(123, 16), meals(123, 32)[:16])
    warm = torch.zeros(1, 39)
    warm[:, 26:] = torch.arange(100, 113)
    obs, held = history(warm, torch.zeros(1, 13))
    torch.testing.assert_close(obs, torch.arange(100, 112).float()[None] + .2)
    assert held.item() == 112


def test_validation_stops_after_a_failure_and_keeps_the_full_denominator():
    frames = torch.tensor([[[[120., 0.], [90., 0.]]],
                           [[[39., 1.], [200., 0.]]],
                           [[[90., 0.], [130., 0.]]]])
    assert ppo_cohort.score(frames) == [dict(full_tir=50., failures=1, starts=2)]


@pytest.mark.parametrize("free,expected", [(2, False), (8, True)])
def test_memory_includes_prepared_inputs_and_validation(monkeypatch, free, expected):
    def preflight(rows, **kwargs):
        return estimate_batch_memory(rows, free_bytes=free * GIB, total_bytes=8 * GIB, **kwargs)
    monkeypatch.setattr(ppo_cohort, "preflight", preflight)
    plan = ppo_cohort.plan_group(cohort(16))
    assert plan["fits"] is expected
    assert plan["input_and_validation_bytes"] > 0
    assert (plan["suggested_max_policies"] >= 60) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The cohort benchmark requires CUDA")
def test_short_cohort_exports_loadable_policy(tmp_path):
    pytest.importorskip("triton")
    target = tmp_path / "run"
    assert ppo_cohort.main(["--policies", "1", "--updates", "1", "--output", str(target)]) == 0
    result = json.loads((target / "result.json").read_text())
    assert result["transitions"] == SAMPLES
    assert result["elapsed_seconds"] > result["training_seconds"] > 0
    assert [v["update"] for v in result["groups"][0]["visits"]] == [0, 1]
    model = load_policy(target / "group-000/adult-001-seed12/policy.pt")
    assert model.config["protocol"] == "cohort-v5"
    assert torch.isfinite(model(torch.zeros(1, 12, 2))).all()
