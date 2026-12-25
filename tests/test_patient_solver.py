"""Numerical and state-isolation regression checks for the patient engine."""
import os

import pytest
import torch

from glucoenv.env.core import setup_envs


NAMES = ["adolescent#001", "adult#001", "child#001"]


def cohort(**options):
    return setup_envs("cpu", NAMES, 3, 0, **options)


def action(cho=0.0, insulin=0.01, dtype=torch.float64):
    return {"CHO": torch.full((3, 1), cho, dtype=dtype),
            "insulin": torch.full((3, 1), insulin, dtype=dtype)}


def test_fused_rk4_rejects_cpu_execution():
    with pytest.raises(ValueError, match="requires CUDA float32"):
        cohort(solver="rk4-fused")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_replicated_patients_preserve_order_and_parameters(dtype):
    order = [2, 0, 2, 1, 1, 0, 2]
    original = cohort(dtype=dtype)
    repeated = setup_envs("cpu", [NAMES[i] for i in order], len(order), 0, dtype=dtype)
    for key in (*original._PARAMETERS, "states"):
        expected = getattr(original, key)[order]
        assert torch.equal(getattr(repeated, key), expected), key


def test_adaptive_fasting_matches_original_scalar_tuple_implementation():
    # Recorded from baseline ceee3ae, float32, six one-minute steps with
    # insulin 0.01 U/min for minutes 0..2 and 0.03 for minutes 3..5. No food:
    # the corrected mg/g stomach equation must not change this trajectory.
    expected = torch.tensor([
        [0, 0, 0, 250.621826171875, 176.50677490234375, 4.702696800231934,
         -0.0024377184454351664, 97.5528564453125, 97.55400085449219,
         3.197906017303467, 61.09191131591797, 93.2593002319336, 250.621826171875],
        [0, 0, 0, 265.3701171875, 162.4573211669922, 5.497231960296631,
         -0.011720677837729454, 100.24797821044922, 100.25,
         3.2046637535095215, 72.14430236816406, 141.06239318847656, 265.3701171875],
        [0, 0, 0, 271.03106689453125, 137.59580993652344, 7.488008499145508,
         0.08036056905984879, 110.3860855102539, 110.36486053466797,
         1.4639376401901245, 79.94739532470703, 36.12503433227539, 271.0316467285156],
    ], dtype=torch.float32)
    env = cohort()
    for minute in range(6):
        env.step(action(insulin=0.01 if minute < 3 else 0.03))
    torch.testing.assert_close(env.states, expected, rtol=2e-6, atol=2e-5)
    assert env.states.shape == (3, 13)
    assert env.lin_space.numel() == 2
    assert not env.states.requires_grad


def test_digestion_uses_milligrams_for_both_terms_in_dbar():
    env = cohort(dtype=torch.float64)
    x = env.states.clone()
    x[:, :3] = torch.tensor([1000.0, 2000.0, 300.0])
    food_g = torch.full((3, 1), 25.0, dtype=torch.float64)
    last_stomach_mg = torch.full((3, 1), 500.0, dtype=torch.float64)
    dx = env._tensor_rhs(x, torch.zeros(3, 1), torch.zeros(3, 1), last_stomach_mg, food_g)
    # Independently evaluate the upstream stomach equation at Dbar=25500mg.
    dbar = 25500.0
    qsto = x[:, :2].sum(1, keepdim=True)
    aa = 2.5 / (1 - env.B) / (dbar + 1e-7)
    cc = 2.5 / env.D / (dbar + 1e-7)
    kgut = env.KMIN + (env.KMAX - env.KMIN) / 2 * (
        torch.tanh(aa * (qsto - env.B * dbar))
        - torch.tanh(cc * (qsto - env.D * dbar)) + 2)
    expected = env.KMAX * x[:, :1] - x[:, 1:2] * kgut
    torch.testing.assert_close(dx[:, 1:2], expected)


def test_rk4_refinement_converges_to_adaptive_reference():
    reference = cohort(dtype=torch.float64, rtol=1e-11, atol=1e-11)
    coarse = cohort(dtype=torch.float64, solver="rk4", substeps=1)
    fine = cohort(dtype=torch.float64, solver="rk4", substeps=8)
    for minute in range(30):
        inputs = action(cho=45.0 if minute == 0 else 0.0,
                        insulin=0.08 if 5 <= minute < 10 else 0.01)
        for env in (reference, coarse, fine):
            env.step(inputs)
    coarse_error = (coarse.states - reference.states).abs().max()
    fine_error = (fine.states - reference.states).abs().max()
    assert fine_error < coarse_error / 20
    assert fine_error < 1e-3


def test_float32_rk4_retains_small_updates_across_minute_calls():
    env = cohort(solver="rk4", substeps=32)
    initial = env.states.clone()
    # Mimic slow relaxation near equilibrium. Each substep increment is below
    # one float32 ULP of the glucose states, while twenty minutes is resolvable.
    # A constant field isolates accumulation error from ODE truncation error.
    env._rhs = lambda x, *unused: torch.full_like(x, 1e-5)
    for _ in range(20):
        env.step(action())
    torch.testing.assert_close(env.states, initial + 20e-5, rtol=0, atol=8e-6)
    assert env._rk4_compensation.abs().max() > 0


def test_float32_rk4_reset_clears_only_selected_accumulation_errors():
    env = cohort(solver="rk4", substeps=32)
    env._rhs = lambda x, *unused: torch.full_like(x, 1e-5)
    env.step(action())
    before = env._rk4_compensation.clone()
    assert before.abs().max() > 0
    env.reset(torch.tensor([False, True, False]))
    assert not env._rk4_compensation[1].any()
    torch.testing.assert_close(env._rk4_compensation[[0, 2]], before[[0, 2]])
    env.full_reset()
    assert not env._rk4_compensation.any()


@pytest.mark.parametrize("selection", [torch.tensor([1]), torch.tensor([False, True, False])])
def test_reset_clears_selected_patient_mid_meal_and_preserves_other_rows(selection):
    env = cohort(solver="rk4")
    inputs = action(cho=45.0)
    env.step(inputs)
    states_before = env.states.clone()
    histories_before = {name: getattr(env, name).clone() for name in env._RESET_FLOATS}
    clock_before = env.t().clone()
    env.reset(selection)
    torch.testing.assert_close(env.states[1], env._initial_states[1])
    torch.testing.assert_close(env.states[[0, 2]], states_before[[0, 2]])
    torch.testing.assert_close(env.t(), clock_before)
    assert not env.is_eating[1]
    for name in env._RESET_FLOATS:
        assert (getattr(env, name)[1] == 0).all()
        torch.testing.assert_close(getattr(env, name)[[0, 2]], histories_before[name][[0, 2]])
    assert (inputs["insulin"] == 0.01).all(), "reset must not mutate caller actions"
    env.step(action())
    # An independent new patient sees exactly the same first step after reset.
    fresh = cohort(solver="rk4")
    fresh.step(action())
    torch.testing.assert_close(env.states[1], fresh.states[1])


def test_full_and_empty_reset():
    env = cohort(solver="rk4", dtype=torch.float64)
    env.step(action(cho=45))
    before = env.states.clone()
    env.reset(torch.tensor([], dtype=torch.long))
    torch.testing.assert_close(env.states, before)
    env.full_reset()
    torch.testing.assert_close(env.states, env._initial_states)
    assert env.t().item() == 0
    assert not env.is_eating.any()
    assert all(not getattr(env, name).any() for name in env._RESET_FLOATS)


def test_batch_does_not_change_patient_trajectories_beyond_tolerance():
    batch = cohort(dtype=torch.float64)
    singles = [setup_envs("cpu", [name], 1, 0, dtype=torch.float64) for name in NAMES]
    for minute in range(8):
        inputs = action(cho=20 if minute == 0 else 0, insulin=0.02)
        batch.step(inputs)
        for row, single in enumerate(singles):
            single.step({key: value[row:row + 1] for key, value in inputs.items()})
    torch.testing.assert_close(batch.states, torch.cat([single.states for single in singles]),
                               rtol=2e-7, atol=2e-6)


@pytest.mark.parametrize("options", [dict(solver="euler"), dict(substeps=0),
                                      dict(substeps=True), dict(dtype=torch.float16),
                                      dict(rtol=0)])
def test_invalid_solver_configuration_rejected(options):
    with pytest.raises(ValueError):
        cohort(**options)


@pytest.mark.skipif(os.environ.get("GLUCOENV_TEST_COMPILE") != "1",
                    reason="opt-in compiler test; set GLUCOENV_TEST_COMPILE=1")
def test_compiled_rhs_matches_eager():
    eager = cohort(solver="rk4")
    compiled = cohort(solver="rk4", compile=True)
    eager.step(action(cho=45))
    compiled.step(action(cho=45))
    torch.testing.assert_close(compiled.states, eager.states, rtol=2e-5, atol=2e-5)
