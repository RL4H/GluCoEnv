import numpy as np
import pytest
import torch
from glucoenv import T1DEnv
from glucoenv.env.memory import Memory
from glucoenv.env.reward import risk_index


def make(**kw):
    return T1DEnv.make(env='adolescent#001', n_env=2, device='cpu', solver='rk4', substeps=4,
                       env_type='eval', **kw)


def test_string_and_total_patient_count():
    env = make()
    assert env.patient_params == ['adolescent#001'] * 2
    assert T1DEnv.make(env=['adult#001', 'child#001'], solver='rk4').n_env == 2
    with pytest.raises(ValueError):
        T1DEnv.make(env=['adult#001', 'child#001'], n_env=1)
    with pytest.raises(ValueError):
        T1DEnv.make(env='not-a-patient')


@pytest.mark.parametrize('obs_type,shape', [('current',(2,1)), ('past_history',(2,12,2))])
def test_reset_shape_seed_and_no_autograd(obs_type,shape):
    env = make(obs_type=obs_type)
    obs, done = env.reset(seed=42)
    assert tuple(obs.shape) == shape
    assert not done.any()
    action = torch.full((2, 1), .01, requires_grad=True)
    first = env.step(action)[0]
    env.reset(seed=42)
    second = env.step(action)[0]
    torch.testing.assert_close(first, second)
    assert not second.requires_grad
    assert not env.env.states.requires_grad
    with pytest.raises(ValueError):
        env.step(torch.zeros(3,1))


def test_individual_reset_clears_episode_not_peers():
    env = make(obs_type='past_history')
    env.step(torch.full((2,1), .02))
    env.env.planned_meal.fill_(30)
    env.prev_ma.fill_(50)
    before = env.env.states[1].clone()
    peer_time = env.t0[1].clone()
    env.reset_env(torch.tensor([True, False]))
    torch.testing.assert_close(env.env.states[1], before)
    torch.testing.assert_close(env.t0[1], peer_time)
    assert env.env.planned_meal[0].item() == 0
    assert env.env.planned_meal[1].item() == 30
    assert env.prev_ma[0].item() == 0
    assert torch.all(env.CGM_hist[0,:-1] == 40)
    assert env.CGM_hist[0,-1] >= env.sensor.min()
    assert torch.all(env.ins_hist[0] == 0)


def test_autoreset_returns_fresh_observation_and_terminal_metadata():
    env = make(obs_type='past_history')
    # Force just one patient's terminal criterion independent of numerical dynamics.
    def step(_):
        env.env.states[0,12] = 0
    env.env.step = step
    obs, reward, done, info = env.step(torch.zeros(2,1))
    assert done[0].item() and not done[1].item()
    assert torch.all(obs[0,:-1,0] == 40) and torch.all(obs[0,:,1] == 0)
    assert obs[0,-1,0] >= env.sensor.min()
    assert info['_terminal_observation'][0].item()
    assert info['terminal_observation'][0,-1,0] != obs[0,-1,0]
    assert not obs.requires_grad and torch.isfinite(reward).all()


def test_memory_preserves_all_patient_trajectories():
    env = make()
    mem = Memory('cpu', env, 1)
    values = torch.tensor([[1.], [2.]])
    mem.update(0, values, values+1, values+2, values+3, values+4, values+5)
    torch.testing.assert_close(mem.glucose[0], values.flatten())
    assert mem.glucose[0,0] != mem.glucose[0,1]


def test_risk_index_does_not_mutate_history():
    history = torch.tensor([[0., 100.]])
    original = history.clone()
    assert torch.isfinite(risk_index(history,2)[-1]).all()
    torch.testing.assert_close(history, original)


def test_multiday_meal_announcement_delta():
    env = make()
    env.scenario.meal_times.fill_(600)
    env.scenario.meals.fill_(50)
    meal, delta = env.scenario.meal_announcement(torch.full((2,1), 1440+590), 20)
    assert torch.all(meal == 50) and torch.all(delta == 10)


@pytest.mark.parametrize('sensor', ['GuardianRT', 'Dexcom', 'Navigator'])
def test_initial_sensor_sample_and_hold_matches_native_timing(sensor):
    env = make(sensor=sensor)
    # A deterministic fake BG(t)=100+t isolates sensor cadence from physiology.
    env.env.observation = lambda: env.const_ones * (100 + env._elapsed_minutes)
    env.env.step = lambda action: None
    env.sensor._noise_generator.noise.zero_()
    env.sensor.measure(env.env, sample=True)
    obs, _, _, _ = env.step(torch.zeros(2,1))
    # Native initial t0 sample is held for sample_minutes-1 minutes; last minute
    # receives BG( sample_minutes ), so the average is exactly101.
    torch.testing.assert_close(obs, torch.full((2,1), 101.))


def test_full_and_partial_reset_observations_stay_within_sensor_bounds():
    env = make()
    obs, _ = env.reset(seed=3)
    assert torch.all(obs >= env.sensor.min()) and torch.all(obs <= env.sensor.max())
    env.reset_env(torch.tensor([True, False]))
    obs = env.step(torch.zeros(2,1))[0]
    assert torch.all(obs >= env.sensor.min()) and torch.all(obs <= env.sensor.max())
