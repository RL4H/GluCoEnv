"""Run these on the rented GPU; CPU-only skips are not GPU validation."""
import pytest
import torch
from glucoenv import T1DEnv
from glucoenv.env.core import setup_envs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GPU required')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('solver', ['dopri5', 'rk4'])
def test_patient_cpu_cuda_trajectories(dtype, solver):
    names = ['adolescent#001', 'adult#001', 'child#001']
    cpu = setup_envs('cpu', names, 3, 0, dtype=dtype, solver=solver, substeps=8)
    gpu = setup_envs('cuda', names, 3, 0, dtype=dtype, solver=solver, substeps=8)
    for minute in range(60):
        action = {'CHO': torch.full((3,1), 45. if minute == 5 else 0., dtype=dtype),
                  'insulin': torch.full((3,1), .01, dtype=dtype)}
        cpu.step(action)
        gpu.step({k:v.cuda() for k,v in action.items()})
    tolerance = 2e-4 if dtype == torch.float32 else 2e-7
    torch.testing.assert_close(gpu.states.cpu(), cpu.states, rtol=tolerance, atol=tolerance)


def test_cuda_autoreset_has_fixed_shape_and_no_nonzero():
    env = T1DEnv.make(env='adult#001', n_env=32, device='cuda', solver='rk4', substeps=8)
    # Poison one row into a terminal glucose range, preserving finite dynamics.
    env.env.states[0,12] = 0
    action = torch.zeros(32,1,device='cuda')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        obs, rewards, done, info = env.step(action)
    assert obs.shape == (32,1) and torch.isfinite(rewards).all()
    assert 'aten::nonzero' not in {event.key for event in profile.key_averages()}
    env.reset_env(torch.arange(32,device='cuda') == 0)
    torch.testing.assert_close(env.env.states[0], env.env._initial_states[0])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='Two GPUs required')
def test_wrong_gpu_action_rejected_before_advancing():
    env = T1DEnv.make(env='adult#001', n_env=2, device='cuda', solver='rk4')
    before = env.env.states.clone()
    wrong = 1 if before.device.index == 0 else 0
    with pytest.raises(ValueError):
        env.step(torch.zeros(2,1,device=f'cuda:{wrong}'))
    torch.testing.assert_close(env.env.states, before)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.skipif(__import__('os').environ.get('GLUCOENV_TEST_COMPILE') != '1',
                    reason='Set GLUCOENV_TEST_COMPILE=1 to exercise real CUDA compilation')
def test_compiled_cuda_rhs_matches_eager(dtype):
    names = ['adolescent#001', 'adult#001', 'child#007']
    eager = setup_envs('cuda', names, 3, 0, dtype=dtype, solver='rk4', substeps=32)
    compiled = setup_envs('cuda', names, 3, 0, dtype=dtype, solver='rk4', substeps=32, compile=True)
    for minute in range(30):
        action = {'CHO': torch.full((3,1), 45. if minute == 1 else 0., device='cuda', dtype=dtype),
                  'insulin': torch.full((3,1), .01, device='cuda', dtype=dtype)}
        eager.step(action)
        compiled.step(action)
    torch.cuda.synchronize()
    tolerance = 2e-4 if dtype == torch.float32 else 2e-7
    torch.testing.assert_close(compiled.states, eager.states, rtol=tolerance, atol=tolerance)
