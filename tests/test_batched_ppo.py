"""Row isolation, native PPO parity, simulator parity and exact continuation."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest
import torch

from benchmarks.batched_ppo import benchmark
from glucoenv.learning.batched_ppo import BatchedPPO
from glucoenv.learning.batched_rollout import BatchedRollout
from glucoenv.learning.batched_train import main, run_batched_training
from glucoenv.learning.checkpoint import read_checkpoint
from glucoenv.learning.evaluate import main as evaluate
from glucoenv.learning.policy import load_policy
from glucoenv.learning.task import normalize_observation, normalized_to_insulin
from glucoenv.learning.train import TrainConfig, _make_agent, _make_environment


def configs():
    first = TrainConfig(algorithm='ppo-feedforward', patients=('adult#001', 'adult#002'),
                        training_scenarios=('easy', 'moderate'), seed=11, n_envs=4, horizon=4,
                        solver='rk4', substeps=2, hidden=8, total_transitions=32, eval_score_minutes=5,
                        epochs=2, minibatch_size=6, eval_interval_transitions=16)
    return [first, replace(first, seed=12, patients=('adolescent#001',), lr=.0007, clip=.1, gamma=.98,
                           max_grad_norm=.4, gae_lambda=.9, value_coef=.6, entropy_coef=.01)]


def equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires CUDA'))])
def test_matches_independent_native_updates_with_identical_minibatches(device):
    rows = [replace(c, device=device) for c in configs()]
    packed = BatchedPPO(rows)
    collector = BatchedRollout(rows, packed)
    references = []
    for row in rows:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(row.seed)
            references.append(_make_agent(row, (12, 2)))
    for _ in range(2):
        rollout = collector.collect()
        rollout['terminated'][1, 0, 0] = True
        rollout['truncated'] = torch.zeros_like(rollout['terminated'])
        rollout['truncated'][2, 1, 0] = True
        perms, noise = packed._plan()
        with patch.object(packed, '_plan', return_value=(perms, noise)):
            results = packed.update(rollout)
        for i, ref in enumerate(references):
            singles = {key: value[:, i].contiguous() for key, value in rollout.items()}
            draws = [chunk for epoch in noise[:, i] for chunk in epoch.split(packed.size)]
            with patch('torch.randperm', side_effect=perms[:, i].unbind()), patch('torch.randn_like', side_effect=draws):
                expected = ref.update(singles)
            actual = packed.export(i)
            for key in ('actor_steps', 'critic_steps', 'interactions', 'actor_early_stopped'):
                assert results[i][key] == expected[key]
            for key in ('actor_loss', 'critic_loss', 'approx_kl', 'entropy'):
                assert results[i][key] == pytest.approx(expected[key], abs=2e-5)
            for name in ('actor', 'critic'):
                torch.testing.assert_close(getattr(actual, name).state_dict(), getattr(ref, name).state_dict(),
                                           atol=2e-5, rtol=0.)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires CUDA'))])
def test_native_rng_matches_independent_agents_including_kl_stop(device):
    rows = [replace(c, device=device) for c in configs()]
    packed = BatchedPPO(rows, native_rng=True)
    rollout = BatchedRollout(rows, packed).collect()
    rollout['old_log_probs'][:, 0].add_(1.)
    stats = packed.update(rollout)
    assert stats[0]['actor_steps'] == 0 < stats[1]['actor_steps']
    restored = BatchedPPO(rows, native_rng=True)
    restored.load_checkpoint_state(packed.checkpoint_state())
    equal(packed.checkpoint_state(), restored.checkpoint_state())
    for i, cfg in enumerate(rows):
        with torch.random.fork_rng(devices=[] if device == 'cpu' else [0]):
            torch.default_generator.manual_seed(cfg.seed)
            if device == 'cuda':
                torch.cuda.manual_seed(cfg.seed)
            agent = _make_agent(cfg, (12, 2))
            data = {key: value[:, i].contiguous() for key, value in rollout.items()}
            for t in range(cfg.horizon):
                sample = agent.collect(data['obs'][t])
                torch.testing.assert_close(sample['raw_action'], data['raw_actions'][t], atol=2e-5, rtol=0)
            ref = agent.update(data)
            assert stats[i]['actor_steps'] == ref['actor_steps']
            state = torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state()
            equal(packed.rollout_rng[i].get_state(), state)
            actual = packed.export(i)
            for name in ('actor', 'critic'):
                torch.testing.assert_close(getattr(actual, name).state_dict(), getattr(agent, name).state_dict(),
                                           atol=2e-5, rtol=0)


def test_kl_stops_only_one_actor_and_keeps_its_adam_history():
    rows = configs()
    a, b = BatchedPPO(rows), BatchedPPO(rows)
    left, right = BatchedRollout(rows, a), BatchedRollout(rows, b)
    a.update(left.collect())
    b.update(right.collect())
    previous = a.checkpoint_state()
    changed = left.collect()
    changed['old_log_probs'][:, 0].add_(1.)
    stats = a.update(changed)
    b.update(right.collect())
    assert stats[0]['actor_steps'] == 0 and stats[0]['critic_steps'] > 0
    assert stats[1]['actor_steps'] > 0
    for key, tensor in a._state().items():
        if key.startswith('actor_'):
            equal(tensor[0], previous['tensors'][key][0])
        equal(tensor[1], b._state()[key][1])
    equal(left.collect()['obs'][:, 1], right.collect()['obs'][:, 1])


def test_joint_simulator_matches_seeded_single_fits_across_noise_refill_and_reset():
    rows = [replace(cfg, horizon=32, total_transitions=128) for cfg in configs()]
    packed = BatchedPPO(rows)
    collector = BatchedRollout(rows, packed)
    collector.env.env.states[0, 12] = 0.
    rollout = collector.collect()
    assert rollout['terminated'][0, 0, 0]
    for i, cfg in enumerate(rows):
        env = _make_environment(cfg)
        obs, _ = env.reset(seed=cfg.seed)
        if i == 0:
            env.env.states[0, 12] = 0.
        lanes = slice(i * cfg.n_envs, (i + 1) * cfg.n_envs)
        equal(env.scenario.meal_times, collector.env.scenario.meal_times[lanes])
        equal(env.scenario.meals, collector.env.scenario.meals[lanes])
        for t in range(cfg.horizon):
            norm = normalize_observation(obs, env.sensor.min(), env.sensor.max(), cfg.max_insulin)
            equal(norm, rollout['obs'][t, i])
            insulin = normalized_to_insulin(rollout['actions'][t, i], cfg.max_insulin, cfg.action_curve)
            obs, reward, done, _ = env.step(insulin)
            equal(reward, rollout['rewards'][t, i])
            equal(done, rollout['terminated'][t, i])
        equal(env.env.states, collector.env.env.states[lanes])
        equal(env.sensor._last_noise, collector.env.sensor._last_noise[lanes])


def test_batch_cli_resume_and_export(tmp_path):
    rows = configs()
    path = tmp_path / 'group.json'
    path.write_text(json.dumps([asdict(r) for r in rows]))
    assert main(['--configs', str(path), '--output', str(tmp_path / 'full')]) == 0
    full = json.loads((tmp_path / 'full' / 'result.json').read_text())
    paused = run_batched_training(rows, tmp_path / 'pause', stop_after_transitions=16)
    assert paused['status'] == 'incomplete' and paused['policies'] == []
    resumed = run_batched_training(rows, tmp_path / 'restart', resume=tmp_path / 'pause')
    assert full['status'] == resumed['status'] == 'completed'
    assert resumed['evaluation_count_per_policy'] == 3
    assert full['attempt_transitions'] == 64 and resumed['attempt_transitions'] == 32
    assert resumed['elapsed_seconds_total'] > paused['elapsed_seconds_total']
    left, right = [read_checkpoint(result['checkpoint']['path'])['payload'] for result in (full, resumed)]
    for key in ('agent', 'environment', 'runner_state'):
        equal(left[key], right[key])
    for i in range(2):
        policy = load_policy(resumed['policies'][i]['path'])
        assert policy.config['seed'] == rows[i].seed and policy.config['batch_row'] == i
        expected = BatchedPPO(rows)
        expected.load_checkpoint_state(left['agent'])
        equal(policy.module.state_dict(), expected.export(i).actor.state_dict())
    with pytest.raises(ValueError, match='configuration mismatch'):
        run_batched_training(rows[::-1], tmp_path / 'invalid', resume=tmp_path / 'pause')
    with pytest.raises(FileExistsError):
        run_batched_training(rows, tmp_path / 'full')


def test_invalid_configurations_and_rollouts_fail_explicitly():
    first, second = configs()
    with pytest.raises(ValueError, match='only implements'):
        BatchedPPO([replace(first, algorithm='sac')])
    with pytest.raises(ValueError, match='matching'):
        BatchedPPO([first, replace(second, epochs=3)])
    with pytest.raises(ValueError, match='fixed RK4'):
        row = replace(first, solver='dopri5')
        BatchedRollout([row], BatchedPPO([row]))
    agent = BatchedPPO([first])
    rollout = BatchedRollout([first], agent).collect()
    rollout['actions'].add_(2.)
    with pytest.raises(ValueError, match='tanh'):
        agent.update(rollout)
    rollout['rewards'][0, 0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        agent.update(rollout)


def test_60_independent_policies_in_one_update():
    first = configs()[0]
    rows = [replace(first, patients=(f'{cohort}#{i:03d}',), eval_patients=('child#001',), seed=seed, n_envs=16,
                    horizon=2, total_transitions=32, minibatch_size=32, epochs=1)
            for cohort in ('adult', 'adolescent') for i in range(1, 11) for seed in (1, 2, 3)]
    agent = BatchedPPO(rows)
    collector = BatchedRollout(rows, agent)
    assert collector.env.n_env == 960
    stats = agent.update(collector.collect())
    assert len(stats) == 60 and all(r['actor_steps'] == r['critic_steps'] == 1 for r in stats)


def test_benchmark_accounts_for_all_rows_and_excludes_failed_candidates(tmp_path):
    first, second = configs()
    rows = [replace(c, total_transitions=16) for c in (first, replace(second, epochs=1))]
    result = benchmark(rows, tmp_path / 'probe', [1, 2])
    assert {r['candidate'] for r in result['ranking']} == {'reference', 'packed-1'}
    reference, single, unsupported = result['records']
    assert reference['completed'] == single['completed'] == 2
    assert 'matching' in unsupported['failure']
    assert single['transitions_per_second'] * single['seconds'] == pytest.approx(32)


def test_periodic_checkpoint_retention_preserves_validation_and_previous_attempt(tmp_path):
    rows = [replace(c, total_transitions=64, checkpoint_keep_recent=1, checkpoint_interval_updates=1,
                    eval_interval_transitions=0) for c in configs()]
    pause = run_batched_training(rows, tmp_path / 'pause', stop_after_transitions=32)
    retained = sorted(p.stem for p in (tmp_path / 'pause' / 'checkpoints').glob('*.pt'))
    assert retained == ['update-00000000', 'update-00000002']
    result = run_batched_training(rows, tmp_path / 'resume', resume=tmp_path / 'pause')
    assert result['interactions_per_policy'] == 64
    assert read_checkpoint(pause['checkpoint']['path'])['manifest']['sha256'] == pause['checkpoint']['sha256']


def test_same_cohort_protocol_requires_explicit_disjoint_seed_banks(tmp_path):
    first = configs()[0]
    with pytest.raises(ValueError, match='disjoint'):
        replace(first, eval_patients=first.patients).validate()
    cfg = replace(first, holdout_by_protocol_seed=True, eval_patients=first.patients,
                  test_patients=first.patients, total_transitions=16, eval_seeds=(4101,))
    with pytest.raises(ValueError, match='disjoint'):
        replace(cfg, eval_seeds=(cfg.seed,)).validate()
    with pytest.raises(ValueError, match='across rows'):
        run_batched_training([cfg, replace(cfg, seed=4101, eval_seeds=(4102,))], tmp_path / 'bad')
    result = run_batched_training([cfg, replace(cfg, seed=12, eval_seeds=(4102,))], tmp_path / 'train')
    args = ['--checkpoint', result['policies'][0]['path'], '--output', str(tmp_path / 'test'),
            '--split', 'test', '--minutes', '5']
    with pytest.raises(ValueError, match='checkpoint cohort'):
        evaluate(args + ['--patients', 'adult#003', '--seeds', '8101'])
    args += ['--patients', ','.join(cfg.patients)]
    for forbidden in (cfg.seed, 12, 4101, 4102):
        with pytest.raises(ValueError, match='overlap'):
            evaluate(args + ['--seeds', str(forbidden)])
    assert evaluate(args + ['--seeds', '8101']) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA qualification requires a free GPU')
def test_cuda_graphs_match_eager_across_replays_and_kl_stops(tmp_path):
    pytest.importorskip('triton')
    rows = [replace(c, device='cuda', solver='rk4-fused', substeps=32, minibatch_size=4,
                    horizon=8, total_transitions=160, eval_interval_transitions=0) for c in configs()]
    eager, graphs = BatchedPPO(rows), BatchedPPO(rows, cuda_graphs=True)
    a, b = BatchedRollout(rows, eager), BatchedRollout(rows, graphs)
    for _ in range(5):
        x, y = a.collect(), b.collect()
        equal(x, y)
        x['old_log_probs'][:, 0].add_(1.)
        y['old_log_probs'][:, 0].add_(1.)
        equal(eager.update(x), graphs.update(y))
        equal(eager.checkpoint_state(), graphs.checkpoint_state())
    full = run_batched_training(rows, tmp_path / 'complete', cuda_graphs=True)
    pause = run_batched_training(rows, tmp_path / 'pause', cuda_graphs=True, stop_after_transitions=64)
    resumed = run_batched_training(rows, tmp_path / 'resume', cuda_graphs=True, resume=pause['checkpoint']['path'])
    lhs, rhs = [read_checkpoint(r['checkpoint']['path'])['payload'] for r in (full, resumed)]
    for key in ('environment', 'agent', 'runner_state'):
        equal(lhs[key], rhs[key])
