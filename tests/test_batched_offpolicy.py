"""Independent SAC/TD3 fits, replay, admission, and continuation on shared lanes."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest
import torch

from benchmarks.batched_training import benchmark
from glucoenv.learning.batch_memory import GIB, MIB, check_batch_memory, estimate_batch_memory
from glucoenv.learning.batched_offpolicy import BatchedOffPolicy
from glucoenv.learning.batched_replay import BatchedReplay
from glucoenv.learning.batched_train import main, preflight, run_batched_training
from glucoenv.learning.checkpoint import read_checkpoint
from glucoenv.learning.policy import export_policy, load_policy
from glucoenv.learning.replay import ReplayBuffer
from glucoenv.learning.train import TrainConfig, _make_agent


def rows(algorithm='sac'):
    a = TrainConfig(algorithm=algorithm, seed=11, patients=('adult#001', 'adult#002'),
                    training_scenarios=('moderate', 'easy'), n_envs=4, hidden=8, solver='rk4', substeps=2,
                    total_transitions=32, eval_score_minutes=5, eval_interval_transitions=16,
                    learning_starts=5, replay_capacity=9, replay_batch_size=6, utd_denominator=3)
    return [a, replace(a, seed=12, patients=('adolescent#001',), gamma=.91, tau=.07)]


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            equal(left, right)
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        assert a == b


def data(k, size, generator, device='cpu'):
    def draw(*shape):
        return torch.randn(k, size, *shape, generator=generator).to(device)
    return dict(obs=draw(12, 2), actions=draw(1).tanh(), rewards=draw(1),
                next_obs=draw(12, 2), terminated=draw(1) > .4)


def test_batched_ring_matches_separate_replay_including_oversize_and_rng_resume():
    rng = torch.Generator().manual_seed(983)
    seeds = [123, 246, 912]
    batch = BatchedReplay(7, seeds, 'cpu')
    singles = [ReplayBuffer(7, (12, 2), generator=torch.Generator().manual_seed(s + 7919)) for s in seeds]
    for size in (2, 4, 11, 3):
        items = data(3, size, rng)
        batch.add(*items.values())
        sampled = batch.sample(19)
        for i, ref in enumerate(singles):
            ref.add(*(t[i] for t in items.values()))
            equal({k: t[i] for k, t in sampled.items()}, ref.sample(19))
            assert batch.pointer == ref.pointer and batch.size == ref.size
    state = batch.state_dict()
    restored = BatchedReplay(7, seeds, 'cpu')
    restored.load_state_dict(state)
    equal(batch.sample(23), restored.sample(23))
    with pytest.raises(ValueError, match='Invalid batched replay'):
        restored.load_state_dict(dict(state, pointer=7))
    with pytest.raises(ValueError, match='Invalid replay field'):
        restored.load_state_dict(dict(state, terminal=state['terminal'].float()))


@pytest.mark.parametrize('starts,num,den', [(0, 2, 1), (7, 3, 5), (5, 1, 8)])
def test_scheduled_sampling_uses_only_available_transitions_across_blocks(starts, num, den):
    cfg = replace(rows()[0], learning_starts=starts, utd_numerator=num, utd_denominator=den,
                  replay_batch_size=11, replay_capacity=31)
    ring = BatchedReplay(cfg.replay_capacity, [111, 222], 'cpu')
    single = BatchedReplay(cfg.replay_capacity, [222], 'cpu')
    rng = torch.Generator().manual_seed(84)
    steps = updates = credit = 0
    while updates < 70:
        items = data(2, cfg.n_envs, rng)
        ring.add(*items.values())
        single.add(*(v[1:] for v in items.values()))
        warm = min(cfg.n_envs, max(0, starts - steps))
        credit += (cfg.n_envs - warm) * num
        steps += cfg.n_envs
        while credit >= den and ring.size >= cfg.replay_batch_size:
            sampled = ring.sample_scheduled(cfg, updates)
            equal({k: v[1:] for k, v in sampled.items()}, single.sample_scheduled(cfg, updates))
            if updates == 34:
                restored = BatchedReplay(cfg.replay_capacity, [111, 222], 'cpu')
                restored.load_state_dict(ring.state_dict())
                equal(sampled, restored.sample_scheduled(cfg, updates))
                ring = restored
            credit -= den
            updates += 1
    with pytest.raises(ValueError, match='scheduled update'):
        BatchedReplay(cfg.replay_capacity, [111], 'cpu').sample_scheduled(cfg, 0)


@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
def test_noise_block_continuation_and_row_order(algorithm):
    configs = rows(algorithm)
    learner = BatchedOffPolicy(configs)
    single = BatchedOffPolicy(configs[1:])
    for i in range(73):
        warm = [4, 1, 0][min(i, 2)]
        equal(learner.action_noise(warm)[1:], single.action_noise(warm))
        equal(learner._draw('optimizer')[1:], single._draw('optimizer'))
        if i in (0, 33, 65):
            new = BatchedOffPolicy(configs)
            new.load_checkpoint_state(learner.checkpoint_state())
            learner = new


@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='Requires CUDA'))])
def test_native_parity_with_warmup_terminals_and_actor_delay(algorithm, device):
    configs = [replace(r, device=device) for r in rows(algorithm)]
    agent = BatchedOffPolicy(configs, native_rng=True)
    generator = torch.Generator().manual_seed(239)
    batches = [data(2, agent.batch_size, generator, device) for _ in range(6)]
    actions, diagnostics = [], []
    for warm, samples in zip((4, 1, 0, 0, 0, 0), batches):
        obs = samples['obs'][:, :agent.n]
        warm_mask = torch.arange(agent.n, device=device)[None, :, None] < warm
        actions.append(agent.act(obs, agent.action_noise(warm), warm_mask))
        diagnostics.append(agent.update(samples).clone())
    assert agent.actor_updates == (6 if algorithm == 'sac' else 3)
    for i, cfg in enumerate(configs):
        with torch.random.fork_rng(devices=[] if device == 'cpu' else [0]):
            torch.default_generator.manual_seed(cfg.seed)
            if device == 'cuda':
                torch.cuda.manual_seed(cfg.seed)
            reference = _make_agent(cfg, (12, 2))
            for j, batch in enumerate(batches):
                single = {k: v[i] for k, v in batch.items()}
                warm = (4, 1, 0, 0, 0, 0)[j]
                parts = []
                if warm:
                    parts.append(2 * torch.rand(warm, 1, device=device) - 1)
                if warm < agent.n:
                    parts.append(reference.act(single['obs'][warm:agent.n]))
                torch.testing.assert_close(actions[j][i], torch.cat(parts), atol=2e-5, rtol=0)
                result = reference.update(single)
                for key, metric in zip(agent.metrics, diagnostics[j][i]):
                    if key in result:
                        torch.testing.assert_close(metric, result[key], atol=2e-5, rtol=2e-5)
            equal(agent.rollout_rng[i].get_state(),
                  torch.get_rng_state() if device == 'cpu' else torch.cuda.get_rng_state())
            for name, params in agent.params.items():
                if name == 'alpha':
                    torch.testing.assert_close(params['log'][i].squeeze(), reference.log_alpha, atol=2e-5, rtol=0)
                else:
                    torch.testing.assert_close({k: v[i] for k, v in params.items()},
                                               getattr(reference, name).state_dict(), atol=2e-5, rtol=0)


@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
def test_wide_group_perturbation_is_local_to_one_row(algorithm):
    configs = [replace(rows(algorithm)[0], seed=i) for i in range(12)]
    left, right = BatchedOffPolicy(configs), BatchedOffPolicy(configs)
    rng = torch.Generator().manual_seed(56)
    for _ in range(4):
        batch = data(len(configs), left.batch_size, rng)
        left.update(batch)
        batch['rewards'][0].add_(100.)
        right.update(batch)
    for name, params in left.params.items():
        for key, value in params.items():
            equal(value[1:], right.params[name][key][1:])
    assert not torch.equal(left.params['critic']['q1.4.bias'][0], right.params['critic']['q1.4.bias'][0])


@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
@pytest.mark.parametrize('pause_at', [4, 20])
def test_group_resume_and_individual_export(tmp_path, algorithm, pause_at):
    configs = rows(algorithm)
    full = run_batched_training(configs, tmp_path / 'full')
    pause = run_batched_training(configs, tmp_path / 'pause', stop_after_transitions=pause_at)
    assert pause['status'] == 'incomplete' and pause['policies'] == []
    resumed = run_batched_training(configs, tmp_path / 'resume', resume=tmp_path / 'pause')
    assert full['status'] == resumed['status'] == 'completed'
    assert resumed['evaluation_count_per_policy'] == 3
    assert resumed['attempt_transitions'] == (32 - pause_at) * 2
    assert resumed['critic_updates_per_policy'] == 9 and resumed['replay_size_per_policy'] == 9
    assert resumed['actor_updates_per_policy'] == (9 if algorithm == 'sac' else 4)
    a, b = [read_checkpoint(r['checkpoint']['path'])['payload'] for r in (full, resumed)]
    for key in ('agent', 'replay', 'environment', 'runner_state'):
        equal(a[key], b[key])
    for i, cfg in enumerate(configs):
        actor = load_policy(resumed['policies'][i]['path'])
        assert actor.config['batch_row'] == i and actor.config['seed'] == cfg.seed
        equal(actor.module.state_dict(), {k: t[i] for k, t in b['agent']['params']['actor'].items()})
    with pytest.raises(ValueError, match='individual actor'):
        export_policy(resumed['checkpoint']['path'], tmp_path / 'wrong.pt')
    with pytest.raises(ValueError, match='configuration mismatch'):
        run_batched_training(configs[::-1], tmp_path / 'wrong', resume=tmp_path / 'pause')


@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
def test_benchmark_compares_all_rows_with_native_runs(tmp_path, algorithm):
    configs = rows(algorithm)
    result = benchmark(configs, tmp_path / 'trial', [2], native_rng=True)
    assert {item['candidate'] for item in result['ranking']} == {'reference', 'packed-2'}
    root = tmp_path / 'trial' / 'trial-00'
    for i, cfg in enumerate(configs):
        native = load_policy(root / 'reference' / f'group-{i:03d}' / 'policy.pt')
        packed = load_policy(root / 'packed-2' / 'group-000' / f'row-{i:03d}' / 'policy.pt')
        torch.testing.assert_close(native.module.state_dict(), packed.module.state_dict(), atol=2e-5, rtol=0)


@pytest.mark.parametrize('native_rng', [False, True])
def test_large_update_debt_resumes_before_validation_or_another_action(tmp_path, native_rng):
    configs = [replace(c, total_transitions=12, eval_interval_transitions=8, replay_batch_size=8,
                       learning_starts=0, utd_numerator=4, utd_denominator=1,
                       checkpoint_interval_updates=10, checkpoint_keep_recent=5) for c in rows('td3')]
    full = run_batched_training(configs, tmp_path / 'full', native_rng=native_rng)
    step = tmp_path / 'full' / 'checkpoints' / 'step-000000000008-update-00000010.pt'
    state = read_checkpoint(step)['payload']
    assert state['agent']['credit'] == 22 and state['runner_state']['last_validation'] == 0
    resumed = run_batched_training(configs, tmp_path / 'resume', resume=step, native_rng=native_rng)
    assert resumed['critic_updates_per_policy'] == 48 and resumed['evaluation_count_per_policy'] == 3
    a, b = [read_checkpoint(r['checkpoint']['path'])['payload'] for r in (full, resumed)]
    for key in ('agent', 'replay', 'environment', 'runner_state'):
        equal(a[key], b[key])


def test_rejects_incompatible_groups_and_insufficient_updates():
    a, b = rows('td3')
    for changed in (replace(b, algorithm='sac'), replace(b, actor_delay=3), replace(b, lr=.2),
                    replace(b, learning_starts=6), replace(b, utd_denominator=5), replace(b, replay_capacity=10)):
        with pytest.raises(ValueError, match='matching'):
            preflight([a, changed])
    with pytest.raises(ValueError, match='post-warmup'):
        preflight([replace(a, learning_starts=30)])
    with pytest.raises(ValueError, match='align'):
        preflight([replace(a, eval_interval_transitions=5)])
    with pytest.raises(ValueError, match='Empty'):
        check_batch_memory([])


@pytest.mark.parametrize('algorithm', ['sac', 'td3', 'ppo-feedforward'])
def test_sizing_uses_free_memory_and_scales_with_device(algorithm):
    cfg = replace(rows(algorithm)[0], algorithm=algorithm, horizon=4, replay_capacity=1_000_000,
                  hidden=64, replay_batch_size=256, device='cuda')
    group = [cfg] * 60
    small = estimate_batch_memory(group, free_bytes=8*GIB, total_bytes=80*GIB)
    large = estimate_batch_memory(group, free_bytes=80*GIB, total_bytes=80*GIB)
    assert small['budget_bytes'] == 8*GIB*4//5 and large['fits']
    assert large['suggested_max_policies'] > small['suggested_max_policies']
    if algorithm == 'ppo-feedforward':
        assert small['replay_bytes'] == 0
    else:
        assert small['replay_bytes'] == 60 * 201_000_000
        assert not small['fits'] and 6 < small['suggested_max_policies'] < 60
    low = estimate_batch_memory([cfg], free_bytes=512*MIB)
    assert not low['fits'] and low['suggested_max_policies'] == 0
    assert estimate_batch_memory([cfg], cuda_graphs=True)['estimated_total_bytes'] > (
        estimate_batch_memory([cfg])['estimated_total_bytes'])


def test_unindexed_cuda_resolves_current_device_and_rechecks_on_launch(tmp_path):
    group = [replace(rows()[0], device='cuda', replay_capacity=1_000_000)] * 8
    with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.current_device', return_value=2), \
            patch('torch.cuda.mem_get_info', side_effect=[(8*GIB, 24*GIB), (2*GIB, 24*GIB)]) as query:
        plan = preflight(group)
        assert plan['fits'] and plan['device'] == 'cuda:2'
        with pytest.raises(MemoryError, match='Try groups of at most'):
            run_batched_training(group, tmp_path / 'busy')
        query.assert_called_with(torch.device('cuda:2'))
        assert not (tmp_path / 'busy').exists()


@pytest.mark.parametrize('algorithm', ['sac', 'td3', 'ppo-feedforward'])
def test_preflight_and_live_guard_before_any_allocation(tmp_path, algorithm, capsys):
    cfg = replace(rows(algorithm)[0], algorithm=algorithm, horizon=4, device='cuda:1',
                  replay_capacity=1_000_000, solver='rk4-fused')
    configs = [cfg] * 8
    path = tmp_path / 'rows.json'
    path.write_text(json.dumps([asdict(c) for c in configs]))
    output = tmp_path / 'oversize'
    with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=2), \
            patch('torch.cuda.mem_get_info', return_value=(500*MIB, 24*GIB)) as query, \
            patch('glucoenv.learning.batched_offpolicy._make_agent') as model, \
            patch('glucoenv.learning.batched_ppo.PPOAgent') as ppo, \
            patch('glucoenv.learning.batched_train.BatchedReplay') as replay:
        assert main(['--configs', str(path), '--preflight', '--cuda-graphs']) == 2
        plan = json.loads(capsys.readouterr().out)
        assert not plan['fits'] and plan['budget_bytes'] == 0 and plan['cuda_graphs']
        with pytest.raises(MemoryError, match='Even one policy'):
            run_batched_training(configs, output, cuda_graphs=True)
        assert query.call_count == 2
        query.assert_called_with(torch.device('cuda:1'))
        assert not output.exists() and not model.called and not ppo.called and not replay.called
    with patch('torch.cuda.is_available', return_value=False):
        with pytest.raises(RuntimeError, match='unavailable'):
            preflight(configs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires an isolated CUDA slot')
@pytest.mark.parametrize('algorithm', ['sac', 'td3'])
def test_cuda_graphs_match_eager_and_resume_on_both_update_branches(algorithm, tmp_path):
    pytest.importorskip('triton')
    group = [replace(c, device='cuda', solver='rk4-fused', substeps=32, total_transitions=96,
                     eval_interval_transitions=0) for c in rows(algorithm)]
    eager = run_batched_training(group, tmp_path / 'eager')
    graph = run_batched_training(group, tmp_path / 'graph', cuda_graphs=True)
    pause = run_batched_training(group, tmp_path / 'pause', cuda_graphs=True, stop_after_transitions=44)
    resumed = run_batched_training(group, tmp_path / 'resume', cuda_graphs=True, resume=pause['checkpoint']['path'])
    a, b, c = [read_checkpoint(r['checkpoint']['path'])['payload'] for r in (eager, graph, resumed)]
    # Eager and graph Adam have different capture flags by construction.
    for name in a['agent']['optimizers']:
        settings = a['agent']['optimizers'][name]['param_groups'][0]
        assert not settings['capturable'] and b['agent']['optimizers'][name]['param_groups'][0]['capturable']
        settings['capturable'] = True
    for key in ('agent', 'replay', 'environment', 'runner_state'):
        equal(a[key], b[key])
        equal(b[key], c[key])
