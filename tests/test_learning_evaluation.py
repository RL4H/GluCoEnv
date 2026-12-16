"""Actual bounded CPU policy evaluation: full exposure, provenance and isolation."""
from copy import deepcopy
from pathlib import Path
import hashlib
import gzip
import json
import random
import time

import numpy as np
import pytest
import torch

from glucoenv import T1DEnv
from glucoenv.learning import evaluation, metrics


def bank():
    return evaluation.make_evaluation_bank('validation', ['adult#008', 'child#008'], ['moderate'], [10000])


def options():
    return dict(solver='rk4', substeps=32, device='cpu', dtype='float64')


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = torch.nn.Dropout(.5)
        self.seen_modes = []

    def forward(self, obs):
        self.seen_modes.append((self.training, self.dropout.training))
        assert obs.ndim == 3 and obs.shape[-1] == 2
        assert bool((obs >= -1).all()) and bool((obs <= 1).all())
        # Protect the next training draw even when a policy or dependency uses
        # process RNGs during deterministic inference.
        random.random()
        np.random.random()
        torch.rand(3)
        return torch.full((obs.shape[0], 1), .01, dtype=obs.dtype, device=obs.device)


def force_terminal(**kwargs):
    env = T1DEnv.make(**kwargs)
    env.MIN_GLUCOSE = 1000000
    return env


def test_bank_freezes_exact_meals_and_disjointness():
    first, second = bank(), bank()
    assert first == second
    assert len(first['recipes']) == 2
    assert len(first['recipes'][0]['meal_grams']) == 6
    assert evaluation.verify_bank(first)
    for kwargs in (dict(training_patients=['adult#008']), dict(forbidden_patients=['child#008']),
                   dict(forbidden_protocol_seeds=[10000])):
        with pytest.raises(ValueError, match='overlap'):
            evaluation.verify_bank(first, **kwargs)
    changed = deepcopy(first)
    changed['recipes'][0]['meal_grams'][0] += 1
    with pytest.raises(ValueError, match='SHA256'):
        evaluation.verify_bank(changed)


def test_resigned_incomplete_or_duplicate_bank_still_rejected(tmp_path):
    for change in ('missing', 'duplicate'):
        changed = bank()
        changed['recipes'].pop() if change == 'missing' else changed['recipes'].append(changed['recipes'][0])
        changed['sha256'] = evaluation._digest({key: value for key, value in changed.items() if key != 'sha256'})
        with pytest.raises(ValueError, match='coverage'):
            evaluation.evaluate_policy(Policy(), changed, tmp_path / change, score_minutes=5)
        assert not (tmp_path / change).exists()


def test_real_two_patient_horizon_retains_autoresets_burnin_and_reward_cadence(tmp_path):
    torch.set_num_threads(1)
    policy = Policy()
    result = evaluation.evaluate_policy(policy, bank(), tmp_path / 'evaluation',
                                        env_options=options(), burnin_minutes=10, score_minutes=20,
                                        env_factory=force_terminal)
    assert result['status'] == 'complete'
    assert result['coverage']['streams'] == 6
    assert result['coverage']['total_minutes_per_replica'] == 30
    assert result['coverage']['total_scored_patient_days'] == pytest.approx(40 / 1440)
    assert result['trace_rows'] == 132  # 2 patients * (30 plasma + 30 interstitial + 6 CGM)
    assert all(item['all'] == 6 and item['scored'] == 4 for item in result['terminal_counts'])
    assert all(group['observed_minutes'] == 20 and group['terminal_intervals'] == 4 for group in result['summary']['groups'])
    rows = list(metrics.iter_trace(tmp_path / 'evaluation' / 'trace.jsonl.gz'))
    assert {item['glucose_source'] for item in rows} == set(evaluation.SOURCES)
    rewards = [item for item in rows if 'reward' in item]
    assert len(rewards) == 12
    assert all(item['glucose_source'] == 'interstitial_glucose' and item['observation_time_minutes'] % 5 == 0 for item in rewards)
    for patient in ['adult#008', 'child#008']:
        plasma = [row for row in rows if row['patient'] == patient and row['glucose_source'] == 'plasma_glucose']
        assert [row['episode_id'] for row in plasma] == [episode for episode in range(6) for _ in range(5)]
        assert sum(row['duration_minutes'] for row in plasma if row['scored']) == 20
        assert sum(row['terminated'] for row in plasma) == 6
    for source in evaluation.SOURCES:
        equal = result['equal_patient_weighted'][source]
        individual = result['per_patient'][source]
        assert equal['patients'] == 2
        assert equal['mean_glucose_mg_dl'] == pytest.approx(sum(item['mean_glucose_mg_dl'] for item in individual) / 2)
        assert all(0 <= fraction <= 1 for fraction in equal['time_fractions'].values())


def test_repeat_trace_hash_and_process_rng_module_modes_preserved(tmp_path):
    torch.set_num_threads(1)
    fixed_bank = bank()
    policy = Policy()
    policy.train()
    policy.dropout.eval()  # Deliberately mixed modes must be restored exactly.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    expected_python, expected_numpy, expected_torch = random.random(), np.random.random(), torch.randn(5)
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)
    first = evaluation.evaluate_policy(lambda obs: policy(obs), fixed_bank, tmp_path / 'first',
                                       policy_module=policy, env_options=options(), burnin_minutes=0, score_minutes=10)
    assert policy.training and not policy.dropout.training
    assert all(mode == (False, False) for mode in policy.seen_modes)
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.randn(5), expected_torch, rtol=0, atol=0)
    second = evaluation.evaluate_policy(lambda obs: policy(obs), fixed_bank, tmp_path / 'second',
                                        policy_module=policy, env_options=options(), burnin_minutes=0, score_minutes=10)
    assert first['trace_sha256'] == second['trace_sha256']
    assert first['compressed_trace_sha256'] == second['compressed_trace_sha256']
    assert first['trace_sha256'] == hashlib.sha256(gzip.decompress((tmp_path / 'first' / 'trace.jsonl.gz').read_bytes())).hexdigest()
    assert first['equal_patient_weighted'] == second['equal_patient_weighted']


def test_minute_observer_reports_true_cloned_physio_sources():
    env = T1DEnv.make(env=['adult#008', 'child#008'], n_env=2, scenario='moderate',
                      device='cpu', env_type='eval', obs_type='past_history', **{'solver': 'rk4', 'substeps': 32})
    frames = []
    env._minute_observer = frames.append
    env.step(torch.full((2, 1), .01))
    assert len(frames) == 5 and [frame['sampled'] for frame in frames] == [False] * 4 + [True]
    torch.testing.assert_close(frames[-1]['plasma_glucose'], env.env.states[:, 3:4] / env.env.VG)
    torch.testing.assert_close(frames[-1]['interstitial_glucose'], env.env.states[:, 12:13] / env.env.VG)
    plasma = frames[-1]['plasma_glucose'].clone()
    env.env.states.add_(1)
    torch.testing.assert_close(frames[-1]['plasma_glucose'], plasma)


def test_deadline_marks_partial_coverage_incomplete_and_restores_rng(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    calls = 0
    def clock():
        nonlocal calls
        calls += 1
        return 0. if calls <= 4 else 100.
    monkeypatch.setattr(evaluation.time, 'perf_counter', clock)
    policy = Policy()
    state = torch.random.get_rng_state()
    with pytest.raises(TimeoutError, match='incomplete'):
        evaluation.evaluate_policy(policy, bank(), tmp_path / 'timeout', env_options=options(),
                                   burnin_minutes=0, score_minutes=30, deadline=50.)
    torch.testing.assert_close(torch.random.get_rng_state(), state, rtol=0, atol=0)
    assert policy.training
    failure = json.loads((tmp_path / 'timeout' / 'failure.json').read_text())
    assert failure['status'] == 'incomplete'
    assert failure['recorded_trace_rows'] == 22
    assert len(list(metrics.iter_trace(tmp_path / 'timeout' / 'trace.jsonl.gz'))) == 22
    assert not (tmp_path / 'timeout' / 'metrics.json').exists()


def test_missing_minute_coverage_fails_with_partial_evidence(tmp_path):
    def broken_factory(**kwargs):
        env = T1DEnv.make(**kwargs)
        original = env.mini_step
        def broken_step(action):
            observer = env._minute_observer
            env._minute_observer = None
            try:
                return original(action)
            finally:
                env._minute_observer = observer
        env.mini_step = broken_step
        return env
    with pytest.raises(ValueError, match='minute observer'):
        evaluation.evaluate_policy(Policy(), bank(), tmp_path / 'broken', env_options=options(),
                                   burnin_minutes=0, score_minutes=5, env_factory=broken_factory)
    assert json.loads((tmp_path / 'broken' / 'failure.json').read_text())['status'] == 'failed'
    assert not (tmp_path / 'broken' / 'metrics.json').exists()


def test_sbb_baseline_has_explicit_privileged_label_and_shared_action_bound(tmp_path):
    result = evaluation.evaluate_policy('sbb-perfect', bank(), tmp_path / 'sbb', env_options=options(),
                                        burnin_minutes=0, score_minutes=10, max_insulin=.1)
    assert result['config']['policy_id'] == 'sbb-perfect'
    assert result['config']['privileged_baseline']
    assert result['config']['privileged_information']
    rows = list(metrics.iter_trace(tmp_path / 'sbb' / 'trace.jsonl.gz'))
    assert all(0 <= row['insulin_u_min'] <= .1000001 for row in rows)


def test_gzip_and_plain_preserve_every_sample_and_same_logical_digest(tmp_path, monkeypatch):
    fixed = bank()
    compressed = evaluation.evaluate_policy(Policy(), fixed, tmp_path / 'gz', env_options=options(),
                                            burnin_minutes=0, score_minutes=5)
    plain = evaluation.evaluate_policy(Policy(), fixed, tmp_path / 'plain', env_options=options(),
                                       burnin_minutes=0, score_minutes=5, compress_trace=False)
    assert compressed['trace_sha256'] == plain['trace_sha256']
    assert compressed['trace_file'] == 'trace.jsonl.gz'
    assert plain['trace_file'] == 'trace.jsonl'
    assert compressed['trace_compression'] == 'gzip' and plain['trace_compression'] == 'none'
    assert compressed['compressed_trace_sha256'] == hashlib.sha256(Path(compressed['trace_path']).read_bytes()).hexdigest()
    assert plain['compressed_trace_sha256'] is None
    assert compressed['trace_file_bytes'] < compressed['trace_uncompressed_bytes']
    assert list(metrics.iter_trace(compressed['trace_path'])) == list(metrics.iter_trace(plain['trace_path']))
    assert compressed['summary'] == plain['summary']
    monkeypatch.setattr('sys.argv', ['metrics', '--trace', compressed['trace_path'], '--output', str(tmp_path / 'offline-metrics.json')])
    metrics.main()
    offline = json.loads((tmp_path / 'offline-metrics.json').read_text())
    assert offline['input_trace_compression'] == 'gzip'
    assert offline['input_trace_sha256'] == compressed['trace_sha256']
    assert offline['trace_rows'] == compressed['trace_rows']
