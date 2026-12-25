"""Actual shared-runner continuation and failure tests on the CPU simulator."""
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch

from glucoenv.learning.train import TrainConfig, run_training, study_overrides


def config(algorithm='ppo-windowed-lstm'):
    return TrainConfig(algorithm=algorithm, total_transitions=32, horizon=4,
                       hidden=8, epochs=1, minibatch_size=4, replay_capacity=128,
                       learning_starts=3, replay_batch_size=4, utd_numerator=1,
                       utd_denominator=2, eval_score_minutes=5, solver='rk4', substeps=32)


def assert_nested_equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_nested_equal(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_nested_equal(left, right)
    else:
        assert expected == actual


@pytest.mark.parametrize('algorithm', ['ppo-windowed-lstm', 'sac'])
def test_partial_physics_and_optimizer_resume_matches_uninterrupted_run(tmp_path, algorithm):
    full = run_training(config(algorithm), tmp_path / 'full')
    paused = run_training(config(algorithm), tmp_path / 'paused', stop_after_transitions=10)
    resumed = run_training(config(algorithm), tmp_path / 'resumed', resume=tmp_path / 'paused' / 'checkpoint.json')
    assert full['status'] == resumed['status'] == 'completed'
    assert paused['status'] == 'incomplete' and paused['interactions'] == 10
    assert resumed['completion']['target_reached']
    assert resumed['interactions'] == 32
    assert resumed['actor_updates'] > 0 and resumed['critic_updates'] > 0
    assert resumed['evaluation_count'] >= 2
    assert resumed['training']['completed_episode_count'] >= 0
    assert resumed['training']['cumulative_reward'] == full['training']['cumulative_reward']
    assert resumed['training']['transition_reward_mean'] == full['training']['transition_reward_mean']
    assert resumed['elapsed_seconds_total'] > paused['elapsed_seconds_total']
    assert resumed['lineage']['parent_events_sha256'] == paused['events_sha256']
    if algorithm.startswith('ppo'):
        assert paused['pending_ppo_steps'] == 1
    else:
        assert paused['utd_credit'] >= config(algorithm).utd_denominator
    left = torch.load(full['checkpoint']['path'], map_location='cpu', weights_only=True)
    right = torch.load(resumed['checkpoint']['path'], map_location='cpu', weights_only=True)
    for field in ('agent', 'environment', 'replay', 'rng'):
        assert_nested_equal(left[field], right[field])
    for field in ('episode_return', 'completed_episode_return_sum', 'completed_episode_count', 'cumulative_reward'):
        assert_nested_equal(left['runner_state'][field], right['runner_state'][field])
    assert Path(full['checkpoint']['path']).is_file()
    assert Path(full['checkpoint']['manifest_path']).is_file()


def test_existing_output_and_changed_resume_configuration_are_rejected(tmp_path):
    occupied = tmp_path / 'occupied'
    occupied.mkdir()
    sentinel = occupied / 'user-file.txt'
    sentinel.write_text('preserve me')
    with pytest.raises(FileExistsError):
        run_training(config(), occupied)
    assert sentinel.read_text() == 'preserve me'
    paused = run_training(config(), tmp_path / 'paused', stop_after_transitions=10)
    result = run_training(replace(config(), total_transitions=64), tmp_path / 'changed',
                          resume=paused['checkpoint']['path'])
    assert result['status'] == 'failed'
    assert 'configuration mismatch' in result['error']


def test_original_wall_cap_is_not_reset_by_new_attempt(tmp_path):
    short = replace(config(), hard_wall_cap_seconds=.001)
    first = run_training(short, tmp_path / 'first')
    assert first['status'] == 'incomplete'
    assert first['elapsed_seconds_total'] > short.hard_wall_cap_seconds
    second = run_training(short, tmp_path / 'second', resume=tmp_path / 'first' / 'checkpoint.json')
    assert second['status'] == 'incomplete'
    assert second['updates'] == 0
    assert second['elapsed_seconds_total'] > first['elapsed_seconds_total']


def study_payload(algorithm):
    return dict(
        schema_version=1,
        job=dict(algorithm=algorithm, n_envs=2, horizon_steps=4, seed=17, ppo={},
                 budget=dict(kind="interactions", target=32, hard_wall_cap_seconds=300),
                 off_policy=dict(replay_capacity=128, replay_batch_size=4,
                                 learning_starts_individual_transitions=4,
                                 gradient_updates_per_new_individual_transition=dict(numerator=1, denominator=2))),
        population=dict(training_patients=["adult#001"], validation_patients=["adult#002"],
                        training_scenarios=["moderate"], validation_scenarios=["moderate"]),
        evaluation=dict(validation_protocol_seeds=[100], validation_burnin_days=0,
                        validation_scored_days_per_replica=1),
        task={},
    )


@pytest.mark.parametrize('field,value', [('adam_epsilon', .001), ('initial_log_std', 0.),
                                       ('log_std_min', -4.), ('log_std_max', 1.),
                                       ('objective_version', 'another-objective'), ('forced_global_reset_interval', 5)])
def test_unwired_ppo_study_amendment_is_rejected_before_creating_outputs(tmp_path, field, value):
    study = study_payload('ppo-windowed-lstm')
    study['job']['ppo'][field] = value
    source = tmp_path / 'study.json'
    source.write_text(json.dumps(study))
    with pytest.raises(ValueError):
        run_training(config(), tmp_path / 'rejected', study_config_path=source)
    assert not (tmp_path / 'rejected').exists()


@pytest.mark.parametrize('field,value', [('observation_history_samples', 48),
                                       ('action_endpoints_u_min', [0., .2])])
def test_study_task_shape_and_physical_bounds_are_authoritative(field, value):
    study = study_payload('ppo-windowed-lstm')
    study['task'][field] = value
    with pytest.raises(ValueError):
        study_overrides(study)


@pytest.mark.parametrize('algorithm,field,value', [('sac', 'alpha', .1), ('sac', 'auto_alpha', False),
                                                  ('sac', 'target_entropy', -2.), ('td3', 'target_noise', .3)])
def test_unwired_offpolicy_study_amendment_is_rejected(algorithm, field, value):
    study = study_payload(algorithm)
    study['job']['off_policy'][field] = value
    with pytest.raises(ValueError):
        study_overrides(study)


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX termination signal')
@pytest.mark.parametrize('boundary', ['attempt-start', 'last-optimizer'])
def test_deferred_sigterm_at_atomic_boundary_does_not_start_another_evaluation(tmp_path, monkeypatch, boundary):
    import glucoenv.learning.train as training
    original = training.save_checkpoint
    fired = False
    def save_and_signal(*args, **kwargs):
        nonlocal fired
        result = original(*args, **kwargs)
        updates = kwargs['runner_state']['updates']
        if not fired and (boundary == 'attempt-start' or updates == 1):
            fired = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result
    monkeypatch.setattr(training, 'save_checkpoint', save_and_signal)
    selected = replace(config(), total_transitions=8, checkpoint_interval_updates=1)
    result = run_training(selected, tmp_path / 'signal')
    assert fired
    assert result['status'] == 'incomplete'
    assert result['error_type'] == 'KeyboardInterrupt'
    assert Path(result['checkpoint']['path']).is_file()
    expected_evaluations = 0 if boundary == 'attempt-start' else 1
    assert result['evaluation_count'] == expected_evaluations
    assert len(list((tmp_path / 'signal' / 'evaluations').glob('eval-*'))) == expected_evaluations


def test_no_warmup_only_success_and_no_partial_rollout_target_overshoot(tmp_path):
    with pytest.raises(ValueError):
        run_training(replace(config(), total_transitions=18), tmp_path / 'invalid-target')
    warmup = replace(config('sac'), total_transitions=16, learning_starts=100)
    result = run_training(warmup, tmp_path / 'warmup')
    assert result['status'] == 'incomplete'
    assert result['interactions'] == 16 and result['updates'] == 0
    assert not result['completion']['target_reached']


def test_checkpoint_retention_is_bounded_verified_and_preserves_parent_attempts(tmp_path):
    frequent = replace(config(), checkpoint_interval_updates=1, checkpoint_keep_recent=2)
    paused = run_training(frequent, tmp_path / 'parent', stop_after_transitions=18)
    assert paused['status'] == 'incomplete'
    kept = list((tmp_path / 'parent' / 'checkpoints').glob('*.pt'))
    assert 2 <= len(kept) <= 2 * frequent.checkpoint_keep_recent + 1
    previous_bytes = {path: path.read_bytes() for path in (tmp_path / 'parent').rglob('*') if path.is_file()}
    result = run_training(frequent, tmp_path / 'child', resume=tmp_path / 'parent' / 'checkpoint.json')
    assert result['status'] == 'completed'
    assert len(list((tmp_path / 'child' / 'checkpoints').glob('*.pt'))) <= 2 * frequent.checkpoint_keep_recent + 1
    for path, content in previous_bytes.items():
        assert path.read_bytes() == content
    events = [json.loads(line) for line in (tmp_path / 'parent' / 'events.jsonl').read_text().splitlines()]
    deleted = [event for event in events if event['type'] == 'checkpoint_pruned']
    assert deleted
    for event in deleted:
        assert len(event['sha256']) == 64
        assert not Path(event['path']).exists()
        assert not Path(event['path'] + '.manifest.json').exists()
        assert not Path(event['path'] + '.charge.json').exists()
    assert Path(paused['checkpoint']['path']).is_file()
    assert Path(result['checkpoint']['path']).is_file()
    assert list((tmp_path / 'parent' / 'evaluations').rglob('metrics.json'))


def test_every_retained_predecessor_preserves_its_validation_best_dependency(tmp_path, monkeypatch):
    import glucoenv.learning.train as training
    original = training.evaluate_policy
    evaluations = 0
    def increasing_validation(*args, **kwargs):
        nonlocal evaluations
        result = original(*args, **kwargs)
        evaluations += 1
        # Synthetic selection scores in this unit test deliberately force new
        # winners. Real traces remain test fixtures, never research evidence.
        result['equal_patient_weighted']['interstitial_glucose']['time_fractions']['tir_70_180'] = evaluations / 10
        return result
    monkeypatch.setattr(training, 'evaluate_policy', increasing_validation)
    selected = replace(config('ppo-feedforward'), horizon=1, total_transitions=6,
                       checkpoint_interval_updates=1, checkpoint_keep_recent=3,
                       eval_interval_transitions=2)
    result = run_training(selected, tmp_path / 'retention-dependencies')
    assert result['status'] == 'completed'
    checkpoints = list((tmp_path / 'retention-dependencies' / 'checkpoints').glob('*.pt'))
    assert len(checkpoints) <= 2 * selected.checkpoint_keep_recent + 1
    for path in checkpoints:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        best = payload['runner_state']['best_validation_checkpoint']
        if best:
            assert Path(best).exists(), f'Retained predecessor {path} lost its best-policy dependency'


@pytest.mark.parametrize('corruption', ['missing-ledgers', 'mismatched-charge'])
def test_unverified_resume_ledger_cannot_mint_a_reset_budget_checkpoint(tmp_path, corruption):
    parent = tmp_path / 'parent'
    paused = run_training(config(), parent, stop_after_transitions=10)
    path = Path(paused['checkpoint']['path'])
    charge_path = path.with_name(path.name + '.charge.json')
    if corruption == 'missing-ledgers':
        charge_path.unlink()
        (parent / 'result.json').unlink()
    else:
        charge = json.loads(charge_path.read_text())
        charge['checkpoint_sha256'] = '0' * 64
        charge_path.write_text(json.dumps(charge))
    result = run_training(config(), tmp_path / 'invalid-resume', resume=path)
    assert result['status'] == 'failed'
    assert result['checkpoint'] is None
    assert not (tmp_path / 'invalid-resume' / 'checkpoint.json').exists()
    assert not list((tmp_path / 'invalid-resume').rglob('*.pt'))


@pytest.mark.parametrize('change', [dict(gamma=float('nan')), dict(gae_lambda=float('inf')),
                                  dict(tau=0), dict(entropy_coef=-1), dict(target_kl=float('nan')),
                                  dict(eval_interval_seconds=float('inf')), dict(task_version='another-task')])
def test_invalid_scientific_configuration_fails_before_creating_outputs(tmp_path, change):
    with pytest.raises(ValueError):
        run_training(replace(config(), **change), tmp_path / 'invalid')
    assert not (tmp_path / 'invalid').exists()


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX termination signal')
def test_sigterm_interrupts_long_evaluation_with_recoverable_checkpoint(tmp_path):
    output = tmp_path / 'signal'
    command = [sys.executable, '-m', 'glucoenv.learning.train', '--algorithm', 'ppo-feedforward',
               '--total-transitions', '16', '--horizon', '4', '--hidden', '8', '--epochs', '1',
               '--minibatch-size', '4', '--eval-score-minutes', '10000', '--solver', 'rk4',
               '--substeps', '32', '--output', str(output)]
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
    try:
        deadline = time.monotonic() + 20
        evaluation = output / 'evaluations' / 'eval-000001'
        while not list(evaluation.glob('trace.jsonl*')) and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert list(evaluation.glob('trace.jsonl*')), 'Evaluation did not start'
        stopped = time.monotonic()
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 2, (stdout, stderr)
        assert time.monotonic() - stopped < 10
        result = json.loads((output / 'result.json').read_text())
        assert result['status'] == 'incomplete'
        assert result['error_type'] == 'KeyboardInterrupt'
        assert Path(result['checkpoint']['path']).is_file()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
