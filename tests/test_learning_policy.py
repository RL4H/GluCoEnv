"""Verify deployment artifacts against actual full training checkpoints."""
from dataclasses import asdict
import json

import pytest
import torch

from glucoenv import T1DEnv
from glucoenv.learning.checkpoint import capture_rng, save_checkpoint
from glucoenv.learning.evaluate import main as evaluate_main
from glucoenv.learning.offpolicy import SACAgent, TD3Agent
from glucoenv.learning.policy import export_policy, load_policy
from glucoenv.learning.ppo import PPOAgent
from glucoenv.learning.provenance import continuation_identity, source_identity
from glucoenv.learning.task import normalize_observation, normalized_to_insulin
from glucoenv.learning.train import TrainConfig


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            equal_tree(left, right)
    else:
        assert a == b


def checkpoint(tmp_path, algorithm):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    env = T1DEnv.make(env='adolescent#001', n_env=2, env_type='train', obs_type='past_history',
                      device='cpu', seed=9, solver='rk4', substeps=32)
    obs, _ = env.reset(seed=9)
    shape = tuple(obs.shape[1:])
    if algorithm.startswith('ppo'):
        agent = PPOAgent(shape, hidden=8, encoder='mlp' if algorithm == 'ppo-feedforward' else 'windowed-lstm')
    else:
        agent = (SACAgent if algorithm == 'sac' else TD3Agent)(shape, hidden=8)
    config = asdict(TrainConfig(algorithm=algorithm, hidden=8, solver='rk4'))
    path = tmp_path / 'full.pt'
    save_checkpoint(path, agent=agent, env=env, runner_state={}, config=config,
                    source_identity=continuation_identity(source_identity()), budget_state={})
    normalized = normalize_observation(obs, cgm_min=env.sensor.min(), cgm_max=env.sensor.max())
    return path, agent, normalized


@pytest.mark.parametrize('algorithm', ['ppo-feedforward', 'ppo-windowed-lstm', 'sac', 'td3'])
def test_full_and_actor_only_exports_preserve_policy_and_global_rng(tmp_path, algorithm):
    path, agent, obs = checkpoint(tmp_path, algorithm)
    expected = normalized_to_insulin(agent.act(obs, deterministic=True))
    before = capture_rng()
    direct = load_policy(path)
    equal_tree(before, capture_rng())
    torch.testing.assert_close(direct(obs), expected, rtol=0, atol=0)
    exported = tmp_path / 'actor.pt'
    export_policy(path, exported)
    equal_tree(before, capture_rng())
    compact = load_policy(exported)
    equal_tree(before, capture_rng())
    torch.testing.assert_close(compact(obs), expected, rtol=0, atol=0)
    payload = torch.load(exported, weights_only=True)
    assert set(payload['agent']) == {'algorithm', 'config', 'actor'}
    assert compact.metadata['full_training_resume'] is False
    assert exported.stat().st_size < path.stat().st_size
    with pytest.raises(FileExistsError):
        export_policy(path, exported)
    with pytest.raises(ValueError, match='source identity'):
        load_policy(exported, expected_source={'source': 'different'})
    with exported.open('r+b') as stream:
        stream.seek(24)
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='integrity'):
        load_policy(exported)


def test_standalone_test_evaluation_rejects_leakage_and_records_complete_trace(tmp_path):
    path, _, _ = checkpoint(tmp_path, 'sac')
    output = tmp_path / 'test-evaluation'
    assert evaluate_main(['--checkpoint', str(path), '--output', str(output), '--patients', 'adult#009',
                          '--seeds', '20000', '--minutes', '10', '--wall-cap-seconds', '60']) == 0
    result = json.loads((output / 'metrics.json').read_text())
    assert result['status'] == 'complete'
    config = json.loads((output / 'config.json').read_text())
    assert config['policy_metadata']['full_training_resume'] is False
    for patient in ('adolescent#001', 'adolescent#007'):
        with pytest.raises(ValueError):
            evaluate_main(['--checkpoint', str(path), '--output', str(tmp_path / patient),
                           '--patients', patient, '--minutes', '5'])
    with pytest.raises(ValueError):
        evaluate_main(['--checkpoint', str(path), '--output', str(tmp_path / 'seed-leak'),
                       '--patients', 'adult#009', '--seeds', '10000', '--minutes', '5'])


@pytest.mark.parametrize('change', [dict(schema_version=999), dict(policy_file='wrong.pt'),
                                   dict(parent_checkpoint_sha256='0' * 64)])
def test_actor_export_manifest_schema_and_lineage_are_checked(tmp_path, change):
    path, _, _ = checkpoint(tmp_path, 'sac')
    exported = tmp_path / 'actor.pt'
    info = export_policy(path, exported)
    manifest_path = info['manifest_path']
    with open(manifest_path) as stream:
        manifest = json.load(stream)
    manifest.update(change)
    with open(manifest_path, 'w') as stream:
        json.dump(manifest, stream)
    with pytest.raises(ValueError, match='schema|filename|lineage'):
        load_policy(exported)
