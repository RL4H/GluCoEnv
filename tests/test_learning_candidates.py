import copy

import pytest
import torch

from glucoenv.learning.candidates import CrossQSACAgent, SimBaSACAgent


def _batch(count=8):
    return {
        'obs': torch.rand(count, 12, 2),
        'actions': torch.rand(count, 1) * 2 - 1,
        'rewards': torch.rand(count, 1),
        'next_obs': torch.rand(count, 12, 2),
        'terminated': torch.arange(count).remainder(2).eq(0).reshape(-1, 1),
    }


@pytest.mark.parametrize('agent_type', (CrossQSACAgent, SimBaSACAgent))
def test_candidate_updates_and_resumes(agent_type):
    torch.manual_seed(503)
    candidate = agent_type((12, 2), hidden=16)
    before = copy.deepcopy(candidate.actor.state_dict())
    replay_sample = _batch()
    metrics = candidate.update(replay_sample)
    assert all(torch.isfinite(torch.as_tensor(value)).all() for value in metrics.values())
    assert any(not torch.equal(value, before[name]) for name, value in candidate.actor.state_dict().items())
    restored = agent_type((12, 2), hidden=16)
    restored.load_state_dict(candidate.state_dict())
    torch.testing.assert_close(restored.act(replay_sample['obs'], deterministic=True),
                               candidate.act(replay_sample['obs'], deterministic=True))
    for agent in (candidate, restored):
        torch.manual_seed(389)
        agent.update(replay_sample)
    for first, second in zip(candidate.critic.state_dict().values(), restored.critic.state_dict().values()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_crossq_normalizes_joint_batch_once_and_masks_terminal_targets():
    candidate = CrossQSACAgent((12, 2), hidden=16)
    sampled = _batch()
    obs, actions, rewards, next_obs, terminated = candidate._batch(sampled)
    _, _, targets = candidate._critic_values(obs, actions, rewards, next_obs, terminated)
    assert candidate.critic_target is None
    assert not targets.requires_grad
    torch.testing.assert_close(targets[terminated], rewards[terminated])
    normalizers = [layer for layer in candidate.critic.modules() if isinstance(layer, torch.nn.BatchNorm1d)]
    assert all(layer.num_batches_tracked.item() == 1 for layer in normalizers)
    candidate.update(sampled)
    assert all(layer.num_batches_tracked.item() == 2 for layer in normalizers)
    assert all(layer.training for layer in normalizers)
