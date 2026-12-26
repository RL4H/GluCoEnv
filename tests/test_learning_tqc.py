"""CPU checks for TQC's targets, loss and continuation contract."""

import copy

import pytest
import torch

from glucoenv.learning.tqc import TQCSACAgent, _quantile_huber_loss


def test_target_truncates_pooled_atoms_and_masks_terminal(monkeypatch):
    agent = TQCSACAgent((2, 2), gamma=.5, n_quantiles=3, drop_per_critic=1)
    observations = torch.zeros(2, 2, 2)
    first = torch.tensor([[40., 100., 200.], [1., 8., 3.]])
    second = torch.tensor([[1., 2., 3.], [5., 2., 4.]])
    log_prob = torch.full((2, 1), -2.)
    monkeypatch.setattr(agent.actor, "sample", lambda _: (torch.zeros_like(log_prob), log_prob, None))
    monkeypatch.setattr(agent.critic_target, "forward", lambda *_: (first, second))
    monkeypatch.setattr(agent.critic, "forward", lambda *_: (first, second))

    rewards = torch.tensor([[2.], [-3.]])
    terminated = torch.tensor([[False], [True]])
    targets = agent._target(rewards, observations, terminated)
    torch.testing.assert_close(targets, torch.tensor([[2.7, 3.2, 3.7, 22.2], [-3., -3., -3., -3.]]))
    assert not targets.requires_grad
    torch.testing.assert_close(agent._policy_value(observations, torch.zeros_like(log_prob)),
                               torch.cat((first, second), dim=1).mean(dim=1, keepdim=True))


def test_quantile_huber_weights_positive_and_negative_residuals():
    predictions = torch.tensor([[[0., 1.], [0., 1.]]], requires_grad=True)
    targets = torch.tensor([[2., -1.]])
    fractions = torch.tensor([.25, .75])
    loss = _quantile_huber_loss(predictions, targets, fractions)
    torch.testing.assert_close(loss, torch.tensor(.375))
    loss.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[[.0625, -.0625], [.0625, -.0625]]]))


def test_updates_and_exact_checkpoint_continuation():
    torch.manual_seed(913)
    agent = TQCSACAgent((12, 2), hidden=8, tau=.2)
    batch = dict(obs=torch.randn(8, 12, 2), next_obs=torch.randn(8, 12, 2),
                 actions=torch.rand(8, 1) * 2 - 1, rewards=torch.randn(8, 1),
                 terminated=torch.arange(8)[:, None] % 2 == 0)
    before = agent.state_dict()
    result = agent.update(batch)
    assert result["update_count"] == 1 and result["actor_updated"]
    assert all(torch.isfinite(value) for value in result.values() if isinstance(value, torch.Tensor))
    after = agent.state_dict()
    for network in ("actor", "critic", "critic_target"):
        assert any(not torch.equal(after[network][key], value) for key, value in before[network].items())
    assert not torch.equal(before["log_alpha"], after["log_alpha"])
    for key, target in after["critic_target"].items():
        torch.testing.assert_close(target, before["critic_target"][key].lerp(after["critic"][key], .2))
    assert all(parameter.grad is None for parameter in agent.critic_target.parameters())

    resumed = TQCSACAgent(device="cpu", **after["config"])
    resumed.load_state_dict(copy.deepcopy(after))
    rng = torch.get_rng_state()
    expected = agent.update(batch)
    torch.set_rng_state(rng)
    actual = resumed.update(batch)
    for name in ("critic_loss", "actor_loss", "alpha", "target_q"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    torch.testing.assert_close(resumed.act(batch["obs"], deterministic=True),
                               agent.act(batch["obs"], deterministic=True), rtol=0, atol=0)


@pytest.mark.parametrize("n_quantiles,drop_per_critic", [(0, 0), (2, 2), (2, -1)])
def test_invalid_quantile_truncation(n_quantiles, drop_per_critic):
    with pytest.raises(ValueError):
        TQCSACAgent((12, 2), n_quantiles=n_quantiles, drop_per_critic=drop_per_critic)
