import copy

import pytest
import torch

from glucoenv.learning.offpolicy import SACAgent, TD3Agent
from glucoenv.learning.replay import ReplayBuffer


SHAPE = (3, 2)


def batch(count=16):
    return dict(obs=torch.randn(count, *SHAPE), actions=torch.rand(count, 1) * 2 - 1,
                rewards=torch.randn(count, 1), next_obs=torch.randn(count, *SHAPE),
                terminated=torch.arange(count).remainder(3).eq(0).reshape(-1, 1))


def equal_nested(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            equal_nested(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal_nested(a, b)
    else:
        assert actual == expected


def changed(before, module):
    return any(not torch.equal(before[key], value) for key, value in module.state_dict().items())


def constant_critic(critic, first, second):
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.q1[-1].bias.fill_(first)
        critic.q2[-1].bias.fill_(second)


@pytest.mark.parametrize("agent_type", [SACAgent, TD3Agent])
def test_twin_min_bellman_targets_and_terminal_autoreset_isolation(agent_type):
    agent = agent_type(SHAPE, hidden=16, gamma=.9)
    constant_critic(agent.critic_target, 5, 2)
    if agent_type is SACAgent:
        agent.actor.sample = lambda obs, **kw: (torch.zeros(len(obs), 1), torch.zeros(len(obs), 1), None)
    inputs = batch(4)
    rewards = torch.tensor([[1.], [3.], [-2.], [7.]])
    terminated = torch.tensor([[False], [True], [False], [True]])
    result = agent._target(rewards, inputs["next_obs"], terminated)
    torch.testing.assert_close(result, torch.tensor([[2.8], [3.], [-.2], [7.]]))
    assert not result.requires_grad
    constant_critic(agent.critic_target, -3, 2)
    result = agent._target(rewards, inputs["next_obs"] * 1e6, terminated)
    torch.testing.assert_close(result, torch.tensor([[-1.7], [3.], [-4.7], [7.]]))


@pytest.mark.parametrize("agent_type", [SACAgent, TD3Agent])
def test_training_changes_weights_and_produces_finite_metrics(agent_type):
    torch.manual_seed(7)
    agent = agent_type(SHAPE, hidden=16)
    actor_before = copy.deepcopy(agent.actor.state_dict())
    critic_before = copy.deepcopy(agent.critic.state_dict())
    for _ in range(2):
        metrics = agent.update(batch())
        assert all(torch.isfinite(torch.as_tensor(value)).all() for value in metrics.values())
    assert changed(actor_before, agent.actor)
    assert changed(critic_before, agent.critic)
    assert agent.update_count == 2
    assert all(parameter.requires_grad for parameter in agent.critic.parameters())
    assert all(parameter.grad is None for parameter in agent.critic_target.parameters())
    assert all(not parameter.requires_grad for parameter in agent.critic_target.parameters())
    actions = agent.act(torch.randn(100, *SHAPE))
    assert actions.shape == (100, 1)
    assert (actions.abs() <= 1).all() and torch.isfinite(actions).all()
    observation = torch.randn(10, *SHAPE)
    torch.testing.assert_close(agent.act(observation, deterministic=True),
                               agent.act(observation, deterministic=True), rtol=0, atol=0)


@pytest.mark.parametrize("log_std, sign", [(-5., 1), (0., -1)])
def test_sac_entropy_temperature_gradient_has_correct_sign(log_std, sign):
    torch.manual_seed(19)
    agent = SACAgent(SHAPE, hidden=16)
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.zero_()
        agent.actor.network[-1].bias[1] = log_std
    before = agent.alpha.detach().clone()
    metrics = agent.update(batch(128))
    assert sign * (agent.alpha.detach() - before) > 0
    assert torch.isfinite(metrics["alpha_loss"])


def test_sac_fixed_temperature_does_not_create_alpha_optimizer():
    agent = SACAgent(SHAPE, hidden=16, auto_alpha=False, alpha=.07)
    agent.update(batch())
    assert agent.alpha_optimizer is None
    assert not agent.log_alpha.requires_grad
    assert agent.alpha.item() == pytest.approx(.07)


def test_td3_delays_actor_and_target_updates_and_uses_polyak_average():
    agent = TD3Agent(SHAPE, hidden=16, actor_delay=2, tau=.25)
    actor_before = copy.deepcopy(agent.actor.state_dict())
    target_before = copy.deepcopy(agent.critic_target.state_dict())
    actor_target_before = copy.deepcopy(agent.actor_target.state_dict())
    first = agent.update(batch())
    assert not first["actor_updated"]
    equal_nested(actor_before, agent.actor.state_dict())
    equal_nested(target_before, agent.critic_target.state_dict())
    equal_nested(actor_target_before, agent.actor_target.state_dict())
    second = agent.update(batch())
    assert second["actor_updated"] and changed(actor_before, agent.actor)
    for before, source, target in [(target_before, agent.critic, agent.critic_target),
                                   (actor_target_before, agent.actor, agent.actor_target)]:
        for key, value in target.state_dict().items():
            torch.testing.assert_close(value, before[key] * .75 + source.state_dict()[key] * .25)


def test_td3_target_policy_noise_is_clipped_and_action_bounded():
    agent = TD3Agent(SHAPE, hidden=16, target_noise=100, noise_clip=.2)
    with torch.no_grad():
        for parameter in agent.actor_target.parameters():
            parameter.zero_()
    captured = []
    handle = agent.critic_target.register_forward_pre_hook(lambda module, args: captured.append(args[1].clone()))
    agent._target(torch.zeros(128, 1), torch.randn(128, *SHAPE), torch.zeros(128, 1, dtype=torch.bool))
    assert captured[-1].abs().max() <= .2
    with torch.no_grad():
        agent.actor_target.network[-1].bias.fill_(10)
    agent._target(torch.zeros(128, 1), torch.randn(128, *SHAPE), torch.zeros(128, 1, dtype=torch.bool))
    assert (captured[-1] >= .8).all() and (captured[-1] <= 1).all()
    handle.remove()


@pytest.mark.parametrize("agent_type", [SACAgent, TD3Agent])
def test_checkpoint_exact_next_update_after_rng_restore_and_independent_loads(agent_type):
    torch.manual_seed(23)
    agent = agent_type(SHAPE, hidden=16)
    inputs = batch()
    agent.update(inputs)
    checkpoint = agent.checkpoint_state()
    immutable_copy = copy.deepcopy(checkpoint)
    rng = torch.get_rng_state().clone()
    expected_metrics = agent.update(inputs)
    expected_state = agent.checkpoint_state()
    for _ in range(2):
        resumed = agent_type(**checkpoint["config"])
        alpha_identity = getattr(resumed, "log_alpha", None)
        resumed.load_checkpoint_state(checkpoint)
        if agent_type is SACAgent:
            assert resumed.log_alpha is alpha_identity
            assert resumed.alpha_optimizer.param_groups[0]["params"][0] is resumed.log_alpha
        torch.set_rng_state(rng)
        metrics = resumed.update(inputs)
        equal_nested(metrics, expected_metrics)
        equal_nested(resumed.checkpoint_state(), expected_state)
    equal_nested(checkpoint, immutable_copy)


def replay_add_ids(replay, ids):
    ids = torch.tensor(ids, dtype=torch.float32)
    obs = ids[:, None, None].expand(-1, *SHAPE)
    replay.add(obs, ids, ids, obs + 1, ids.remainder(2).bool())


def test_replay_wrap_oversized_insert_and_exact_restore():
    replay = ReplayBuffer(5, SHAPE)
    replay_add_ids(replay, [0, 1, 2])
    partial = replay.state_dict()
    assert partial["data"]["obs"].shape[0] == 3
    replay_add_ids(replay, list(range(3, 11)))
    assert replay.pointer == 1 and len(replay) == 5
    torch.testing.assert_close(replay.data["obs"][:, 0, 0], torch.tensor([10., 6., 7., 8., 9.]))
    restored = ReplayBuffer(5, SHAPE)
    restored.load_state_dict(replay.state_dict())
    replay_add_ids(restored, [11])
    replay_add_ids(replay, [11])
    equal_nested(restored.state_dict(), replay.state_dict())
    restored.load_state_dict(partial)
    assert restored.pointer == 3 and len(restored) == 3
    replay_add_ids(restored, [3, 4])
    torch.testing.assert_close(restored.data["obs"][:, 0, 0], torch.arange(5, dtype=torch.float32))


def test_replay_samples_are_copies_and_restore_custom_generator():
    replay = ReplayBuffer(5, SHAPE, generator=torch.Generator().manual_seed(37))
    replay_add_ids(replay, [1, 2, 3])
    state = replay.state_dict()
    expected = replay.sample(32)
    restored = ReplayBuffer(5, SHAPE)
    restored.load_state_dict(state)
    equal_nested(expected, restored.sample(32))
    snapshot = replay.data["obs"].clone()
    expected["obs"].zero_()
    torch.testing.assert_close(replay.data["obs"], snapshot)
    replay_add_ids(replay, [4])
    assert state["size"] == 3 and state["data"]["obs"].shape[0] == 3


def test_agents_and_replay_ignore_global_default_dtype():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        for agent_type in (SACAgent, TD3Agent):
            agent = agent_type(SHAPE, hidden=16)
            assert all(parameter.dtype == torch.float32 for parameter in agent.actor.parameters())
            assert agent.act(torch.zeros(4, *SHAPE)).dtype == torch.float32
        replay = ReplayBuffer(10, SHAPE)
        assert replay.data["obs"].dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


def test_empty_or_malformed_replay_rejected():
    replay = ReplayBuffer(5, SHAPE)
    with pytest.raises(ValueError):
        replay.sample(1)
    with pytest.raises(ValueError):
        ReplayBuffer(0, SHAPE)
    replay_add_ids(replay, [1, 2])
    bad = replay.state_dict()
    bad["pointer"] = 4
    with pytest.raises(ValueError):
        replay.load_state_dict(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("agent_type", [SACAgent, TD3Agent])
def test_cuda_replay_and_agent_update_remain_on_device(agent_type):
    replay = ReplayBuffer(32, SHAPE, device="cuda")
    inputs = {key: value.cuda() for key, value in batch(16).items()}
    replay.add(inputs["obs"], inputs["actions"], inputs["rewards"], inputs["next_obs"], inputs["terminated"])
    sampled = replay.sample(8)
    assert all(value.device.type == "cuda" for value in sampled.values())
    agent = agent_type(SHAPE, hidden=16, device="cuda")
    metrics = agent.update(sampled)
    assert all(value.device.type == "cuda" for value in metrics.values() if isinstance(value, torch.Tensor))
