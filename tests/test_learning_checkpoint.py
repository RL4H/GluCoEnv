from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from glucoenv import T1DEnv
from glucoenv.learning.checkpoint import capture_rng, load_checkpoint, read_checkpoint, restore_rng, save_checkpoint
from glucoenv.learning.environment_state import capture_environment, restore_environment


class AgentStub:
    """Exercises the network+optimizer protocol until full agents are integrated."""
    def __init__(self):
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.updates = 0

    def train_once(self):
        self.optimizer.zero_grad()
        self.model(torch.ones(3, 2)).square().mean().backward()
        self.optimizer.step()
        self.updates += 1

    def checkpoint_state(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_checkpoint_state(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]


class ReplayStub:
    def __init__(self):
        self.data = torch.arange(12).reshape(6, 2).float()
        self.position = 3
        self.rng = torch.Generator().manual_seed(42)

    def state_dict(self):
        return {"data": self.data, "position": self.position, "rng": self.rng.get_state()}

    def load_state_dict(self, state):
        self.data.copy_(state["data"])
        self.position = state["position"]
        self.rng.set_state(state["rng"].cpu())


def environment(n_env=2, seed=7):
    return T1DEnv.make(env="adolescent#001", n_env=n_env, env_type="eval", device="cpu", seed=seed,
                       solver="rk4", substeps=32)


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype
        assert torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


def test_rng_roundtrip_reproduces_python_numpy_and_torch():
    random.seed(12)
    np.random.seed(13)
    torch.manual_seed(14)
    state = capture_rng()
    expected = (random.random(), np.random.standard_normal(5), torch.rand(7))
    restore_rng(state)
    assert random.random() == expected[0]
    np.testing.assert_array_equal(np.random.standard_normal(5), expected[1])
    assert torch.equal(torch.rand(7), expected[2])


def test_real_environment_resume_midmeal_noise_refill_and_masked_reset():
    torch.set_num_threads(1)
    env = environment()
    env.scenario.meals.zero_()
    env.scenario.meal_times.fill_(-1)
    env.scenario.meals[:, 0] = 60
    env.scenario.meal_times[:, 0] = 140
    action = torch.full((2, 1), 0.01)
    for _ in range(29):
        env.step(action)
    assert env.env.planned_meal.sum() > 0  # Resume while digestion/queue are active.
    assert env.sensor._noise_generator._index == env.sensor._noise_generator.noise.shape[1]
    saved = capture_environment(env)

    def continue_run():
        trace = []
        for index in range(6):
            if index == 2:
                env.reset_env(torch.tensor([True, False]))
            env.step(action)
            trace.append(capture_environment(env))
        # Check implicit reseeding/reset_count as well as the next noisy steps.
        env.reset()
        env.step(action)
        trace.append(capture_environment(env))
        return trace

    expected = continue_run()
    restore_environment(env, saved)
    actual = continue_run()
    assert_tree_equal(expected, actual)
    assert saved["sensor"]["noise_index"] == saved["sensor"]["noise"].shape[1]


def test_checkpoint_roundtrip_optimizer_replay_runner_and_budget(tmp_path):
    env, agent, replay = environment(), AgentStub(), ReplayStub()
    agent.train_once()
    runner = {"interactions": 128, "observation": env._observation(), "utd_credit": 0.5,
              "ppo_rollout_boundary": True, "status": "running", "optimizer_updates": 1}
    budget = {"charged_seconds": 12.5, "charged_cost_usd": 0.02, "external_ledger_sequence": 3}
    config, source = {"algorithm": "test", "seed": 7}, {"source_sha256": "fixed-source"}
    expected_agent = deepcopy(agent.checkpoint_state())
    # Snapshot expected mutable optimizer tensors before additional training.
    path = tmp_path / "step-000128.pt"
    manifest = save_checkpoint(path, agent=agent, env=env, runner_state=runner, replay=replay,
                               config=config, source_identity=source, budget_state=budget)
    assert manifest["sha256"] and path.with_name(path.name + ".manifest.json").is_file()
    expected_rng = (random.random(), np.random.random(), torch.rand(3))
    agent.train_once()
    expected_next_agent = deepcopy(agent.checkpoint_state())
    expected_sample = torch.randint(6, (5,), generator=replay.rng)
    replay.data.zero_()
    replay.position = 0
    env.step(torch.full((2, 1), 0.01))
    restored = load_checkpoint(path, agent=agent, env=env, replay=replay,
                               expected_config=config, expected_source=source)
    assert agent.updates == expected_agent["updates"]
    assert_tree_equal(agent.model.state_dict(), expected_agent["model"])
    assert_tree_equal(agent.optimizer.state_dict(), expected_agent["optimizer"])
    assert replay.position == 3 and torch.equal(replay.data, torch.arange(12).reshape(6, 2).float())
    assert agent.optimizer.state_dict()["state"]
    assert_tree_equal(restored["runner_state"], runner)
    assert restored["budget_state"] == budget
    assert random.random() == expected_rng[0] and np.random.random() == expected_rng[1]
    assert torch.equal(torch.rand(3), expected_rng[2])
    assert torch.equal(torch.randint(6, (5,), generator=replay.rng), expected_sample)
    agent.train_once()
    assert_tree_equal(agent.checkpoint_state(), expected_next_agent)
    assert restored["compatibility"]["config_checked"] and restored["compatibility"]["source_checked"]
    with pytest.raises(FileExistsError):
        save_checkpoint(path, agent=agent, env=env, runner_state=runner, replay=replay,
                        config=config, source_identity=source, budget_state=budget)


def test_corrupt_or_incompatible_checkpoint_rejected_before_mutation(tmp_path):
    env, agent = environment(), AgentStub()
    config, source = {"algorithm": "test"}, {"source": "same"}
    path = tmp_path / "step.pt"
    save_checkpoint(path, agent=agent, env=env, runner_state={}, config=config,
                    source_identity=source, budget_state={})
    before = capture_environment(env)
    with pytest.raises(ValueError, match="configuration mismatch"):
        load_checkpoint(path, agent=agent, env=env, expected_config={"algorithm": "different"})
    with pytest.raises(ValueError, match="source identity mismatch"):
        load_checkpoint(path, agent=agent, env=env, expected_source={"source": "changed"})
    assert_tree_equal(before, capture_environment(env))
    with path.open("r+b") as stream:
        stream.seek(20)
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(path, agent=agent, env=env)
    assert_tree_equal(before, capture_environment(env))


def test_environment_configuration_mismatch_and_callable_payload_rejected(tmp_path):
    env = environment()
    state = capture_environment(env)
    with pytest.raises(ValueError, match="configuration"):
        restore_environment(environment(n_env=1), state)
    with pytest.raises(TypeError, match="payload cannot contain"):
        save_checkpoint(tmp_path / "bad.pt", agent=AgentStub(), env=env,
                        runner_state={"callback": lambda: None}, config={}, source_identity={}, budget_state={})
    assert not (tmp_path / "bad.pt").exists()


@pytest.mark.parametrize("mapped", [False, True])
def test_read_checkpoint_is_cpu_only_and_does_not_mutate_live_state(tmp_path, mapped):
    if mapped and not Path("/proc/self/fd").exists():
        pytest.skip("Verified descriptor mmap requires Linux")
    agent, env = AgentStub(), environment()
    agent.train_once()
    path = tmp_path / "read.pt"
    config, source = {"algorithm": "test"}, {"source": "same"}
    save_checkpoint(path, agent=agent, env=env, runner_state={"observation": env._observation()},
                    config=config, source_identity=source, budget_state={"charged_seconds": 2.0})
    before_rng, before_env, before_agent = capture_rng(), capture_environment(env), deepcopy(agent.checkpoint_state())
    result = read_checkpoint(path, expected_config=config, expected_source=source, mmap=mapped)
    assert result["payload"]["runner_state"]["observation"].device.type == "cpu"
    assert result["compatibility"]["full_resume_validated"] is False
    assert result["compatibility"]["mmap"] is mapped
    assert_tree_equal(capture_rng(), before_rng)
    assert_tree_equal(capture_environment(env), before_env)
    assert_tree_equal(agent.checkpoint_state(), before_agent)
    with pytest.raises(ValueError, match="configuration"):
        read_checkpoint(path, expected_config={"algorithm": "changed"})
    with pytest.raises(ValueError, match="source"):
        read_checkpoint(path, expected_source={"source": "changed"})
    # Manifest metadata has its own cross-check, even when payload bytes match.
    manifest_path = path.with_name(path.name + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["torch_version"] = "tampered"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata mismatch"):
        read_checkpoint(path, mmap=mapped)


def test_read_checkpoint_does_not_restore_or_probe_cuda_rng(tmp_path, monkeypatch):
    import glucoenv.learning.checkpoint as checkpoint
    state = capture_rng()
    state["torch_cuda"] = [torch.tensor([1, 2, 3], dtype=torch.uint8)]
    monkeypatch.setattr(checkpoint, "capture_rng", lambda: state)
    path = tmp_path / "gpu-rng.pt"
    save_checkpoint(path, agent=AgentStub(), env=environment(), runner_state={}, config={},
                    source_identity={}, budget_state={})
    def forbidden():
        raise AssertionError("Weights-only reads must not inspect CUDA availability")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    result = read_checkpoint(path)
    assert len(result["payload"]["rng"]["torch_cuda"]) == 1
    assert not result["compatibility"]["full_resume_validated"]


def test_read_checkpoint_rejects_payload_corruption(tmp_path):
    path = tmp_path / "bad-read.pt"
    save_checkpoint(path, agent=AgentStub(), env=environment(), runner_state={}, config={},
                    source_identity={}, budget_state={})
    with path.open("r+b") as stream:
        stream.seek(20)
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        read_checkpoint(path)


@pytest.mark.parametrize("algorithm", ["sac", "td3", "ppo"])
def test_real_agents_resume_identical_next_optimizer_update(tmp_path, algorithm):
    from glucoenv.learning.offpolicy import SACAgent, TD3Agent
    from glucoenv.learning.ppo import PPOAgent
    from glucoenv.learning.replay import ReplayBuffer

    torch.set_num_threads(1)
    torch.manual_seed(32)
    shape = (1,)
    def create_agent():
        if algorithm == "ppo":
            return PPOAgent(shape, encoder="mlp", hidden=8, epochs=1, minibatch_size=4, target_kl=None)
        return (SACAgent if algorithm == "sac" else TD3Agent)(shape, hidden=8)
    agent, env = create_agent(), environment()
    replay = None if algorithm == "ppo" else ReplayBuffer(12, shape, generator=torch.Generator().manual_seed(91))
    inputs = {"obs": torch.randn(8, 1), "actions": torch.rand(8, 1) * 2 - 1,
              "rewards": torch.randn(8, 1), "next_obs": torch.randn(8, 1),
              "terminated": torch.zeros(8, 1, dtype=torch.bool)}
    if replay is not None:
        replay.add(inputs["obs"], inputs["actions"], inputs["rewards"], inputs["next_obs"], inputs["terminated"])
        update = lambda model, memory: model.update(memory.sample(4))
    else:
        observations = torch.randn(4, 2, 1)
        samples = [agent.collect(observation) for observation in observations]
        rollout = {"obs": observations,
                   "actions": torch.stack([sample["action"] for sample in samples]),
                   "raw_actions": torch.stack([sample["raw_action"] for sample in samples]),
                   "old_log_probs": torch.stack([sample["log_prob"] for sample in samples]),
                   "values": torch.stack([sample["value"] for sample in samples]),
                   "rewards": torch.randn(4, 2, 1), "terminated": torch.zeros(4, 2, 1, dtype=torch.bool),
                   "next_values": torch.zeros(4, 2, 1)}
        update = lambda model, memory: model.update(rollout)
    update(agent, replay)
    update(agent, replay)
    path = tmp_path / (algorithm + ".pt")
    config, source = {"algorithm": algorithm}, {"source": "unit-test"}
    save_checkpoint(path, agent=agent, env=env, replay=replay,
                    runner_state={"ppo_rollout_boundary": True, "utd_credit": 0.25},
                    config=config, source_identity=source, budget_state={"charged_seconds": 3.0})
    update(agent, replay)
    expected = deepcopy(agent.checkpoint_state())
    resumed = create_agent()
    resumed_env = environment()
    resumed_replay = None if replay is None else ReplayBuffer(12, shape)
    load_checkpoint(path, agent=resumed, env=resumed_env, replay=resumed_replay,
                    expected_config=config, expected_source=source)
    update(resumed, resumed_replay)
    assert_tree_equal(resumed.checkpoint_state(), expected)
