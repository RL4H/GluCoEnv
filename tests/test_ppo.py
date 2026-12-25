"""PPO device, rollout and minibatch regression tests (no GPU required)."""
import csv
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from glucoenv.agent.ppo.models import ActorCritic, FeatureExtractor
from glucoenv.agent.ppo.ppo import PPO
from glucoenv.agent.utils.buffers import RolloutBuffer
from glucoenv.agent.utils.reward_normalizer import RewardNormalizer
from glucoenv.agent.utils.utils import scale_observations
from glucoenv.utils.utils import Yaml2Args


def arguments(output):
    with Path('glucoenv/agent/ppo/config.yaml').open() as stream:
        values = yaml.safe_load(stream)
    values.update(n_env=2, n_step=4, batch_size=7, n_pi_epochs=1, n_vf_epochs=1,
                  verbose=False, device='cpu', env_device='cpu', experiment_dir=str(output))
    return Yaml2Args(values)


class Sensor:
    @staticmethod
    def min():
        return torch.tensor(40.)

    @staticmethod
    def max():
        return torch.tensor(600.)


class VectorEnv:
    n_env = 2
    device = 'cpu'
    sensor = Sensor()

    def __init__(self):
        self.gradient_modes = []
        self.calls = 0
        self.source = torch.nn.Parameter(torch.ones(2, 12, 2))

    def reset(self):
        return self.source.detach() * 140, torch.zeros(2, 1, dtype=torch.bool)

    def step(self, actions):
        self.gradient_modes.append(torch.is_grad_enabled())
        self.calls += 1
        observations = self.source * 140 + actions[:, None, :]
        rewards = 1 - actions.square()
        return observations, rewards, torch.zeros(2, 1, dtype=torch.bool), {}


class PPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_observation_scaling_does_not_mutate_simulator_history(self):
        observations = torch.rand(2, 12, 2)
        expected = observations.clone()
        scaled = scale_observations(observations, [0, 0], [1, 2])
        torch.testing.assert_close(observations, expected)
        torch.testing.assert_close(scaled[..., 0], observations[..., 0] * 2 - 1)
        torch.testing.assert_close(scaled[..., 1], observations[..., 1] - 1)

    def test_real_update_without_rollout_autograd_and_with_singleton_minibatch(self):
        torch.manual_seed(4)
        with tempfile.TemporaryDirectory() as output:
            args = arguments(output)
            args.eval_timesteps = 3
            env, eval_env = VectorEnv(), VectorEnv()
            model = PPO(args, env, eval_env, 'cpu')
            before = [p.detach().clone() for p in model.policy.parameters()]
            model.learn(8)
            self.assertEqual(model.interactions, 8)
            self.assertEqual(model.counter.item(), 1)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.policy.parameters())))
            self.assertTrue(torch.isfinite(model.training_logs).all())
            self.assertEqual(env.gradient_modes, [False] * 4)
            self.assertEqual(eval_env.gradient_modes, [False] * 3)
            self.assertFalse(model._last_obs.requires_grad)
            self.assertTrue(all(not b.requires_grad for b in model.rollout_buffer.buffers()))
            with (Path(output) / 'training_logs.csv').open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 2)

    def test_evaluation_and_logging_can_be_disabled_explicitly(self):
        with tempfile.TemporaryDirectory() as output:
            args = arguments(output)
            args.eval_interval, args.log_interval, args.reset_interval = 0, 0, 0
            env, eval_env = VectorEnv(), VectorEnv()
            model = PPO(args, env, eval_env, 'cpu')
            model.learn(8)
            model.learn(8)
            self.assertEqual(model.interactions, 16)
            self.assertEqual(eval_env.calls, 0)
            self.assertTrue(torch.isnan(model.training_logs[6]))
            self.assertFalse((Path(output) / 'training_logs.csv').exists())

    def test_distribution_evaluation_does_not_consume_sampling_rng(self):
        with tempfile.TemporaryDirectory() as output:
            model = ActorCritic(arguments(output))
            states = torch.ones(2, 12, 2)
            before = torch.random.get_rng_state()
            model.evaluate_actor(states, torch.zeros(2, 1))
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual(model.evaluate_critic(states[:1]).shape, (1,))
            action, value, logprob = model.get_action(states.to(torch.float64))
            self.assertTrue(all(not x.requires_grad for x in (action, value, logprob)))

    def test_multilayer_lstm_batch_isolation(self):
        with tempfile.TemporaryDirectory() as output:
            args = arguments(output)
            args.n_rnn_layers = 2
            extractor = FeatureExtractor(args)
            batch = torch.rand(3, 12, 2)
            actual = extractor(batch)
            expected = torch.cat([extractor(row[None]) for row in batch])
            torch.testing.assert_close(actual, expected)

    def test_discounted_normalizer_stays_on_device_and_tracks_resets(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            normalizer = RewardNormalizer(2, gamma=.5, device=device)
            rewards = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device=device)
            first = torch.tensor([[1., 0., 1., 0.], [1., 0., 0., 0.]], device=device)
            result = normalizer(rewards, first)
            torch.testing.assert_close(normalizer.ret, torch.tensor([3., 9.5], device=device))
            self.assertTrue(all(b.device.type == device for b in normalizer.buffers()))
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue({'ret', 'ret_rms.mean', 'ret_rms.var', 'ret_rms.count'} <= normalizer.state_dict().keys())

    def test_per_environment_normalization_uses_time_as_batch_dimension(self):
        normalizer = RewardNormalizer(2, per_env=True)
        reward = torch.tensor([[1., 2., 3.], [20., 40., 60.]])
        result = normalizer(reward, torch.zeros(2, 4), type='average')
        self.assertEqual(result.shape, reward.shape)
        torch.testing.assert_close(normalizer.ret_rms.mean, torch.tensor([2., 40.]), rtol=1e-4, atol=1e-4)

    def test_gae_stops_bootstrap_at_terminal_boundary(self):
        with tempfile.TemporaryDirectory() as output:
            args = arguments(output)
            args.n_step, args.return_type, args.normalize_reward = 3, 'discount', False
            args.gamma, args.lambda_ = 1., 1.
            buffer = RolloutBuffer(args)
            buffer.rewards.fill_(1)
            buffer.values.zero_()
            buffer.first_flag[:, 2] = 1
            buffer.compute_gae()
            torch.testing.assert_close(buffer.advantages, torch.tensor([[2., 1., 1.], [2., 1., 1.]]))


if __name__ == '__main__':
    unittest.main()
