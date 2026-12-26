"""Independent research PPO likelihood, mask, optimizer and resume tests."""
from copy import deepcopy
import math
import unittest

import torch

from glucoenv.learning.ppo import PPOAgent, compute_gae


def make_rollout(agent, time_steps=4, n_envs=2):
    observations = torch.randn(n_envs, *agent.obs_shape)
    records = {key: [] for key in ('obs', 'actions', 'raw_actions', 'old_log_probs', 'values', 'rewards', 'terminated', 'next_values')}
    for step in range(time_steps):
        sample = agent.collect(observations)
        following = torch.randn_like(observations)
        terminated = torch.zeros(n_envs, 1, dtype=torch.bool)
        if time_steps > 2 and step == 1:
            terminated[0] = True
        records['obs'].append(observations)
        records['actions'].append(sample['action'])
        records['raw_actions'].append(sample['raw_action'])
        records['old_log_probs'].append(sample['log_prob'])
        records['values'].append(sample['value'])
        records['rewards'].append(1 - (sample['action'] - .3).square())
        records['terminated'].append(terminated)
        records['next_values'].append(agent.value(following))
        observations = following
    return {key: torch.stack(values) for key, values in records.items()}


def compare_nested(testcase, expected, actual):
    if isinstance(expected, torch.Tensor):
        testcase.assertTrue(torch.equal(expected, actual))
    elif isinstance(expected, dict):
        testcase.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            compare_nested(testcase, expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        testcase.assertEqual(len(expected), len(actual))
        for left, right in zip(expected, actual):
            compare_nested(testcase, left, right)
    else:
        testcase.assertEqual(expected, actual)


class ResearchPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_collected_log_likelihood_ratio_is_one_before_update(self):
        for encoder in ('mlp', 'windowed-lstm'):
            agent = PPOAgent((12, 2), encoder=encoder, hidden=16)
            observations = torch.randn(8, 12, 2)
            collected = agent.collect(observations)
            recomputed = agent.evaluate_actions(observations, collected['raw_action'])
            torch.testing.assert_close((recomputed['log_prob'] - collected['log_prob']).exp(), torch.ones(8, 1))
            self.assertTrue((collected['action'].abs() <= 1).all())
            self.assertFalse(any(value.requires_grad for value in collected.values()))

    def test_bounded_extreme_density_gradients_and_deterministic_action(self):
        agent = PPOAgent((12, 2), encoder='mlp', hidden=16)
        observations = torch.randn(2, 12, 2)
        result = agent.evaluate_actions(observations, torch.tensor([[-30.], [30.]]))
        result['log_prob'].sum().backward()
        self.assertTrue(torch.isfinite(result['log_prob']).all())
        self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in agent.actor.parameters()))
        state = torch.random.get_rng_state()
        action = agent.act(observations, deterministic=True)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        torch.testing.assert_close(action, agent.act(observations, deterministic=True))

    def test_gae_termination_blocks_bootstrap_but_truncation_keeps_it(self):
        rewards = torch.ones(3, 1, 1)
        values = torch.zeros_like(rewards)
        next_values = 10 * torch.ones_like(rewards)
        terminal = torch.tensor([False, True, False]).reshape(3, 1, 1)
        advantages, returns = compute_gae(rewards, values, next_values, terminal, gamma=1, gae_lambda=1)
        torch.testing.assert_close(advantages[:, 0, 0], torch.tensor([12., 1., 11.]))
        torch.testing.assert_close(returns, advantages)
        truncated = torch.tensor([True, False, False]).reshape(3, 1, 1)
        advantages, _ = compute_gae(rewards, values, next_values, torch.zeros_like(terminal), truncated, gamma=1, gae_lambda=1)
        torch.testing.assert_close(advantages[:, 0, 0], torch.tensor([11., 22., 11.]))

    def test_optimizer_updates_both_architectures_and_counts_examples(self):
        for encoder in ('mlp', 'windowed-lstm'):
            torch.manual_seed(10)
            agent = PPOAgent((12, 2), encoder=encoder, hidden=16, epochs=2, minibatch_size=3, target_kl=None)
            rollout = make_rollout(agent)
            actor = deepcopy(agent.actor.state_dict())
            critic = deepcopy(agent.critic.state_dict())
            metrics = agent.update(rollout)
            self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
            self.assertTrue(any(not torch.equal(value, agent.actor.state_dict()[key]) for key, value in actor.items()))
            self.assertTrue(any(not torch.equal(value, agent.critic.state_dict()[key]) for key, value in critic.items()))
            self.assertEqual(metrics['actor_steps'], 6)
            self.assertEqual(metrics['critic_steps'], 6)
            self.assertEqual(metrics['actor_optimizer_examples'], 16)
            self.assertEqual(metrics['critic_optimizer_examples'], 16)
            self.assertEqual(metrics['interactions'], 8)

    def test_singleton_minibatch_stays_finite(self):
        agent = PPOAgent((12, 2), encoder='mlp', hidden=8, epochs=1, minibatch_size=1)
        metrics = agent.update(make_rollout(agent, time_steps=1, n_envs=1))
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertEqual(metrics['actor_steps'], 1)
        self.assertEqual(metrics['critic_steps'], 1)

    def test_rollout_critic_respects_minibatch_limit_and_window_order(self):
        torch.manual_seed(17)
        agent = PPOAgent((12, 2), encoder='windowed-lstm', hidden=8, epochs=1, minibatch_size=3)
        rollout = make_rollout(agent)
        rollout.pop('values')  # Exercise pre-update prediction and post-update diagnostics.
        flat = rollout['obs'].flatten(0, 1)
        expected_values = agent.value(flat).reshape_as(rollout['rewards'])
        _, returns = compute_gae(rollout['rewards'], expected_values, rollout['next_values'], rollout['terminated'])
        sizes = []
        hook = agent.critic.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
        try:
            metrics = agent.update(rollout)
        finally:
            hook.remove()
        self.assertLessEqual(max(sizes), agent.config['minibatch_size'])
        predictions = agent.value(flat).reshape_as(returns)
        expected = 1 - (returns - predictions).var(unbiased=False) / (returns.var(unbiased=False) + 1e-8)
        self.assertAlmostEqual(metrics['explained_variance'], expected.item(), places=5)

    def test_nonfinite_rollout_is_rejected_before_optimizer_steps(self):
        agent = PPOAgent((12, 2), encoder='mlp', hidden=8, epochs=1)
        rollout = make_rollout(agent)
        rollout['values'][-1, 0] = float('nan')
        with self.assertRaises(FloatingPointError):
            agent.update(rollout)
        self.assertFalse(agent.actor_optimizer.state)
        self.assertFalse(agent.critic_optimizer.state)

    def test_kl_stop_counts_no_actor_updates_but_trains_critic(self):
        agent = PPOAgent((12, 2), encoder='mlp', hidden=8, epochs=1, minibatch_size=8)
        rollout = make_rollout(agent)
        rollout['old_log_probs'] += 5
        actor = deepcopy(agent.actor.state_dict())
        metrics = agent.update(rollout)
        self.assertTrue(metrics['actor_early_stopped'])
        self.assertEqual(metrics['actor_steps'], 0)
        self.assertEqual(metrics['critic_steps'], 1)
        compare_nested(self, actor, agent.actor.state_dict())

    def test_cgm_prediction_masks_reset_observations_and_restores_head(self):
        torch.manual_seed(35)
        agent = PPOAgent((12, 2), hidden=8, epochs=2, minibatch_size=3, prediction_coef=.25)
        rollout = make_rollout(agent)
        rollout['next_cgm'] = rollout['obs'][:, :, -1, 0:1].tanh()
        rollout['truncated'] = torch.zeros_like(rollout['terminated'])
        rollout['truncated'][2, 1] = True
        rng = torch.random.get_rng_state()
        before = agent.checkpoint_state()
        metrics = agent.update(rollout)
        after = agent.checkpoint_state()
        self.assertGreater(metrics['prediction_loss'], 0.)
        self.assertFalse(torch.equal(before['critic']['prediction.weight'], after['critic']['prediction.weight']))

        restored = PPOAgent(**before['config'])
        restored.load_checkpoint_state(before)
        invalid = rollout['terminated'] | rollout['truncated']
        rollout['next_cgm'] = rollout['next_cgm'].masked_fill(invalid, -1.)
        torch.random.set_rng_state(rng)
        self.assertEqual(metrics, restored.update(rollout))
        compare_nested(self, after, restored.checkpoint_state())

    def test_full_checkpoint_and_restored_global_rng_reproduce_next_update_exactly(self):
        for encoder in ('mlp', 'windowed-lstm'):
            torch.manual_seed(44)
            first = PPOAgent((12, 2), encoder=encoder, hidden=8, epochs=2, minibatch_size=3, target_kl=None)
            first.update(make_rollout(first))
            snapshot = first.checkpoint_state()
            rng = torch.random.get_rng_state()
            expected_rollout = make_rollout(first)
            expected_metrics = first.update(expected_rollout)
            expected_state = first.checkpoint_state()
            second = PPOAgent(**snapshot['config'])
            second.load_checkpoint_state(snapshot)
            torch.random.set_rng_state(rng)
            actual_rollout = make_rollout(second)
            compare_nested(self, expected_rollout, actual_rollout)
            actual_metrics = second.update(actual_rollout)
            self.assertEqual(expected_metrics, actual_metrics)
            compare_nested(self, expected_state, second.checkpoint_state())

    def test_explicit_float32_parameters_do_not_mutate_global_dtype(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            agent = PPOAgent((12, 2), encoder='windowed-lstm', hidden=8)
            collected = agent.collect(torch.ones(2, 12, 2))
            self.assertEqual(torch.get_default_dtype(), torch.float64)
            self.assertTrue(all(parameter.dtype == torch.float32 for parameter in agent.actor.parameters()))
            self.assertTrue(all(value.dtype == torch.float32 for value in collected.values()))
        finally:
            torch.set_default_dtype(previous)

    def test_physical_actions_and_empty_rollouts_are_rejected(self):
        agent = PPOAgent((12, 2), encoder='mlp', hidden=8, epochs=1)
        rollout = make_rollout(agent)
        rollout['actions'] = rollout['actions'] + 2
        with self.assertRaises(ValueError):
            agent.update(rollout)
        with self.assertRaises(ValueError):
            agent.update({key: value[:0] for key, value in rollout.items()})


if __name__ == '__main__':
    unittest.main()
