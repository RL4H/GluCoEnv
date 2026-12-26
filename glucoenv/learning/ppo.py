"""Research PPO with an exact tanh-Normal likelihood and explicit rollout masks.

The LSTM option encodes each observation window with a fresh hidden state. It is
not episode-recurrent PPO: minibatches are individual window observations, not
sequences with a carried hidden state. Physical insulin scaling belongs to the
shared task/collector and is not performed by this agent.
"""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from glucoenv.learning.distributions import sample_tanh_normal, tanh_normal_log_prob


def compute_gae(rewards, values, next_values, terminated, truncated=None, gamma=.99, gae_lambda=.95):
    """Time-major GAE: termination removes bootstrap; truncation cuts recursion.

    At a time-limit truncation, next_values must describe the terminal observation
    BEFORE autoreset. At a physiological termination its value is masked out.
    A rollout boundary is handled by the supplied last next_value and zero future
    advantage; it does not itself mark the last transition terminated.
    """
    if rewards.ndim != 3 or rewards.shape[-1] != 1:
        raise ValueError('GAE arrays must have shape (T,N,1)')
    if min(rewards.shape[:2]) < 1:
        raise ValueError('GAE requires at least one transition and one environment')
    if any(value.shape != rewards.shape for value in (values, next_values, terminated)):
        raise ValueError('GAE values and masks must have identical shapes')
    if terminated.dtype != torch.bool:
        raise TypeError('terminated must be a boolean tensor')
    if truncated is None:
        truncated = torch.zeros_like(terminated)
    if truncated.shape != rewards.shape or truncated.dtype != torch.bool:
        raise TypeError('truncated must be a boolean tensor with the reward shape')
    advantages = torch.zeros_like(rewards)
    future_advantage = torch.zeros_like(rewards[0])
    bootstrap = (~terminated).to(rewards.dtype)
    # Only the advantage recurrence depends on the next timestep.
    deltas = rewards + gamma * bootstrap * next_values - values
    continuation = gamma * gae_lambda * (~(terminated | truncated)).to(rewards.dtype)
    for timestep in range(rewards.shape[0] - 1, -1, -1):
        future_advantage = deltas[timestep] + continuation[timestep] * future_advantage
        advantages[timestep] = future_advantage
    return advantages, advantages + values


class _Encoder(nn.Module):
    def __init__(self, obs_shape, kind, hidden):
        super().__init__()
        self.kind = kind
        if kind == 'windowed-lstm':
            if len(obs_shape) != 2:
                raise ValueError('windowed-lstm requires (history,features) observations')
            self.network = nn.LSTM(obs_shape[-1], hidden, batch_first=True, dtype=torch.float32, device='cpu')
            for name, parameter in self.network.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(parameter)
                else:
                    nn.init.zeros_(parameter)
        elif kind in ('mlp', 'residual-mlp'):
            self.network = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(math.prod(obs_shape), hidden, dtype=torch.float32, device='cpu'), nn.Tanh(),
                nn.Linear(hidden, hidden, dtype=torch.float32, device='cpu'), nn.Tanh())
            for module in self.network:
                if isinstance(module, nn.Linear):
                    nn.init.orthogonal_(module.weight, math.sqrt(2))
                    nn.init.zeros_(module.bias)
        else:
            raise ValueError('encoder must be windowed-lstm, mlp or residual-mlp')

    def forward(self, observations):
        if self.kind == 'windowed-lstm':
            _, (hidden, _) = self.network(observations)
            return hidden[-1]
        if self.kind == 'residual-mlp':
            net = self.network
            first = net[2](net[1](net[0](observations)))
            return (first + net[4](net[3](first))) * math.sqrt(.5)
        return self.network(observations)


class _Actor(nn.Module):
    def __init__(self, obs_shape, encoder, hidden, initial_log_std, log_std_min, log_std_max):
        super().__init__()
        self.encoder = _Encoder(obs_shape, encoder, hidden)
        self.mean = nn.Linear(hidden, 1, dtype=torch.float32, device='cpu')
        nn.init.orthogonal_(self.mean.weight, .01)
        nn.init.zeros_(self.mean.bias)
        self.log_std = nn.Parameter(torch.full((1,), initial_log_std, dtype=torch.float32, device='cpu'))
        self.log_std_min, self.log_std_max = log_std_min, log_std_max

    def forward(self, observations):
        mean = self.mean(self.encoder(observations))
        return mean, self.log_std.clamp(self.log_std_min, self.log_std_max).expand_as(mean)


class _Critic(nn.Module):
    def __init__(self, obs_shape, encoder, hidden, predict_cgm=False):
        super().__init__()
        self.encoder = _Encoder(obs_shape, encoder, hidden)
        self.head = nn.Linear(hidden, 1, dtype=torch.float32, device='cpu')
        nn.init.orthogonal_(self.head.weight, 1.)
        nn.init.zeros_(self.head.bias)
        if predict_cgm:
            # Match the base PPO initialization and training RNG under paired seeds.
            with torch.random.fork_rng(devices=[]):
                self.prediction = nn.Linear(hidden + 1, 1, dtype=torch.float32, device='cpu')
                nn.init.orthogonal_(self.prediction.weight, .01)
                nn.init.zeros_(self.prediction.bias)

    def forward(self, observations):
        return self.head(self.encoder(observations))

    def predictive_forward(self, observations, actions):
        features = self.encoder(observations)
        return self.head(features), self.prediction(torch.cat((features, actions), dim=-1))


class PPOAgent:
    """On-policy agent; collect time-major rollouts on the simulator device.

    update requires obs, actions, raw_actions, old_log_probs, rewards, terminated
    and next_values. Optional values are the collection-time value predictions;
    if absent, the unchanged pre-update critic computes them. truncated is an
    optional time-limit mask distinct from physiological termination.
    With prediction_coef > 0, next_cgm supplies the newest sample in the next
    normalized public observation. Episode boundaries are masked in the loss.
    """
    algorithm = 'ppo'
    policy_version = 'tanh-gaussian-v1'

    def __init__(self, obs_shape, device='cpu', encoder='windowed-lstm', hidden=64, lr=3e-4,
                 gamma=.99, gae_lambda=.95, clip=.2, entropy_coef=.001, value_coef=.5,
                 epochs=5, minibatch_size=1024, max_grad_norm=.5, target_kl=.03,
                 initial_log_std=-.5, log_std_min=-5., log_std_max=2., prediction_coef=0.):
        obs_shape = tuple(int(size) for size in obs_shape)
        if not obs_shape or min(obs_shape) <= 0 or min(hidden, epochs, minibatch_size) < 1:
            raise ValueError('Observation dimensions, hidden size, epochs and minibatch size must be positive')
        scalars = (lr, gamma, gae_lambda, clip, entropy_coef, value_coef, max_grad_norm,
                   initial_log_std, log_std_min, log_std_max)
        if not all(math.isfinite(value) for value in scalars) or target_kl is not None and not math.isfinite(target_kl):
            raise ValueError('PPO hyperparameters must be finite')
        if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1 and 0 < clip < 1):
            raise ValueError('Invalid discount, GAE lambda or clipping coefficient')
        if min(lr, max_grad_norm, value_coef) <= 0 or entropy_coef < 0 or target_kl is not None and target_kl <= 0:
            raise ValueError('Learning rate, clipping norm, value weight and KL target must be positive')
        if not log_std_min <= initial_log_std <= log_std_max:
            raise ValueError('Initial log standard deviation must lie inside its explicit bounds')
        if not math.isfinite(prediction_coef) or prediction_coef < 0:
            raise ValueError('Prediction coefficient must be finite and nonnegative')
        if prediction_coef and (len(obs_shape) != 2 or obs_shape[-1] != 2):
            raise ValueError('CGM prediction requires observations with (history, CGM/insulin) dimensions')
        self.config = dict(obs_shape=list(obs_shape), device=str(torch.device(device)), encoder=encoder,
                           hidden=int(hidden), lr=float(lr), gamma=float(gamma), gae_lambda=float(gae_lambda),
                           clip=float(clip), entropy_coef=float(entropy_coef), value_coef=float(value_coef),
                           epochs=int(epochs), minibatch_size=int(minibatch_size), max_grad_norm=float(max_grad_norm),
                           target_kl=target_kl, initial_log_std=float(initial_log_std),
                           log_std_min=float(log_std_min), log_std_max=float(log_std_max))
        if prediction_coef:
            self.config['prediction_coef'] = float(prediction_coef)
        self.device, self.obs_shape = torch.device(device), obs_shape
        self.actor = _Actor(obs_shape, encoder, hidden, initial_log_std, log_std_min, log_std_max).to(self.device)
        self.critic = _Critic(obs_shape, encoder, hidden, predict_cgm=bool(prediction_coef)).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.counters = dict(rollout_updates=0, interactions=0, actor_updates=0, critic_updates=0,
                             actor_optimizer_examples=0, critic_optimizer_examples=0)

    @property
    def update_count(self):
        return self.counters['rollout_updates']

    def _observations(self, observations):
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if observations.ndim != len(self.obs_shape) + 1 or tuple(observations.shape[1:]) != self.obs_shape:
            raise ValueError(f'Expected observations (N,{self.obs_shape}), got {tuple(observations.shape)}')
        return observations

    @torch.no_grad()
    def collect(self, observations):
        observations = self._observations(observations)
        mean, log_std = self.actor(observations)
        action, log_prob, raw = sample_tanh_normal(mean, log_std)
        return dict(action=action, log_prob=log_prob, raw_action=raw, value=self.critic(observations))

    @torch.no_grad()
    def act(self, observations, deterministic=False):
        observations = self._observations(observations)
        mean, log_std = self.actor(observations)
        if deterministic:
            return mean.tanh()
        action, _, _ = sample_tanh_normal(mean, log_std)
        return action

    @torch.no_grad()
    def value(self, observations):
        return self.critic(self._observations(observations))

    @torch.no_grad()
    def _rollout_values(self, observations):
        # A single LSTM forward over the full rollout can dominate cuDNN workspace.
        # Every window has its own fresh hidden state, so preserve order across chunks.
        batch_size = self.config['minibatch_size']
        if self.config['encoder'] != 'windowed-lstm' or len(observations) <= batch_size:
            return self.critic(observations)
        return torch.cat([self.critic(chunk) for chunk in observations.split(batch_size)])

    def evaluate_actions(self, observations, raw_actions):
        """Recompute exact normalized-action log likelihood without sampling."""
        observations = self._observations(observations)
        raw_actions = torch.as_tensor(raw_actions, dtype=torch.float32, device=self.device)
        if raw_actions.shape != (observations.shape[0], 1):
            raise ValueError('Raw actions must have shape (N,1)')
        mean, log_std = self.actor(observations)
        return dict(log_prob=tanh_normal_log_prob(mean, log_std, raw_actions),
                    value=self.critic(observations))

    def _prepare(self, rollout):
        required = ('obs', 'actions', 'raw_actions', 'old_log_probs', 'rewards', 'terminated', 'next_values')
        if 'prediction_coef' in self.config:
            required += ('next_cgm',)
        if any(key not in rollout for key in required):
            raise ValueError(f'Rollout requires {required}')
        observations = torch.as_tensor(rollout['obs'], dtype=torch.float32, device=self.device).detach()
        if observations.ndim != len(self.obs_shape) + 2 or tuple(observations.shape[2:]) != self.obs_shape:
            raise ValueError('Rollout observations must have shape (T,N,*obs_shape)')
        time_steps, n_envs = observations.shape[:2]
        if min(time_steps, n_envs) < 1:
            raise ValueError('Empty rollouts do not perform learning')
        result = dict(obs=observations)
        for key in required[1:]:
            value = torch.as_tensor(rollout[key], device=self.device).detach()
            if value.shape != (time_steps, n_envs, 1):
                raise ValueError(f'{key} must have shape (T,N,1)')
            if key == 'terminated':
                if value.dtype != torch.bool:
                    raise TypeError('terminated must be boolean')
            else:
                value = value.to(torch.float32)
            result[key] = value
        truncated = torch.as_tensor(rollout.get('truncated', torch.zeros_like(result['terminated'])), device=self.device)
        if truncated.dtype != torch.bool or truncated.shape != result['terminated'].shape:
            raise TypeError('truncated must be boolean with shape (T,N,1)')
        result['truncated'] = truncated
        if 'values' in rollout:
            values = torch.as_tensor(rollout['values'], device=self.device, dtype=torch.float32).detach()
            if values.shape != result['rewards'].shape:
                raise ValueError('values must have shape (T,N,1)')
        else:
            values = self._rollout_values(observations.reshape(-1, *self.obs_shape)).reshape(time_steps, n_envs, 1)
        result['values'] = values
        if not torch.stack([torch.isfinite(value).all() for value in result.values()]).all():
            raise FloatingPointError('Rollout contains nonfinite observations, actions, values, likelihoods or rewards')
        if not torch.allclose(result['actions'], result['raw_actions'].tanh(), atol=1e-6, rtol=1e-5):
            raise ValueError('Normalized actions must equal tanh(raw_actions); physical insulin is not a policy action')
        return result

    def _actor_advantages(self, data, normalized_advantages):
        return normalized_advantages

    def _actor_objective(self, ratio, advantages):
        clip = self.config['clip']
        return torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)

    def update(self, rollout):
        data = self._prepare(rollout)
        with torch.no_grad():
            advantages, returns = compute_gae(data['rewards'], data['values'], data['next_values'],
                                              data['terminated'], data['truncated'],
                                              self.config['gamma'], self.config['gae_lambda'])
            advantage_mean = advantages.mean()
            advantage_std = advantages.std(unbiased=False)
            normalized_advantages = (advantages - advantage_mean) / (advantage_std + 1e-8)
        count = data['obs'].shape[0] * data['obs'].shape[1]
        flat = {key: value.reshape(count, *value.shape[2:]) for key, value in data.items()}
        advantages = self._actor_advantages(data, normalized_advantages).reshape(count, 1)
        returns = returns.reshape(count, 1)
        prediction_coef = self.config.get('prediction_coef', 0.)
        if prediction_coef:
            prediction_valid = ~(flat['terminated'] | flat['truncated'])
            # The standard CGM normalization makes one target unit equal 18 mg/dL.
            cgm_delta = 10. * (flat['next_cgm'] - flat['obs'][:, -1, 0:1])
        # Metrics stay on the learner device until the rollout update finishes.
        sums = torch.zeros(7 if prediction_coef else 6, dtype=torch.float32, device=self.device)
        actor_steps = critic_steps = actor_examples = critic_examples = kl_samples = 0
        actor_stopped = False
        # Match the float32 tensor comparison while reading KL just once per minibatch.
        target_kl = self.config['target_kl']
        if target_kl is not None:
            target_kl = torch.tensor(target_kl, dtype=torch.float32, device='cpu').item()
        for _ in range(self.config['epochs']):
            permutation = torch.randperm(count, device=self.device)
            for begin in range(0, count, self.config['minibatch_size']):
                indices = permutation[begin:begin + self.config['minibatch_size']]
                observations = flat['obs'][indices]
                if not actor_stopped:
                    mean, log_std = self.actor(observations)
                    log_prob = tanh_normal_log_prob(mean, log_std, flat['raw_actions'][indices])
                    log_ratio = log_prob - flat['old_log_probs'][indices]
                    ratio = log_ratio.exp()
                    approximate_kl = ((ratio - 1) - log_ratio).mean().detach()
                    observed_kl = approximate_kl.item()
                    if not math.isfinite(observed_kl):
                        raise FloatingPointError('PPO KL is nonfinite')
                    sums[5] += approximate_kl
                    kl_samples += 1
                    if target_kl is not None and observed_kl > target_kl:
                        actor_stopped = True
                    else:
                        minibatch_advantages = advantages[indices]
                        objective = self._actor_objective(ratio, minibatch_advantages)
                        # Current-policy Monte Carlo entropy of the TRANSFORMED
                        # density, not Gaussian entropy or old-action cross entropy.
                        _, entropy_log_prob, _ = sample_tanh_normal(mean, log_std)
                        entropy = -entropy_log_prob.mean()
                        actor_loss = -objective.mean() - self.config['entropy_coef'] * entropy
                        if not math.isfinite(actor_loss.item()):
                            raise FloatingPointError('PPO actor loss is nonfinite')
                        self.actor_optimizer.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.config['max_grad_norm'], error_if_nonfinite=True)
                        self.actor_optimizer.step()
                        sums[0] += actor_loss.detach()
                        sums[1] += entropy.detach()
                        sums[2] += norm.detach()
                        actor_steps += 1
                        actor_examples += len(indices)
                if prediction_coef:
                    predictions, cgm_prediction = self.critic.predictive_forward(observations, flat['actions'][indices])
                    valid = prediction_valid[indices]
                    errors = F.smooth_l1_loss(cgm_prediction, cgm_delta[indices], reduction='none')
                    prediction_error = errors.masked_fill(~valid, 0.).sum()
                    auxiliary_loss = prediction_coef * prediction_error / valid.sum().clamp_min(1)
                    sums[6] += prediction_error.detach()
                else:
                    predictions = self.critic(observations)
                critic_loss = F.mse_loss(predictions, returns[indices])
                weighted_loss = self.config['value_coef'] * critic_loss
                if prediction_coef:
                    weighted_loss = weighted_loss + auxiliary_loss
                if not math.isfinite(weighted_loss.item()):
                    raise FloatingPointError('PPO critic loss is nonfinite')
                self.critic_optimizer.zero_grad(set_to_none=True)
                weighted_loss.backward()
                norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.config['max_grad_norm'], error_if_nonfinite=True)
                self.critic_optimizer.step()
                sums[3] += critic_loss.detach()
                sums[4] += norm.detach()
                critic_steps += 1
                critic_examples += len(indices)
        with torch.no_grad():
            predictions = self._rollout_values(flat['obs'])
            returns_variance = returns.var(unbiased=False)
            explained_variance = 1 - (returns - predictions).var(unbiased=False) / (returns_variance + 1e-8)
            values = [sums[0] / max(actor_steps, 1), sums[1] / max(actor_steps, 1),
                      sums[2] / max(actor_steps, 1), sums[3] / critic_steps,
                      sums[4] / critic_steps, sums[5] / max(kl_samples, 1),
                      advantage_mean, advantage_std, returns_variance, explained_variance,
                      data['rewards'].mean()]
            if prediction_coef:
                valid_examples = prediction_valid.sum() * self.config['epochs']
                values.append(sums[6] / valid_examples.clamp_min(1))
            numbers = torch.stack(values).cpu().tolist()
        if not all(math.isfinite(number) for number in numbers):
            raise FloatingPointError('PPO update metrics are nonfinite')
        self.counters['rollout_updates'] += 1
        self.counters['interactions'] += count
        self.counters['actor_updates'] += actor_steps
        self.counters['critic_updates'] += critic_steps
        self.counters['actor_optimizer_examples'] += actor_examples
        self.counters['critic_optimizer_examples'] += critic_examples
        keys = ('actor_loss', 'entropy', 'actor_grad_norm', 'critic_loss', 'critic_grad_norm',
                'approx_kl', 'advantage_mean', 'advantage_std', 'returns_variance',
                'explained_variance', 'reward_mean')
        if prediction_coef:
            keys += ('prediction_loss',)
        return dict(zip(keys, numbers), actor_steps=actor_steps, critic_steps=critic_steps,
                    actor_early_stopped=actor_stopped, rollout_transitions=count, **self.counters)

    def state_dict(self):
        """Complete agent snapshot; global Torch/NumPy/Python RNG is runner-owned."""
        return deepcopy(dict(schema_version=1, algorithm='ppo', policy_version='tanh-gaussian-v1',
                             recurrent_semantics='fresh_hidden_per_window' if self.config['encoder'] == 'windowed-lstm' else 'feedforward_history',
                             config=self.config, actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                             actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
                             counters=self.counters))

    def load_state_dict(self, state):
        if state.get('schema_version') != 1 or state.get('algorithm') != 'ppo' or state.get('policy_version') != 'tanh-gaussian-v1':
            raise ValueError('Unsupported PPO checkpoint schema or action likelihood')
        expected, received = self.config.copy(), state['config'].copy()
        expected.pop('device')
        received.pop('device')
        if expected != received:
            raise ValueError('PPO checkpoint hyperparameters/architecture must match the constructed agent')
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.actor_optimizer.load_state_dict(deepcopy(state['actor_optimizer']))
        self.critic_optimizer.load_state_dict(deepcopy(state['critic_optimizer']))
        if set(state['counters']) != set(self.counters):
            raise ValueError('PPO checkpoint counters are incomplete')
        self.counters = {key: int(value) for key, value in state['counters'].items()}

    checkpoint_state = state_dict
    load_checkpoint_state = load_state_dict
