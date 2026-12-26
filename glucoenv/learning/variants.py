"""Training objectives with actor-compatible exports and additional resume state."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .candidates import CrossQSACAgent
from .ppo import PPOAgent, _Critic, compute_gae


# Actual GuardianRT limits from glucoenv/env/params/sensor_params.csv. The
# collector normalizes the latest public reading with these sensor bounds.
SENSOR_MIN, SENSOR_MAX = 39., 600.
CONTROL_QUANTUM = 1./20480
DIAGNOSTIC_UPDATES = {(1638400*k-10000)//32 for k in range(1, 6)}


class _TrainingVariant:
    def _settings(self):
        return dict(recipe=self.recipe, source=sha256(Path(__file__).read_bytes()).hexdigest())

    def checkpoint_state(self):
        return dict(self.state_dict(), campaign_variant=self._settings())

    def load_checkpoint_state(self, state):
        if state.get('campaign_variant') != self._settings():
            raise ValueError('Variant or learner code changed on resume')
        self.load_state_dict(state)


def spo_objective(ratio, advantage, epsilon):
    """Xie et al. (ICML 2025), Equation 16, maximized per sample."""
    return ratio * advantage - (advantage.abs() / (2 * epsilon)) * (ratio - 1).square()


class SimplePolicyAgent(_TrainingVariant, PPOAgent):
    def __init__(self, *args, epsilon, **kwargs):
        if epsilon not in (.1, .2, .3):
            raise ValueError('Unknown SPO epsilon')
        self.recipe = dict(kind='spo', epsilon=epsilon)
        super().__init__(*args, **kwargs)

    def _actor_objective(self, ratio, advantages):
        return spo_objective(ratio, advantages, self.recipe['epsilon'])


def public_costs(obs, terminated):
    """Two per-decision costs. Only the newest pre-action CGM and reset signal."""
    threshold = 2 * (54. - SENSOR_MIN) / (SENSOR_MAX - SENSOR_MIN) - 1
    return torch.cat(((obs[..., -1, 0:1] < threshold).float(), terminated.float()), dim=-1)


def projected_dual(dual, rates, budgets, step):
    errors = (rates - budgets) / budgets.clamp_min(CONTROL_QUANTUM)
    return (dual + step * errors).clamp_min(0.), errors


def penalized_advantages(reward_adv, cost_adv, dual):
    return (reward_adv - (cost_adv * dual).sum(-1, keepdim=True)) / (1 + dual.sum())


class LagrangianAgent(_TrainingVariant, PPOAgent):
    """Independent cost baselines with projected integral dual ascent."""
    needs_next_observation = True

    def __init__(self, *args, dual_step, budgets, **kwargs):
        if dual_step not in (.001, .01, .1) or len(budgets) != 2 or any(not 0 <= x <= 1 for x in budgets):
            raise ValueError('Invalid constraint parameters')
        self.recipe = dict(kind='lag', dual_step=dual_step, budgets=list(budgets))
        super().__init__(*args, **kwargs)
        if self.config['encoder'] != 'mlp':
            raise ValueError('Expected a feedforward policy')
        self.budgets = torch.tensor(budgets, dtype=torch.float32, device=self.device)
        self.dual = torch.zeros_like(self.budgets)
        # Do not advance the policy's random streams. Zero the final heads so
        # initially absent events carry no arbitrary advantage.
        with torch.random.fork_rng(devices=[]):
            self.cost_values = nn.ModuleList([
                _Critic(self.obs_shape, 'mlp', self.config['hidden']) for _ in budgets
            ]).to(self.device)
            for net in self.cost_values:
                nn.init.zeros_(net.head.weight)
        self.cost_optimizer = torch.optim.Adam(self.cost_values.parameters(), lr=self.config['lr'], eps=1e-5)

    def _prepare(self, rollout):
        data = super()._prepare(rollout)
        following = rollout['next_obs'].detach().to(self.device, dtype=torch.float32)
        if following.shape != data['obs'].shape or not torch.isfinite(following).all():
            raise ValueError('Cost bootstrap requires finite public successor observations')
        data['next_obs'] = following
        return data

    def _compute_costs(self, data):
        costs = public_costs(data['obs'], data['terminated'])
        rates = costs.mean((0, 1))
        self.dual, errors = projected_dual(self.dual, rates, self.budgets, self.recipe['dual_step'])
        flat = data['obs'].flatten(0, 1)
        following = data['next_obs'].flatten(0, 1)
        with torch.no_grad():
            gaes, returns = [], []
            for k, net in enumerate(self.cost_values):
                event = costs[..., k:k+1]
                advantage, target = compute_gae(
                    event, net(flat).reshape_as(event), net(following).reshape_as(event),
                    data['terminated'], data['truncated'], self.config['gamma'], self.config['gae_lambda'])
                gaes.append(advantage)
                returns.append(target.reshape(-1, 1))
            gaes = torch.cat(gaes, -1)
            std = gaes.std((0, 1), unbiased=False)
            normalized = (gaes - gaes.mean((0, 1))) / (std + 1e-8)
            targets = torch.cat(returns, -1)
        # One extra cost-value epoch with a private permutation so that the
        # reward PPO update consumes exactly its normal sampling stream.
        gen = torch.Generator(device=self.device).manual_seed(230001 + self.update_count)
        order = torch.randperm(len(flat), device=self.device, generator=gen)
        losses = torch.zeros_like(self.dual)
        for ix in order.split(self.config['minibatch_size']):
            inputs = flat[ix]
            pred = torch.cat([net(inputs) for net in self.cost_values], -1)
            loss = (pred - targets[ix]).square().mean(0)
            self.cost_optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            nn.utils.clip_grad_norm_(self.cost_values.parameters(), self.config['max_grad_norm'], error_if_nonfinite=True)
            self.cost_optimizer.step()
            losses += loss.detach() * len(ix) / len(order)
        self.cost_metrics = {}
        for i, name in enumerate(('cgm54','reset')):
            for key, vector in (('rate', rates), ('error', errors), ('dual', self.dual),
                                ('value_mse', losses), ('adv_sd', std)):
                self.cost_metrics[f'{name}_{key}'] = vector[i]
        return normalized

    def _actor_advantages(self, data, normalized_advantages):
        costs = self._compute_costs(data)
        return penalized_advantages(normalized_advantages, costs, self.dual)

    def update(self, rollout):
        stats = super().update(rollout)
        return dict(stats, **self.cost_metrics)

    def state_dict(self):
        return dict(super().state_dict(), dual=self.dual.detach().clone(),
                    cost_values=deepcopy(self.cost_values.state_dict()),
                    cost_optimizer=deepcopy(self.cost_optimizer.state_dict()))

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.dual.copy_(state['dual'])
        self.cost_values.load_state_dict(state['cost_values'])
        self.cost_optimizer.load_state_dict(deepcopy(state['cost_optimizer']))


@dataclass
class _Advantages:
    """Keep three matched advantages through the base PPO minibatch shuffle."""
    reward: torch.Tensor
    cgm: torch.Tensor
    reset: torch.Tensor

    def reshape(self, *shape):
        return _Advantages(*(a.reshape(*shape) for a in (self.reward,self.cgm,self.reset)))

    def __getitem__(self, indices):
        return _Advantages(*(a[indices] for a in (self.reward,self.cgm,self.reset)))


def cspo_surrogate(ratio, advantages, dual, errors, sensitivity, clip, coefficient):
    bounded = ratio.clamp(1 - clip, 1 + clip)
    reward = torch.minimum(ratio * advantages.reward, bounded * advantages.reward).mean()
    costs = torch.cat((advantages.cgm,advantages.reset), -1)
    excess = errors + (torch.maximum(ratio * costs, bounded * costs) - costs).mean(0)
    penalty = (dual * excess + .5 * coefficient * sensitivity * excess.relu().square()).sum()
    return (reward - penalty) / (1 + dual.sum())


class SensitiveAgent(LagrangianAgent):
    """Optional normalized two-cost adaptation of CSPO (ICML 2026)."""
    def __init__(self, *args, coefficient, **kwargs):
        super().__init__(*args, **kwargs)
        if coefficient != .01 or self.recipe['dual_step'] != .01:
            raise ValueError('Unregistered CSPO setting')
        self.recipe.update(kind='cspo', coefficient=coefficient)
        self.sensitivity = torch.zeros_like(self.dual)

    def _actor_advantages(self, data, normalized_advantages):
        costs = self._compute_costs(data)
        self.errors = torch.stack([self.cost_metrics[k+'_error'] for k in ('cgm54','reset')])
        obs = data['obs'].flatten(0,1)
        sampled = data['raw_actions'].flatten(0,1)
        log_prob = self.evaluate_actions(obs,sampled)['log_prob']
        ratio = (log_prob - data['old_log_probs'].flatten(0,1)).exp()
        signals = (ratio * costs.flatten(0,1)).mean(0)
        for k, name in enumerate(('cgm54','reset')):
            grad = torch.autograd.grad(signals[k], tuple(self.actor.parameters()), retain_graph=k==0)
            squared = sum(g.detach().square().sum() for g in grad)
            w = (squared + 1e-8).reciprocal().clamp(.01, 10.)
            self.sensitivity[k].lerp_(w, .1 if self.update_count else 1.)
            self.cost_metrics[name+'_sensitivity'] = self.sensitivity[k]
            self.cost_metrics[name+'_cost_grad_sq'] = squared
        return _Advantages(normalized_advantages, costs[...,0:1], costs[...,1:2])

    def _actor_objective(self, ratio, advantages):
        return cspo_surrogate(ratio, advantages, self.dual, self.errors, self.sensitivity,
                              self.config['clip'], self.recipe['coefficient'])

    def state_dict(self):
        return dict(super().state_dict(), sensitivity=self.sensitivity.detach().clone())

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.sensitivity.copy_(state['sensitivity'])


class MonitoredCrossQ(_TrainingVariant, CrossQSACAgent):
    """Factorial actor step size and hidden critic kernel projection."""
    def __init__(self, *args, weight_normalization, actor_lr_scale, **kwargs):
        if type(weight_normalization) is not bool or actor_lr_scale not in (.5, 1.):
            raise ValueError('Invalid CrossQ cell')
        self.recipe = dict(kind='crossq', weight_normalization=weight_normalization, actor_lr_scale=actor_lr_scale)
        super().__init__(*args, **kwargs)
        for group in self.actor_optimizer.param_groups:
            group['lr'] = self.config['lr'] * actor_lr_scale
        self.hidden_weights = [q[i].weight for q in (self.critic.q1, self.critic.q2) for i in (1, 4)]

    @torch.no_grad()
    def _after_critic_step(self):
        if not self.recipe['weight_normalization']:
            return
        # Project each hidden neuron's incoming weight vector. The Q heads,
        # biases and BN scale/offset parameters retain unconstrained magnitudes.
        for weight in self.hidden_weights:
            weight.copy_(F.normalize(weight, dim=1))

    def _policy_values(self, obs, actions):
        values = super()._policy_values(obs, actions)
        if self.sample_diagnostics:
            with torch.no_grad():
                self.diagnostics = {}
                for label, x in [('sample',actions), ('deterministic',self.actor(obs)[0].tanh())]:
                    self.diagnostics.update({
                        label+'_action_mean': x.mean(), label+'_action_sd': x.std(unbiased=False),
                        label+'_sat_low': (x <= -.95).float().mean(),
                        label+'_sat_high': (x >= .95).float().mean()})
                norms = torch.cat([w.norm(dim=1) for w in self.hidden_weights])
                self.diagnostics.update(hidden_row_norm_mean=norms.mean(),
                    hidden_row_norm_min=norms.min(), hidden_row_norm_max=norms.max(),
                    hidden_norm_sum=sum(w.norm() for w in self.hidden_weights),
                    head_norm_sum=self.critic.q1[-1].weight.norm()+self.critic.q2[-1].weight.norm(),
                    actor_norm_sum=sum(m.weight.norm() for m in self.actor.modules() if isinstance(m, nn.Linear)),
                    policy_q_mean=torch.minimum(*values).mean(),
                    policy_q_absmax=torch.minimum(*values).abs().max())
        return values

    def update(self, batch):
        step = self.update_count + 1
        self.sample_diagnostics = step == 1 or step % 512 == 0 or step in DIAGNOSTIC_UPDATES
        stats = super().update(batch)
        if self.sample_diagnostics:
            stats.update(self.diagnostics)
        return stats


def variant_factory(config):
    settings = dict(config)
    family = settings.pop('kind')
    cls = {'spo':SimplePolicyAgent, 'lag':LagrangianAgent, 'cspo':SensitiveAgent, 'crossq':MonitoredCrossQ}[family]
    return partial(cls, **settings)
