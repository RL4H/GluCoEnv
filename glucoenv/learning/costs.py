"""Public observation costs and frozen-policy follow-up experiments."""
from copy import deepcopy
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from .offpolicy import TwinCritic, _soft_update
from .task import normalized_to_insulin


def attenuation_fraction(obs, variant, gate):
    if variant is None:
        return torch.zeros_like(obs[:, -1, :1])
    strength = variant['strength']
    if variant['kind'] == 'uniform':
        return torch.full_like(obs[:, -1, :1], strength)
    lag = gate['trend_minutes'] // gate['cadence_minutes']
    samples = obs[:, (-1 - lag, -1), 0]
    lo, hi = gate['cgm_min_mg_dl'], gate['cgm_max_mg_dl']
    previous, latest = (lo + (samples + 1.) * ((hi - lo) / 2.)).unbind(dim=1)
    slope = ((latest - previous) / gate['trend_minutes']).clamp_max(0.)
    projected = latest + gate['projection_minutes'] * slope
    high, low = gate['reduction_starts_below_mg_dl'], gate['full_reduction_at_mg_dl']
    return (strength * ((high - projected) / (high - low)).clamp(0., 1.)).unsqueeze(1)


class MeasuredPolicy:
    def __init__(self, original, variant, gate, device):
        self.original, self.variant, self.gate = original, variant, gate
        self.stats = torch.zeros(4, dtype=torch.float64, device=device)
        self.example = None

    def action(self, obs):
        raw = self.original(obs)
        if self.variant is None:
            return raw, raw
        return raw, raw * (1. - attenuation_fraction(obs, self.variant, self.gate))

    def __call__(self, obs):
        if self.example is None:
            self.example = obs.detach().clone()
        raw, adapted = self.action(obs)
        self.stats += torch.stack(((adapted < raw).sum(), raw.double().sum(), adapted.double().sum(),
                                   torch.full((), len(obs), device=obs.device, dtype=torch.int64)))
        return adapted

    @torch.no_grad()
    def diagnostics(self, cadence, iterations=30):
        modified, original, adapted, calls = self.stats.cpu().tolist()
        batch = self.example

        def synchronize():
            if batch.device.type == 'cuda':
                torch.cuda.synchronize(batch.device)

        def measure(policy):
            for _ in range(4):
                policy(batch)
            synchronize()
            started = time.perf_counter()
            for _ in range(iterations):
                policy(batch)
            synchronize()
            return (time.perf_counter() - started) / iterations

        return dict(
            decisions=int(calls), scope='All evaluated decisions including burn-in.',
            changed_decisions=int(modified), changed_fraction=modified / calls,
            counterfactual_proposed_units=original * cadence, delivered_units=adapted * cadence,
            units_attenuated=(original - adapted) * cadence,
            latency_batch_size=len(batch), latency_iterations=iterations,
            original_seconds_per_batch=measure(self.original),
            adapted_seconds_per_batch=measure(lambda obs: self.action(obs)[1]),
        )


class FrozenCrossQ(nn.Module):
    def __init__(self, agent, rate, curve):
        super().__init__()
        self.actor, self.reward = agent.actor, agent.critic
        self.shape = agent.obs_shape
        self.rate, self.curve = rate, curve
        self.requires_grad_(False).eval()

    def normalized_action(self, obs):
        return self.actor(obs)[0].tanh()

    def physical(self, normalized):
        return normalized_to_insulin(normalized, self.rate, self.curve)

    def forward(self, obs):
        return self.physical(self.normalized_action(obs))


def public_cost(successor, terminal, config):
    newest = successor[:, -1, 0:1]
    scale = (config['cgm_max_mg_dl'] - config['cgm_min_mg_dl']) / 2.
    glucose = config['cgm_min_mg_dl'] + (newest + 1.) * scale
    span = config['onset_mg_dl'] - config['full_cost_mg_dl']
    low = ((config['onset_mg_dl'] - glucose) / span).clamp(0., 1.)
    return torch.where(terminal, torch.full_like(low, config['terminal_cost']), low)


class CostCritic:
    def __init__(self, source, config, device):
        self.source, self.config = source, config
        self.critic = TwinCritic(math.prod(source.shape), config['hidden']).to(device)
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=config['lr'])

    @torch.no_grad()
    def target_values(self, batch):
        obs, terminal = batch['obs'], batch['terminated']
        # Even the detached target networks avoid the reset state's features.
        successor = torch.where(terminal.unsqueeze(-1), obs, batch['next_obs'])
        cost = public_cost(successor, terminal, self.config)
        actions = self.source.normalized_action(successor)
        following = torch.maximum(*self.target(successor, actions))
        return cost, torch.where(terminal, cost, cost + self.config['gamma'] * following)

    def update(self, batch):
        costs, target = self.target_values(batch)
        q1, q2 = self.critic(batch['obs'], batch['actions'])
        loss = .5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        _soft_update(self.target, self.critic, self.config['tau'])
        values = torch.stack((loss.detach(), costs.mean(), target.mean(), batch['terminated'].float().mean())).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError('Cost critic update produced nonfinite statistics')
        return dict(zip(('cost_loss', 'mean_observed_cost', 'mean_cost_target', 'terminal_fraction'), values))


class RerankedPolicy(MeasuredPolicy):
    def __init__(self, source, critic, specification, device):
        super().__init__(source, None, None, device)
        self.cost = critic.requires_grad_(False).eval()
        self.offsets = torch.tensor(specification['offsets'], dtype=torch.float32, device=device)
        self.weight = specification['weight']

    def action(self, obs):
        original = self.original.normalized_action(obs)
        choices = (original + self.offsets).clamp(-1., 1.)
        tiled = obs.repeat_interleave(len(self.offsets), dim=0)
        flat = choices.reshape(-1, 1)
        reward = torch.minimum(*self.original.reward(tiled, flat)).reshape_as(choices)
        cost = torch.maximum(*self.cost(tiled, flat)).reshape_as(choices)
        score = reward - self.weight * cost
        original_score = score[:, :1]
        score_gain = (score > original_score) & ~torch.isclose(score, original_score, atol=1e-6, rtol=1e-6)
        eligible = (cost < cost[:, :1]) & score_gain
        eligible[:, 0] = True
        score = score.masked_fill(~eligible, -torch.inf)
        # Treat score differences within float32 tolerance as ties with the source.
        chosen = choices.gather(1, score.argmax(1, keepdim=True))
        return self.original.physical(original), self.original.physical(chosen)
