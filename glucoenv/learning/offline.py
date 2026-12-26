"""Logged-data learners. The study runner controls which chronological prefix is visible."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .distributions import tanh_normal_log_prob
from .offpolicy import GaussianActor, TwinCritic, _frozen, _mlp, _soft_update
from .task import normalized_to_insulin


EXPECTILE = .7
INVERSE_TEMPERATURE = 3.
MAX_WEIGHT = 100.


class IQL:
    def __init__(self, shape, config, device):
        features = math.prod(shape)
        hidden = config['hidden']
        self.gamma, self.tau = config['gamma'], config['tau']
        self.actor = GaussianActor(features, hidden).to(device)
        self.critic = TwinCritic(features, hidden).to(device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.value = nn.Sequential(nn.Flatten(start_dim=1), _mlp(features, 1, hidden)).to(device)
        self.optimizers = {
            name: torch.optim.Adam(model.parameters(), lr=config['lr'])
            for name, model in (('actor', self.actor), ('critic', self.critic), ('value', self.value))
        }

    def update(self, batch):
        observations, actions = batch['obs'], batch['actions']
        with torch.no_grad():
            logged_q = torch.minimum(*self.target(observations, actions))
        residual = logged_q - self.value(observations)
        expectile_weight = torch.where(residual > 0., EXPECTILE, 1. - EXPECTILE)
        value_loss = (expectile_weight * residual.square()).mean()
        self._step('value', value_loss)

        with torch.no_grad():
            next_values = self.value(batch['next_obs'])
            target = torch.where(batch['terminated'], batch['rewards'],
                                 batch['rewards'] + self.gamma * next_values)
            advantage = logged_q - self.value(observations)
            weights = (INVERSE_TEMPERATURE * advantage).clamp(max=math.log(MAX_WEIGHT)).exp()
        q1, q2 = self.critic(observations, actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self._step('critic', critic_loss)

        mean, log_std = self.actor(observations)
        raw_actions = actions.clamp(-1. + 1e-6, 1. - 1e-6).atanh()
        actor_loss = -(weights * tanh_normal_log_prob(mean, log_std, raw_actions)).mean()
        self._step('actor', actor_loss)
        _soft_update(self.target, self.critic, self.tau)
        metrics = torch.stack((value_loss.detach(), critic_loss.detach(), actor_loss.detach(),
                               weights.mean(), advantage.mean())).cpu().tolist()
        if not all(math.isfinite(value) for value in metrics):
            raise FloatingPointError('IQL optimizer produced nonfinite metrics')
        return dict(zip(('value_loss', 'critic_loss', 'actor_loss', 'mean_weight', 'mean_advantage'), metrics))

    def _step(self, name, loss):
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    def snapshot(self):
        return {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.target.state_dict(),
            'value': self.value.state_dict(),
            'optimizers': {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
        }


FLOW = dict(flow_steps=10, distillation_weight=3., normalize_q_loss=True,
            target_q_aggregation='mean', eval_latent=0.)


class FixedFlowPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.policy = _mlp(math.prod(config['obs_shape']) + 1, 1, config['hidden'])
        self.rate, self.curve = config['max_insulin'], config['action_curve']

    def raw_action(self, observations, latent):
        return self.policy(torch.cat((observations.flatten(1), latent), dim=-1))

    def forward(self, observations):
        # Evaluation uses the same scalar latent for every state and decision.
        latent = torch.full_like(observations[:, -1, :1], FLOW['eval_latent'])
        action = self.raw_action(observations, latent).clamp(-1., 1.)
        return normalized_to_insulin(action, self.rate, self.curve)


class FlowQLearner:
    def __init__(self, config, device):
        inputs = math.prod(config['obs_shape'])
        self.actor = FixedFlowPolicy(config).to(device)
        self.critic = TwinCritic(inputs, config['hidden']).to(device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.velocity = _mlp(inputs + 2, 1, config['hidden']).to(device)
        self.optimizer = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters(), *self.velocity.parameters()], lr=config['lr'])
        self.gamma, self.tau = config['gamma'], config['tau']
        self.noise = torch.Generator(device=device).manual_seed(config['seed'] + 11939)

    def field(self, observations, state, time_fraction):
        return self.velocity(torch.cat((observations, state, time_fraction), dim=-1))

    @torch.no_grad()
    def flow_teacher(self, observations, noise):
        flattened = observations.flatten(1)
        state = noise
        steps = FLOW['flow_steps']
        for index in range(steps):
            fraction = torch.full_like(state, index / steps)
            state = state + self.field(flattened, state, fraction) / steps
        return state.clamp(-1., 1.)

    @torch.no_grad()
    def critic_target(self, rewards, following, terminated, latent):
        next_actions = self.actor.raw_action(following, latent).clamp(-1., 1.)
        q1, q2 = self.target(following, next_actions)
        return torch.where(terminated, rewards, rewards + self.gamma * (q1 + q2) * .5)

    def update(self, batch):
        observations, actions = batch['obs'], batch['actions']
        random_options = dict(device=actions.device, dtype=actions.dtype, generator=self.noise)
        target = self.critic_target(batch['rewards'], batch['next_obs'], batch['terminated'],
                                    torch.randn(actions.shape, **random_options))
        q1, q2 = self.critic(observations, actions)
        critic_loss = .5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))

        x0 = torch.randn(actions.shape, **random_options)
        time_fraction = torch.rand(actions.shape, **random_options)
        interpolated = torch.lerp(x0, actions, time_fraction)
        flow_loss = F.mse_loss(self.field(observations.flatten(1), interpolated, time_fraction), actions - x0)

        latent = torch.randn(actions.shape, **random_options)
        teacher_actions = self.flow_teacher(observations, latent)
        student_actions = self.actor.raw_action(observations, latent)
        distill_loss = F.mse_loss(student_actions, teacher_actions)
        with _frozen(self.critic):
            actor_qs = self.critic(observations, student_actions.clamp(-1., 1.))
        actor_q = .5 * (actor_qs[0] + actor_qs[1])
        q_scale = actor_q.detach().abs().mean().clamp_min(1e-6)
        q_loss = -actor_q.mean() / q_scale
        actor_loss = FLOW['distillation_weight'] * distill_loss + q_loss

        self.optimizer.zero_grad(set_to_none=True)
        (critic_loss + flow_loss + actor_loss).backward()
        # The official implementation interpolates targets with pre-step critics.
        _soft_update(self.target, self.critic, self.tau)
        self.optimizer.step()
        values = torch.stack((critic_loss.detach(), flow_loss.detach(), actor_loss.detach(),
                              distill_loss.detach(), q_loss.detach(), q_scale)).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError('FQL produced nonfinite update metrics')
        return dict(zip(('critic_loss', 'flow_loss', 'actor_loss', 'distill_loss', 'q_loss', 'q_scale'), values))

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
                    velocity=self.velocity.state_dict(), optimizer=self.optimizer.state_dict(),
                    latent_rng=self.noise.get_state())


MODEL = dict(members=3, model_width=32, horizon=2, action_offsets=[0., -.1, .1, -.2, .2],
            support_quantiles=[.05, .95], disagreement_penalty=.5, minimum_score_gain=.01,
            audit_every_n_rows=20, updates_per_prior_updates=4)


class Planner(nn.Module):
    def __init__(self, shape, prior_width, config, device):
        super().__init__()
        inputs = math.prod(shape)
        self.actor = GaussianActor(inputs, prior_width).requires_grad_(False)
        self.value = nn.Sequential(nn.Flatten(start_dim=1), _mlp(inputs, 1, prior_width)).requires_grad_(False)
        self.models = nn.ModuleList(_mlp(inputs + 1, 3, MODEL['model_width']) for _ in range(MODEL['members']))
        self.support = _mlp(inputs, 2, MODEL['model_width'])
        self.gamma, self.rate, self.curve = config['gamma'], config['max_insulin'], config['action_curve']
        self.register_buffer('offsets', torch.tensor(MODEL['action_offsets'], dtype=torch.float32), persistent=False)
        self.register_buffer('quantiles', torch.tensor(MODEL['support_quantiles'], dtype=torch.float32), persistent=False)
        self.register_buffer('diagnostics', torch.zeros(5, dtype=torch.float64), persistent=False)
        self.to(device)

    def support_bounds(self, observations):
        return self.support(observations.flatten(1)).clamp(-1., 1.).sort(dim=-1).values

    def prior(self, observations):
        return self.actor(observations)[0].tanh()

    def physical(self, actions):
        return normalized_to_insulin(actions, self.rate, self.curve)

    def transition(self, member, observations, actions):
        features = torch.cat((observations.flatten(1), actions), dim=-1)
        return self.models[member](features).chunk(3, dim=-1)

    def shift_history(self, observations, actions, delta):
        cgm = (observations[:, -1, :1] + delta / 10.).clamp(-1., 1.)
        insulin = (2. * self.physical(actions) / self.rate - 1.).clamp(-1., 1.)
        newest = torch.cat((cgm, insulin), dim=-1).unsqueeze(1)
        return torch.cat((observations[:, 1:], newest), dim=1)

    def model_loss(self, member, batch):
        obs, action = batch['obs'], batch['actions']
        delta, reward, terminal_logit = self.transition(member, obs, action)
        valid = ~batch['terminated']
        target = 10. * (batch['next_obs'][:, -1, :1] - obs[:, -1, :1])
        delta_error = F.smooth_l1_loss(delta, target, reduction='none')
        cgm_loss = delta_error.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)
        reward_loss = F.smooth_l1_loss(reward, batch['rewards'])
        terminal_loss = F.binary_cross_entropy_with_logits(terminal_logit, batch['terminated'].float())
        return cgm_loss + reward_loss + terminal_loss

    def support_loss(self, batch):
        estimates = self.support(batch['obs'].flatten(1))
        error = batch['actions'] - estimates
        return torch.maximum(self.quantiles * error, (self.quantiles - 1.) * error).mean()

    @torch.no_grad()
    def one_step_audit(self, batch):
        prediction = torch.stack([
            torch.cat(self.transition(i, batch['obs'], batch['actions']), dim=-1)
            for i in range(MODEL['members'])
        ])
        delta, reward, terminal_logit = prediction.mean(0).chunk(3, dim=-1)
        valid = ~batch['terminated']
        target_delta = 10. * (batch['next_obs'][:, -1, :1] - batch['obs'][:, -1, :1])
        delta_error = (delta - target_delta).abs().masked_fill(~valid, 0.)
        support = self.support_bounds(batch['obs'])
        supported = (batch['actions'] >= support[:, :1]) & (batch['actions'] <= support[:, 1:])
        return dict(
            rows=len(batch['actions']), nonterminal_rows=int(valid.sum()),
            absolute_cgm_error_normalized=float(delta_error.sum() / valid.sum().clamp_min(1) / 10.),
            absolute_reward_error=float((reward - batch['rewards']).abs().mean()),
            terminal_brier=float((terminal_logit.sigmoid() - batch['terminated'].float()).square().mean()),
            reward_disagreement=float(prediction[:, :, 1].std(dim=0, unbiased=False).mean()),
            logged_action_support_fraction=float(supported.float().mean()),
        )

    @torch.no_grad()
    def plan(self, observations, *, track=False):
        prior = self.prior(observations)
        actions = (prior + self.offsets).clamp(-1., 1.)
        bounds = self.support_bounds(observations)
        supported = (actions >= bounds[:, :1]) & (actions <= bounds[:, 1:])
        supported[:, 0] = True
        obs = observations.repeat_interleave(len(self.offsets), dim=0)
        first_actions = actions.reshape(-1, 1)
        values = []
        for member in range(MODEL['members']):
            delta, reward, done = self.transition(member, obs, first_actions)
            following = self.shift_history(obs, first_actions, delta)
            next_actions = self.prior(following)
            next_delta, next_reward, next_done = self.transition(member, following, next_actions)
            final = self.shift_history(following, next_actions, next_delta)
            bootstrap = self.value(final)
            score = reward + self.gamma * (1. - done.sigmoid()) * (
                next_reward + self.gamma * (1. - next_done.sigmoid()) * bootstrap)
            values.append(score.reshape_as(actions))
        predictions = torch.stack(values)
        spread = predictions.std(dim=0, unbiased=False)
        score = predictions.mean(dim=0) - MODEL['disagreement_penalty'] * spread
        score = score.masked_fill(~supported, -torch.inf)
        # Zero offset is first, always admissible, and wins ties and small changes.
        score[:, 0] += MODEL['minimum_score_gain']
        selected = score.argmax(dim=1, keepdim=True)
        action = actions.gather(1, selected)
        if track:
            self.diagnostics += torch.stack((
                torch.full((), len(observations), device=observations.device, dtype=torch.int64),
                (action != prior).sum(), supported[:, 1:].sum(),
                spread.gather(1, selected).double().sum(), spread[:, 0].double().sum(),
            ))
        return action

    def forward(self, observations):
        return self.physical(self.plan(observations, track=True))

    def summarize_planning(self):
        count, changed, supported, chosen, prior = self.diagnostics.cpu().tolist()
        return dict(
            decisions=int(count), intervention_fraction=changed / max(count, 1),
            nearby_candidates_supported_fraction=supported / max(count * (len(self.offsets) - 1), 1),
            selected_disagreement=chosen / max(count, 1), prior_disagreement=prior / max(count, 1),
        )
