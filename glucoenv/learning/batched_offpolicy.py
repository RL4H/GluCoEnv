"""Batched SAC and TD3 with independent optimizer and target state.

The leading dimension indexes independent models. Only synchronized update
schedules share a batch, so Adam's clock is common and all moments are per row.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch

from .batch_memory import DRAW_BLOCK, check_batch_memory
from .batched_graph import GraphStep
from .distributions import tanh_normal_log_prob
from .train import _make_agent


def _mlp(weights, prefix, x):
    for layer in ('0', '2', '4'):
        key = f'{prefix}.{layer}'
        x = torch.baddbmm(weights[key + '.bias'][:, None], x, weights[key + '.weight'].transpose(1, 2))
        if layer != '4':
            x = x.relu()
    return x


def _gaussian(weights, x, noise):
    mean, log_std = _mlp(weights, 'network', x).chunk(2, dim=-1)
    log_std = log_std.clamp(-5., 2.)
    raw = mean + log_std.exp() * noise
    return raw.tanh(), tanh_normal_log_prob(mean, log_std, raw)


def _critics(weights, obs, actions):
    x = torch.cat((obs, actions), dim=-1)
    return _mlp(weights, 'q1', x), _mlp(weights, 'q2', x)


class BatchedOffPolicy:
    """One homogeneous group of SAC or TD3 fits with separate sampling streams."""

    obs_shape = (12, 2)
    metrics = ('critic_loss', 'actor_loss', 'target_q', 'q1', 'q2', 'alpha', 'alpha_loss', 'entropy')

    def __init__(self, configs, *, cuda_graphs=False, native_rng=False):
        self.rows = tuple(configs)
        if not self.rows or self.rows[0].algorithm not in ('sac', 'td3'):
            raise ValueError('Expected SAC or TD3 configurations')
        first = self.rows[0]
        self.algorithm = first.algorithm
        self.sac = self.algorithm == 'sac'
        common = ('algorithm', 'n_envs', 'hidden', 'device', 'lr', 'replay_capacity',
                  'replay_batch_size', 'learning_starts', 'utd_numerator', 'utd_denominator')
        if not self.sac:
            common += ('actor_delay',)
        if any(getattr(c, k) != getattr(first, k) for c in self.rows for k in common):
            raise ValueError(f'Group replay learners with matching {common}')
        self.device = torch.device(first.device)
        if cuda_graphs and self.device.type != 'cuda':
            raise ValueError('CUDA graphs require CUDA')
        self.memory_plan = check_batch_memory(self.rows, cuda_graphs=cuda_graphs)
        self.cuda_graphs = cuda_graphs
        self.k, self.n = len(self.rows), first.n_envs
        self.batch_size = first.replay_batch_size
        self.delay = 1 if self.sac else first.actor_delay
        self.updates = self.interactions = self.credit = 0
        self.native_rng = native_rng
        self.pending = {}
        self.draw_shapes = dict(warmup=(self.n, 1), action=(self.n, 1),
                                optimizer=(2 if self.sac else 1, self.batch_size, 1))
        models, self.rollout_rng, self.update_rng = [], [], []
        with torch.random.fork_rng(devices=[]):
            for cfg in self.rows:
                torch.default_generator.manual_seed(cfg.seed)
                # Native agent constructors initialize all random weights on CPU.
                models.append(_make_agent(replace(cfg, device='cpu'), self.obs_shape))
                rng = torch.Generator(device=self.device)
                if native_rng and self.device.type == 'cpu':
                    rng.set_state(torch.get_rng_state())
                else:
                    rng.manual_seed(cfg.seed if native_rng else cfg.seed + 104729)
                self.rollout_rng.append(rng)
                if not native_rng:
                    self.update_rng.append(torch.Generator(device=self.device).manual_seed(cfg.seed + 15485863))
        self.config = dict(algorithm=self.algorithm, rows=[m.config for m in models],
                           seeds=[c.seed for c in self.rows], n_envs=self.n, batch_size=self.batch_size,
                           rng='native-draw-order-v1' if native_rng else 'blocked-offpolicy-v1')
        self.params = {}
        for name in ('actor', 'critic', 'critic_target') + (() if self.sac else ('actor_target',)):
            states = [getattr(m, name).state_dict() for m in models]
            self.params[name] = {
                k: torch.stack([s[k] for s in states]).to(self.device).requires_grad_(not name.endswith('_target'))
                for k in states[0]}
        if self.sac:
            alpha = torch.stack([m.log_alpha.detach() for m in models]).view(-1, 1, 1)
            self.params['alpha'] = {'log': alpha.to(self.device).requires_grad_()}
        self.optimizers = {}
        for name, params in self.params.items():
            if not name.endswith('_target'):
                self.optimizers[name] = torch.optim.Adam(
                    params.values(), lr=first.lr, eps=1e-8, capturable=cuda_graphs, fused=self.device.type == 'cuda')
        self.gamma = torch.tensor([c.gamma for c in self.rows], device=self.device, dtype=torch.float32)[:, None, None]
        self.tau = torch.tensor([c.tau for c in self.rows], device=self.device, dtype=torch.float32)[:, None]
        self.diagnostics = torch.empty(self.k, len(self.metrics), device=self.device, dtype=torch.float32)
        self._actor_step = GraphStep(self._both, self.device, cuda_graphs)
        self._critic_step = GraphStep(self._critic_only, self.device, cuda_graphs)
        self._inputs = None

    @property
    def actor_updates(self):
        return self.updates // self.delay

    def _draw(self, key):
        """Amortize one kernel launch per independent stream over a fixed block."""
        if key not in self.pending:
            streams = self.update_rng if key == 'optimizer' else self.rollout_rng
            draw = torch.rand if key == 'warmup' else torch.randn
            shape = (DRAW_BLOCK, *self.draw_shapes[key])
            block = torch.stack([draw(shape, device=self.device, generator=g, dtype=torch.float32)
                                 for g in streams], dim=1)
            if key == 'warmup':
                block.mul_(2).sub_(1)
            self.pending[key] = block
        block = self.pending.pop(key)
        if len(block) > 1:
            self.pending[key] = block[1:]
        return block[0]

    def action_noise(self, warm):
        """Uniform warmup may end partway through a vector step."""
        if not self.native_rng:
            if warm == self.n:
                return self._draw('warmup')
            self.pending.pop('warmup', None)
            if warm == 0:
                return self._draw('action')
        draws = []
        for g in self.rollout_rng:
            parts = []
            if warm:
                parts.append(2 * torch.rand(warm, 1, device=self.device, generator=g, dtype=torch.float32) - 1)
            if warm < self.n:
                parts.append(torch.randn(self.n - warm, 1, device=self.device, generator=g, dtype=torch.float32))
            draws.append(torch.cat(parts) if len(parts) > 1 else parts[0])
        return torch.stack(draws)

    @torch.no_grad()
    def act(self, obs, noise, warm_mask):
        output = _mlp(self.params['actor'], 'network', obs.flatten(2))
        if self.sac:
            mean, log_std = output.chunk(2, dim=-1)
            action = (mean + log_std.clamp(-5., 2.).exp() * noise).tanh()
        else:
            action = (output.tanh() + self.config['rows'][0]['exploration_noise'] * noise).clamp(-1., 1.)
        return torch.where(warm_mask, noise, action)

    def _step(self, name, losses):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        # A mean across policies would shrink each individual model's gradient.
        losses.sum().backward()
        for p in self.params[name].values():
            if p.grad.stride() != p.stride():
                p.grad = p.grad.clone(memory_format=torch.contiguous_format)
        opt.step()

    def _both(self):
        self._learn(True)

    def _critic_only(self):
        self._learn(False)

    def _learn(self, train_actor):
        obs, actions, reward, following, terminal, *eps = self._inputs
        actor, critic = self.params['actor'], self.params['critic']
        cfg = self.config['rows'][0]
        with torch.no_grad():
            if self.sac:
                log_alpha = self.params['alpha']['log']
                next_action, log_prob = _gaussian(actor, following, eps[0])
            else:
                smooth = (eps[0] * cfg['target_noise']).clamp(-cfg['noise_clip'], cfg['noise_clip'])
                mean = _mlp(self.params['actor_target'], 'network', following).tanh()
                next_action = (mean + smooth).clamp(-1., 1.)
            v1, v2 = _critics(self.params['critic_target'], following, next_action)
            value = torch.minimum(v1, v2)
            if self.sac:
                value = value - log_alpha.exp() * log_prob
            target = torch.where(terminal, reward, reward + self.gamma * value)
        q1, q2 = _critics(critic, obs, actions)
        critic_loss = (q1 - target).square().mean((1, 2)) + (q2 - target).square().mean((1, 2))
        self._step('critic', critic_loss)
        actor_loss = alpha = alpha_loss = entropy = torch.zeros_like(critic_loss)
        if train_actor:
            frozen = {k: w.detach() for k, w in critic.items()}
            if self.sac:
                policy, lp = _gaussian(actor, obs, eps[1])
                v1, v2 = _critics(frozen, obs, policy)
                actor_loss = (log_alpha.detach().exp() * lp - torch.minimum(v1, v2)).mean((1, 2))
            else:
                policy = _mlp(actor, 'network', obs).tanh()
                actor_loss = -_mlp(frozen, 'q1', torch.cat((obs, policy), dim=-1)).mean((1, 2))
            self._step('actor', actor_loss)
            if self.sac:
                entropy = -lp.detach().mean((1, 2))
                alpha_loss = -(log_alpha * (lp.detach() + cfg['target_entropy'])).mean((1, 2))
                self._step('alpha', alpha_loss)
                alpha = log_alpha.detach().exp().flatten()
            with torch.no_grad():
                for group in (('critic',) if self.sac else ('actor', 'critic')):
                    for name, w in self.params[group + '_target'].items():
                        w.lerp_(self.params[group][name], self.tau.view(self.k, *([1] * (w.ndim - 1))))
        with torch.no_grad():
            self.diagnostics.copy_(torch.stack((critic_loss, actor_loss, target.mean((1, 2)),
                                                q1.mean((1, 2)), q2.mean((1, 2)), alpha, alpha_loss, entropy), dim=1))

    def update(self, batch):
        """Update all rows. The returned device diagnostics are reused on the next call."""
        values = []
        for key in ('obs', 'actions', 'rewards', 'next_obs', 'terminated'):
            x = batch[key].detach()
            shape = self.obs_shape if key in ('obs', 'next_obs') else (1,)
            dtype = torch.bool if key == 'terminated' else torch.float32
            if (x.shape != (self.k, self.batch_size, *shape) or x.dtype != dtype
                    or x.device != self.diagnostics.device):
                raise ValueError(f'Invalid replay batch field {key}')
            values.append(x.flatten(2))
        if self.native_rng:
            for _ in range(2 if self.sac else 1):
                values.append(torch.stack([torch.randn(self.batch_size, 1, device=self.device,
                                                        dtype=torch.float32, generator=g)
                                           for g in self.rollout_rng]))
        else:
            values.extend(self._draw('optimizer').unbind(1))
        if self.cuda_graphs:
            if self._inputs is None:
                self._inputs = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in values]
            for buf, value in zip(self._inputs, values):
                buf.copy_(value)
        else:
            self._inputs = values
        if (self.updates + 1) % self.delay == 0:
            self._actor_step()
        else:
            self._critic_step()
        self.updates += 1
        return self.diagnostics

    def actor_weights(self):
        return self.params['actor']

    @torch.no_grad()
    def export(self, row):
        """Reconstruct a single ordinary agent for deterministic validation."""
        with torch.random.fork_rng(devices=[]):
            model = _make_agent(self.rows[row], self.obs_shape)
        model.actor.load_state_dict({name: w[row] for name, w in self.actor_weights().items()})
        return model

    def checkpoint_state(self):
        return dict(version=1, config=self.config, algorithm='batched-' + self.algorithm, updates=self.updates,
                    interactions=self.interactions, credit=self.credit, params=deepcopy(self.params),
                    optimizers=deepcopy({name: opt.state_dict() for name, opt in self.optimizers.items()}),
                    pending={k: v.to('cpu', copy=True) for k, v in self.pending.items()},
                    streams=[g.get_state() for g in self.rollout_rng + self.update_rng])

    @torch.no_grad()
    def load_checkpoint_state(self, state):
        if (state.get('version') != 1 or state['config'] != self.config
                or state['algorithm'] != 'batched-' + self.algorithm
                or any(type(state[k]) is not int or state[k] < 0 for k in ('updates', 'interactions', 'credit'))
                or state['params'].keys() != self.params.keys()
                or state['optimizers'].keys() != self.optimizers.keys()):
            raise ValueError('Incompatible batched off-policy checkpoint')
        streams = self.rollout_rng + self.update_rng
        if len(streams) != len(state['streams']):
            raise ValueError('Incorrect off-policy random stream count')
        for key, draws in state['pending'].items():
            if (self.native_rng or key not in self.draw_shapes or not 0 < len(draws) < DRAW_BLOCK
                    or draws.shape[1:] != (self.k, *self.draw_shapes[key]) or draws.dtype != torch.float32
                    or not torch.isfinite(draws).all()):
                raise ValueError('Invalid pending off-policy draws')
        self.pending = {k: v.to(self.device, copy=True) for k, v in state['pending'].items()}
        for raw in state['streams']:
            torch.Generator(device=self.device).set_state(raw.cpu())
        for group, params in self.params.items():
            for name, dest in params.items():
                value = state['params'][group][name]
                if value.shape != dest.shape or value.dtype != dest.dtype or not torch.isfinite(value).all():
                    raise ValueError(f'Invalid parameters for {group}.{name}')
                dest.copy_(value)
        for name, opt in self.optimizers.items():
            opt.load_state_dict(deepcopy(state['optimizers'][name]))
        for g, raw in zip(streams, state['streams']):
            g.set_state(raw.cpu())
        self.updates, self.interactions, self.credit = state['updates'], state['interactions'], state['credit']
        # Loading Adam replaces its moment storage. Never replay an old graph.
        self._actor_step = GraphStep(self._both, self.device, self.cuda_graphs)
        self._critic_step = GraphStep(self._critic_only, self.device, self.cuda_graphs)
