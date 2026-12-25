"""Independent feedforward PPO fits in one tensor program.

Each row is an entire policy,
including its own Adam moments, KL stop decision, and random streams. The
environment axis within a row may contain one patient or a pooled cohort.
"""
from __future__ import annotations

import math

import torch

from .batched_graph import GraphStep
from .batch_memory import check_batch_memory
from .distributions import tanh_normal_log_prob
from .ppo import PPOAgent, compute_gae


class _Stack:
    """Flat parameter layout and masked, independently bias-corrected Adam."""

    def __init__(self, modules):
        self.shapes = {key: value.shape for key, value in modules[0].named_parameters()}
        self.w = torch.stack([torch.nn.utils.parameters_to_vector(m.parameters()).detach()
                              for m in modules]).requires_grad_()
        self.steps = torch.zeros((len(modules), 1), dtype=torch.int64, device=self.w.device)
        self.m, self.v = torch.zeros_like(self.w), torch.zeros_like(self.w)

    def tensors(self):
        return dict(weights=self.w, steps=self.steps, first=self.m, second=self.v)

    def weights(self):
        chunks = self.w.split([shape.numel() for shape in self.shapes.values()], dim=1)
        return {name: chunk.view(len(self.w), *shape)
                for (name, shape), chunk in zip(self.shapes.items(), chunks)}

    def forward(self, x, head):
        params = self.weights()
        x = x.reshape(len(self.w), x.shape[1], -1)
        for name in ('encoder.network.1', 'encoder.network.3', head):
            x = torch.baddbmm(params[name + '.bias'][:, None], x, params[name + '.weight'].transpose(1, 2))
            if name != head:
                x = x.tanh()
        if head == 'mean':
            return x, params['log_std'][:, None].clamp(-5., 2.).expand_as(x)
        return x

    def step(self, losses, active, lr, max_norm):
        grad, = torch.autograd.grad(losses.sum(), self.w)
        with torch.no_grad():
            norm = torch.linalg.vector_norm(grad, dim=1, keepdim=True)
            grad = grad * (max_norm / (norm + 1e-6)).clamp_max_(1.)
            self.steps.add_(active)
            count = self.steps.clamp_min(1).double()
            scale = (lr / (1. - .9 ** count)).float()
            correction = (1. - .999 ** count).sqrt().float()
            self.m.copy_(torch.where(active, torch.lerp(self.m, grad, .1), self.m))
            self.v.copy_(torch.where(active, torch.addcmul(.999 * self.v, grad, grad, value=.001), self.v))
            updated = self.w - scale * self.m / (self.v.sqrt() / correction + 1e-5)
            self.w.copy_(torch.where(active, updated, self.w))
            return norm


class BatchedPPO:
    """A batch of fresh PPOAgent MLPs with a common rollout and update shape.

    Initialize directly from a series of TrainConfig objects.
    Inputs to collect have shape (K,N,*obs_shape), rollouts use (T,K,N,...).
    Checkpoint at rollout boundaries. Exported weights use ordinary PPO keys.
    """

    algorithm = 'ppo'

    def __init__(self, configs, obs_shape=(12, 2), *, cuda_graphs=False, native_rng=False):
        configs = tuple(configs)
        if not configs:
            raise ValueError('At least one PPO configuration is required')
        first = configs[0]
        common = ('n_envs', 'horizon', 'epochs', 'minibatch_size', 'hidden', 'device')
        for cfg in configs:
            cfg.validate()
            if cfg.algorithm != 'ppo-feedforward':
                raise ValueError('BatchedPPO only implements ppo-feedforward')
            if any(getattr(cfg, key) != getattr(first, key) for key in common):
                raise ValueError(f'Group PPO fits with matching {common}')
        self.k, self.n, self.horizon = len(configs), first.n_envs, first.horizon
        self.count = self.horizon * self.n
        self.obs_shape = tuple(obs_shape)
        self.width = math.prod(obs_shape)
        self.device = torch.device(first.device)
        self.epochs = first.epochs
        self.size = min(first.minibatch_size, self.count)
        if cuda_graphs and (self.device.type != 'cuda' or self.count % self.size):
            raise ValueError('CUDA graphs require CUDA and equal-size minibatches')
        self.cuda_graphs = cuda_graphs
        self.memory_plan = check_batch_memory(configs, cuda_graphs=cuda_graphs)
        self.native_rng = native_rng
        self.rollout_rng = []
        agents = []
        # Network initialization in PPOAgent is on CPU, before device transfer.
        with torch.random.fork_rng(devices=[]):
            for cfg in configs:
                torch.default_generator.manual_seed(cfg.seed)
                agents.append(PPOAgent(self.obs_shape, device=cfg.device, encoder='mlp',
                                       hidden=cfg.hidden, lr=cfg.lr, gamma=cfg.gamma,
                                       gae_lambda=cfg.gae_lambda, clip=cfg.clip,
                                       entropy_coef=cfg.entropy_coef, value_coef=cfg.value_coef,
                                       max_grad_norm=cfg.max_grad_norm, target_kl=cfg.target_kl,
                                       epochs=cfg.epochs, minibatch_size=cfg.minibatch_size))
                generator = torch.Generator(device=self.device)
                if native_rng and self.device.type == 'cpu':
                    generator.set_state(torch.get_rng_state())
                else:
                    generator.manual_seed(cfg.seed if native_rng else cfg.seed + 104729)
                self.rollout_rng.append(generator)
        self.config = dict(rows=[a.config for a in agents], seeds=[c.seed for c in configs],
                           horizon=self.horizon, n_envs=self.n,
                           rng='native-draw-order-v1' if native_rng else 'separate-rollout-optimizer-v1')
        self.actor = _Stack([agent.actor for agent in agents])
        self.critic = _Stack([agent.critic for agent in agents])
        self.optimizer_rng = [] if native_rng else [torch.Generator().manual_seed(c.seed + 7919) for c in configs]
        self.updates = 0
        self.actor_examples = torch.zeros((self.k, 1), device=self.device, dtype=torch.long)

        def column(key, dtype=torch.float32):
            return torch.tensor([[getattr(c, key)] for c in configs], device=self.device, dtype=dtype)

        self.lr = column('lr', torch.float64)
        self.clip, self.entropy = column('clip'), column('entropy_coef')
        self.value_coef, self.target = column('value_coef'), column('target_kl')
        self.max_norm = column('max_grad_norm')
        self.gamma = column('gamma')[:, None, :].expand(-1, self.n, -1).reshape(-1, 1)
        self.gae_lambda = column('gae_lambda')[:, None, :].expand(-1, self.n, -1).reshape(-1, 1)
        self.active = torch.ones((self.k, 1), dtype=torch.bool, device=self.device)
        self.all_rows = torch.ones_like(self.active)
        self.sums = self.actor.w.new_zeros((self.k, 8))
        if cuda_graphs:
            self.batch = self.actor.w.new_empty((self.k, self.size, self.width + 4))
            self.z = self.actor.w.new_empty((self.k, self.size, 1))
            self._gae_step = GraphStep(self._compute_gae, self.device, True)
        self._train_step = GraphStep(self._minibatch, self.device, cuda_graphs)

    @property
    def interactions(self):
        return self.updates * self.count

    def actor_weights(self):
        return self.actor.weights()

    def action_noise(self):
        """Draw an entire rollout outside any graph, independently for each fit."""
        if self.native_rng:
            return torch.stack([torch.stack([self._draw(self.n, g) for _ in range(self.horizon)])
                                for g in self.rollout_rng], dim=1)
        return torch.stack([torch.randn((self.horizon, self.n, 1), device=self.device, dtype=torch.float32, generator=g)
                            for g in self.rollout_rng], dim=1)

    @torch.no_grad()
    def collect(self, obs, noise):
        if obs.shape != (self.k, self.n, *self.obs_shape) or noise.shape != (self.k, self.n, 1):
            raise ValueError('Expected per-policy observations and action noise')
        mean, log_std = self.actor.forward(obs, 'mean')
        raw = mean + log_std.exp() * noise
        return dict(actions=raw.tanh(), raw_actions=raw, old_log_probs=tanh_normal_log_prob(mean, log_std, raw),
                    values=self.critic.forward(obs, 'head'))

    def _compute_gae(self):
        # Retain the graph-owned result across replays. The recurrence is the
        # same as native PPO, with per-row discounts broadcast across lanes.
        self._gae_output = compute_gae(*self._gae_buffers, self.gamma, self.gae_lambda)

    @torch.no_grad()
    def _prepare(self, rollout):
        shape = (self.horizon, self.k, self.n)
        fields = ('obs', 'actions', 'raw_actions', 'old_log_probs', 'rewards', 'values', 'next_values',
                  'terminated', 'truncated')
        data = dict(rollout)
        if 'truncated' not in data:
            data['truncated'] = torch.zeros_like(data['terminated'])
        checks = []
        for key in fields:
            value = data[key]
            expected = (*shape, *self.obs_shape) if key == 'obs' else (*shape, 1)
            dtype = torch.bool if key in ('terminated', 'truncated') else torch.float32
            if value.shape != expected or value.dtype != dtype or value.device != self.actor.w.device:
                raise ValueError(f'Invalid {key}, expected {expected} {dtype} on {self.device}')
            if dtype != torch.bool:
                checks.append(torch.isfinite(value).all())
        if not torch.stack(checks).all():
            raise FloatingPointError('Nonfinite batched PPO rollout')
        if not torch.allclose(data['actions'], data['raw_actions'].tanh(), atol=1e-6, rtol=1e-5):
            raise ValueError('Expected normalized tanh actions')
        arrays = [data[key].reshape(self.horizon, -1, 1)
                  for key in ('rewards', 'values', 'next_values', 'terminated', 'truncated')]
        if self.cuda_graphs:
            if not hasattr(self, '_gae_buffers'):
                self._gae_buffers = [torch.empty_like(x) for x in arrays]
            for buf, values in zip(self._gae_buffers, arrays):
                buf.copy_(values)
            self._gae_step()
            adv, returns = self._gae_output
        else:
            adv, returns = compute_gae(*arrays, self.gamma, self.gae_lambda)

        def flatten(x):
            return x.reshape(*shape, -1).transpose(0, 1).reshape(self.k, self.count, -1)

        adv = flatten(adv)
        mean, std = adv.mean(1, keepdim=True), adv.std(1, unbiased=False, keepdim=True)
        return torch.cat([flatten(data['obs']), flatten(data['raw_actions']), flatten(data['old_log_probs']),
                          (adv - mean) / (std + 1e-8), flatten(returns)], dim=2)

    def _minibatch(self):
        obs, raw, old, adv, returns = self.batch.split([self.width, 1, 1, 1, 1], dim=2)
        mean, log_std = self.actor.forward(obs, 'mean')
        log_ratio = tanh_normal_log_prob(mean, log_std, raw) - old
        ratio = log_ratio.exp()
        kl = ((ratio - 1) - log_ratio).mean(1).detach()
        checked = self.active.clone()
        self.active.logical_and_(kl <= self.target)
        clip = self.clip[:, None]
        objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
        entropy = -tanh_normal_log_prob(mean, log_std, mean + log_std.exp() * self.z).mean(1)
        actor_loss = -objective.mean(1) - self.entropy * entropy
        actor_norm = self.actor.step(actor_loss, self.active, self.lr, self.max_norm)
        critic_loss = (self.critic.forward(obs, 'head') - returns).square().mean(1)
        critic_norm = self.critic.step(self.value_coef * critic_loss, self.all_rows, self.lr, self.max_norm)
        with torch.no_grad():
            actor = torch.cat([actor_loss, entropy, actor_norm], dim=1)
            self.sums.add_(torch.cat([torch.where(self.active, actor, 0.), critic_loss, critic_norm,
                                      torch.where(checked, kl, 0.), self.active, checked], dim=1))
            self.actor_examples.add_(self.active * obs.shape[1])

    def _plan(self):
        # Generate every permutation and entropy sample up front.
        # A stopped actor cannot advance or rewind another row's stream.
        permutations, noises = [], []
        for rng in self.optimizer_rng:
            permutations.append(torch.stack([torch.randperm(self.count, generator=rng)
                                             for _ in range(self.epochs)]))
            noises.append(torch.randn((self.epochs, self.count, 1), dtype=torch.float32, generator=rng))
        return (torch.stack(permutations, dim=1).to(self.device),
                torch.stack(noises, dim=1).to(self.device))

    def _draw(self, size, generator):
        return torch.randn((size, 1), device=self.device, dtype=torch.float32, generator=generator)

    def _batches(self):
        if not self.native_rng:
            indices, noises = self._plan()
            for epoch in range(self.epochs):
                yield from zip(indices[epoch].split(self.size, dim=1), noises[epoch].split(self.size, dim=1))
            return

        # Native PPO draws one permutation per epoch and entropy noise only
        # after the KL check passes. Prepare each minibatch speculatively, then
        # correct stopped rows once per epoch, avoiding a sync per minibatch.
        accepted = [0] * self.k
        for _ in range(self.epochs):
            order = torch.stack([torch.randperm(self.count, device=self.device, generator=g)
                                 for g in self.rollout_rng])
            states = [g.get_state() for g in self.rollout_rng]
            chunks = order.split(self.size, dim=1)
            for idx in chunks:
                yield idx, torch.stack([self._draw(idx.shape[1], g) for g in self.rollout_rng])
            counts = self.sums[:, 6].int().tolist()
            for i, generator in enumerate(self.rollout_rng):
                used = counts[i] - accepted[i]
                if used < len(chunks):
                    generator.set_state(states[i])
                    for chunk in chunks[:used]:
                        self._draw(chunk.shape[1], generator)
            accepted = counts

    def update(self, rollout):
        data = self._prepare(rollout)
        self.active.fill_(True)
        self.sums.zero_()
        steps = 0
        for idx, noise in self._batches():
            batch = data.gather(1, idx[..., None].expand(-1, -1, data.shape[2]))
            if self.cuda_graphs:
                self.batch.copy_(batch)
                self.z.copy_(noise)
            else:
                self.batch, self.z = batch, noise
            self._train_step()
            steps += 1
        metrics = self.sums.cpu()
        if not torch.isfinite(metrics).all():
            raise FloatingPointError('Nonfinite batched PPO update')
        self.updates += 1
        rows = []
        for loss, entropy, norm, value, vnorm, kl, accepted, checked in metrics.tolist():
            divisor = max(1, accepted)
            rows.append(dict(actor_loss=loss / divisor, entropy=entropy / divisor, actor_grad_norm=norm / divisor,
                             critic_loss=value / steps, critic_grad_norm=vnorm / steps, approx_kl=kl / checked,
                             actor_steps=int(accepted), critic_steps=steps, actor_early_stopped=accepted < steps,
                             rollout_transitions=self.count, interactions=self.updates * self.count))
        return rows

    def _state(self):
        return {**{f'{name}_{key}': tensor for name in ('actor', 'critic')
                   for key, tensor in getattr(self, name).tensors().items()}, 'actor_examples': self.actor_examples}

    def checkpoint_state(self):
        return dict(schema_version=1, algorithm='batched-ppo', config=self.config, updates=self.updates,
                    tensors={name: t.detach().clone() for name, t in self._state().items()},
                    rollout_rng=[g.get_state() for g in self.rollout_rng],
                    optimizer_rng=[g.get_state() for g in self.optimizer_rng])

    @torch.no_grad()
    def load_checkpoint_state(self, state):
        if (state.get('schema_version') != 1 or state.get('algorithm') != 'batched-ppo'
                or state['config'] != self.config or type(state['updates']) is not int or state['updates'] < 0):
            raise ValueError('Batched PPO checkpoint configuration or schema mismatch')
        current = self._state()
        if current.keys() != state['tensors'].keys():
            raise ValueError('Batched PPO checkpoint fields mismatch')
        for key, target in current.items():
            value = state['tensors'][key]
            if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
                raise ValueError(f'Invalid batched PPO state for {key}')
        streams = self.rollout_rng + self.optimizer_rng
        saved = state['rollout_rng'] + state['optimizer_rng']
        if any(len(state[key]) != len(getattr(self, key)) for key in ('rollout_rng', 'optimizer_rng')):
            raise ValueError('Batched PPO checkpoint stream count mismatch')
        for generator, raw in zip(streams, saved):
            torch.Generator(device=generator.device).set_state(raw.cpu())
        for key, target in current.items():
            target.copy_(state['tensors'][key])
        for generator, raw in zip(streams, saved):
            generator.set_state(raw.cpu())
        self.updates = state['updates']

    @torch.no_grad()
    def export(self, row):
        """Build an independent PPOAgent for standard evaluation without advancing RNG."""
        if not 0 <= row < self.k:
            raise IndexError('Unknown policy row')
        with torch.random.fork_rng(devices=[]):
            model = PPOAgent(**self.config['rows'][row])
        for name in ('actor', 'critic'):
            params = getattr(self, name).weights()
            getattr(model, name).load_state_dict({key: value[row] for key, value in params.items()})
        return model
