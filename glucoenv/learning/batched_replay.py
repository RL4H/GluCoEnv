"""Independent replay rings with a shared write position for synchronous fits."""
from __future__ import annotations

import numpy as np
import torch

from .batch_memory import DRAW_BLOCK, OBSERVATION_FLOATS, REPLAY_FLOATS


class BatchedReplay:
    """Independent replay buffers with wraparound and exact continuation.

    Every policy writes the same number of transitions per vector step.
    The middle dimension owns each row's history and is never sampled.
    """

    obs_shape = (12, 2)

    def __init__(self, capacity, seeds, device):
        self.k = len(seeds)
        if not self.k or type(capacity) is not int or capacity < 1:
            raise ValueError('Replay requires a positive capacity and at least one policy')
        self.capacity, self.device = capacity, torch.device(device)
        self.size = self.pointer = 0
        self.seeds = tuple(seeds)
        self._plan = None
        self.rng = [torch.Generator(device=device).manual_seed(seed + 7919) for seed in seeds]
        self.rows = torch.arange(self.k, device=device)[:, None]
        self.data = torch.empty(capacity, self.k, REPLAY_FLOATS, device=device, dtype=torch.float32)
        self.terminal = torch.empty(capacity, self.k, 1, device=device, dtype=torch.bool)

    @torch.no_grad()
    def add(self, obs, actions, rewards, next_obs, terminated):
        count = obs.shape[1]
        if (obs.shape != (self.k, count, *self.obs_shape) or next_obs.shape != obs.shape
                or any(t.shape != (self.k, count, 1) for t in (actions, rewards, terminated))
                or terminated.dtype != torch.bool):
            raise ValueError('Replay inputs must have shape (policies, lanes, features) and boolean terminals')
        kept = min(count, self.capacity)
        start = (self.pointer + count - kept) % self.capacity
        indices = (torch.arange(kept, device=self.device) + start) % self.capacity
        values = torch.cat((obs.flatten(2), actions, rewards, next_obs.flatten(2)), dim=2)
        self.data.index_copy_(0, indices, values[:, count-kept:].transpose(0, 1))
        self.terminal.index_copy_(0, indices, terminated[:, count-kept:].transpose(0, 1))
        self.pointer = (self.pointer + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, batch_size):
        if self.size == 0 or type(batch_size) is not int or batch_size <= 0:
            raise ValueError('Sampling requires nonempty replay and a positive batch size')
        indices = torch.stack([torch.randint(self.size, (batch_size,), generator=g, device=self.device)
                               for g in self.rng])
        return self._gather(indices)

    def sample_scheduled(self, cfg, updates):
        """Prefetch uniform indices for the known sizes at successive updates.

        Block seeds depend on the row seed and absolute update count, so the
        plan can be regenerated after a pause without saving unused indices.
        The native sampling mode uses sample() and its per-row Torch RNGs.
        """
        block, offset = divmod(updates, DRAW_BLOCK)
        key = (block, cfg.n_envs, cfg.learning_starts, cfg.utd_numerator,
               cfg.utd_denominator, cfg.replay_batch_size)
        if self._plan != key:
            # A gradient step requires both sufficient credit and a full
            # minibatch. Collection always ends on a vector-step boundary.
            sizes = []
            for u in range(block * DRAW_BLOCK + 1, (block + 1) * DRAW_BLOCK + 1):
                eligible = (u * cfg.utd_denominator + cfg.utd_numerator - 1) // cfg.utd_numerator
                required = max(cfg.learning_starts + eligible, cfg.replay_batch_size)
                lanes = (required + cfg.n_envs - 1) // cfg.n_envs * cfg.n_envs
                sizes.append(min(lanes, self.capacity))
            high = np.asarray(sizes, dtype=np.int64)[:, None]
            indices = np.stack([np.random.default_rng([block, seed + 7919]).integers(
                0, high, size=(DRAW_BLOCK, cfg.replay_batch_size), dtype=np.int64)
                for seed in self.seeds], axis=1)
            self._indices = torch.from_numpy(indices).to(self.device)
            self._sizes = sizes
            self._plan = key
        if self.size != self._sizes[offset]:
            raise ValueError('Replay size does not match the scheduled update')
        return self._gather(self._indices[offset])

    def _gather(self, indices):
        data = self.data[indices, self.rows]
        obs, actions, rewards, following = data.split([OBSERVATION_FLOATS, 1, 1, OBSERVATION_FLOATS], dim=2)
        return dict(obs=obs.unflatten(-1, self.obs_shape), actions=actions, rewards=rewards,
                    next_obs=following.unflatten(-1, self.obs_shape), terminated=self.terminal[indices, self.rows])

    def checkpoint_views(self):
        """Live views for the synchronous checkpoint writer only."""
        return dict(version=1, capacity=self.capacity, seeds=self.seeds, size=self.size, pointer=self.pointer,
                    data=self.data[:self.size], terminal=self.terminal[:self.size],
                    streams=[g.get_state() for g in self.rng])

    def state_dict(self):
        state = self.checkpoint_views()
        for key in ('data', 'terminal'):
            state[key] = state[key].to('cpu', copy=True)
        return state

    def load_state_dict(self, state):
        size, pointer = state['size'], state['pointer']
        if (state.get('version') != 1 or state['capacity'] != self.capacity or state['seeds'] != self.seeds
                or type(size) is not int or not 0 <= size <= self.capacity
                or type(pointer) is not int or not 0 <= pointer < self.capacity
                or (size < self.capacity and pointer != size) or len(state['streams']) != self.k):
            raise ValueError('Invalid batched replay checkpoint')
        for key in ('data', 'terminal'):
            target = getattr(self, key)[:size]
            if target.shape != state[key].shape or target.dtype != state[key].dtype:
                raise ValueError(f'Invalid replay field {key}')
        for raw in state['streams']:
            torch.Generator(device=self.device).set_state(raw.cpu())
        for g, raw in zip(self.rng, state['streams']):
            g.set_state(raw.cpu())
        self.data[:size].copy_(state['data'])
        self.terminal[:size].copy_(state['terminal'])
        self.size, self.pointer = size, pointer
