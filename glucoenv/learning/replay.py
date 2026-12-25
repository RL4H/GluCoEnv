"""Device-resident transition replay with exact ring-buffer checkpoints."""
from __future__ import annotations

import torch


class ReplayBuffer:
    keys = ("obs", "actions", "rewards", "next_obs", "terminated")

    def __init__(self, capacity, obs_shape, device="cpu", *, generator=None):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.obs_shape = tuple(obs_shape)
        if not self.obs_shape or any(not isinstance(n, int) or n < 1 for n in self.obs_shape):
            raise ValueError("obs_shape must contain positive integers")
        self.capacity = capacity
        self.device = torch.device(device)
        self.generator = generator
        self.size = 0
        self.pointer = 0
        self.data = {
            "obs": torch.empty((capacity, *self.obs_shape), device=self.device, dtype=torch.float32),
            "actions": torch.empty((capacity, 1), device=self.device, dtype=torch.float32),
            "rewards": torch.empty((capacity, 1), device=self.device, dtype=torch.float32),
            "next_obs": torch.empty((capacity, *self.obs_shape), device=self.device, dtype=torch.float32),
            "terminated": torch.empty((capacity, 1), device=self.device, dtype=torch.bool),
        }

    def __len__(self):
        return self.size

    @torch.no_grad()
    def add(self, obs, action, reward, next_obs, terminated):
        values = dict(obs=obs, actions=action, rewards=reward, next_obs=next_obs, terminated=terminated)
        obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        if obs.shape == self.obs_shape:
            obs = obs.unsqueeze(0)
        if tuple(obs.shape[1:]) != self.obs_shape:
            raise ValueError("obs has an incompatible observation shape")
        count = obs.shape[0]
        values["obs"] = obs
        values["next_obs"] = torch.as_tensor(next_obs, device=self.device, dtype=torch.float32)
        if values["next_obs"].shape == self.obs_shape:
            values["next_obs"] = values["next_obs"].unsqueeze(0)
        if tuple(values["next_obs"].shape) != (count, *self.obs_shape):
            raise ValueError("next_obs must match the observation batch shape")
        for key in ("actions", "rewards", "terminated"):
            value = torch.as_tensor(values[key], device=self.device,
                                    dtype=torch.bool if key == "terminated" else torch.float32)
            if value.numel() != count:
                raise ValueError(f"{key} must contain one value per transition")
            values[key] = value.reshape(count, 1)
        if count == 0:
            return
        # Oversized additions retain the newest transitions and write unique
        # indices, avoiding undefined repeated-index writes on CUDA.
        kept = min(count, self.capacity)
        start = (self.pointer + count - kept) % self.capacity
        indices = (torch.arange(kept, device=self.device) + start) % self.capacity
        for key in self.keys:
            self.data[key].index_copy_(0, indices, values[key][-kept:].detach())
        self.pointer = (self.pointer + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, batch_size):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not self.size:
            raise ValueError("cannot sample an empty replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device, generator=self.generator)
        return {key: value.index_select(0, indices) for key, value in self.data.items()}

    def checkpoint_views(self):
        """Live views for the synchronous checkpoint writer only."""
        return {
            "version": 1, "capacity": self.capacity, "obs_shape": self.obs_shape,
            "size": self.size, "pointer": self.pointer,
            "data": {key: value[:self.size] for key, value in self.data.items()},
            "generator_state": None if self.generator is None else self.generator.get_state().clone(),
        }

    def state_dict(self):
        state = self.checkpoint_views()
        state["data"] = {key: value.clone() for key, value in state["data"].items()}
        return state

    def load_state_dict(self, state):
        if state.get("version") != 1 or state["capacity"] != self.capacity or tuple(state["obs_shape"]) != self.obs_shape:
            raise ValueError("incompatible replay checkpoint")
        size, pointer = state["size"], state["pointer"]
        if not isinstance(size, int) or not isinstance(pointer, int) or not 0 <= size <= self.capacity or not 0 <= pointer < self.capacity:
            raise ValueError("invalid replay size or pointer")
        if size < self.capacity and pointer != size:
            raise ValueError("partial replay checkpoint must contain its valid prefix")
        if set(state["data"]) != set(self.keys):
            raise ValueError("incomplete replay checkpoint")
        for key, value in state["data"].items():
            if tuple(value.shape) != (size, *self.data[key].shape[1:]):
                raise ValueError(f"incompatible replay checkpoint field {key}")
        with torch.no_grad():
            for key, value in state["data"].items():
                self.data[key][:size].copy_(value)
        self.size, self.pointer = size, pointer
        if state.get("generator_state") is None:
            self.generator = None
        else:
            if self.generator is None:
                self.generator = torch.Generator(device=self.device)
            self.generator.set_state(state["generator_state"].cpu())

    checkpoint_state = state_dict
    load_checkpoint_state = load_state_dict
