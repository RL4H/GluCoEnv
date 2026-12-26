"""SAC and TD3 with device-resident networks, losses and transition batches."""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .distributions import sample_tanh_normal


def _mlp(inputs, outputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden, dtype=torch.float32), nn.ReLU(),
                         nn.Linear(hidden, hidden, dtype=torch.float32), nn.ReLU(),
                         nn.Linear(hidden, outputs, dtype=torch.float32))


class GaussianActor(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.network = _mlp(inputs, 2, hidden)

    def forward(self, obs):
        mean, log_std = self.network(obs.flatten(start_dim=1)).chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 2)

    def sample(self, obs, deterministic=False):
        mean, log_std = self(obs)
        return sample_tanh_normal(mean, log_std, deterministic=deterministic)


class DeterministicActor(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.network = _mlp(inputs, 1, hidden)

    def forward(self, obs):
        return self.network(obs.flatten(start_dim=1)).tanh()


class TwinCritic(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.q1 = _mlp(inputs + 1, 1, hidden)
        self.q2 = _mlp(inputs + 1, 1, hidden)

    def forward(self, obs, actions):
        inputs = torch.cat((obs.flatten(start_dim=1), actions), dim=-1)
        return self.q1(inputs), self.q2(inputs)

    def first(self, obs, actions):
        return self.q1(torch.cat((obs.flatten(start_dim=1), actions), dim=-1))


@torch.no_grad()
def _soft_update(target, source, tau):
    for destination, value in zip(target.parameters(), source.parameters()):
        destination.lerp_(value, tau)


@contextmanager
def _frozen(module):
    parameters = list(module.parameters())
    flags = [p.requires_grad for p in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


class _Agent:
    def _initialize(self, obs_shape, device, hidden, lr, gamma, tau):
        self.obs_shape = tuple(obs_shape)
        if not self.obs_shape or any(not isinstance(n, int) or n < 1 for n in self.obs_shape):
            raise ValueError("obs_shape must contain positive integers")
        if not isinstance(hidden, int) or hidden < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("hidden and lr must be positive")
        if not 0 <= gamma <= 1 or not 0 < tau <= 1:
            raise ValueError("gamma must be in [0,1] and tau in (0,1]")
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.update_count = 0
        self.config = dict(obs_shape=self.obs_shape, hidden=hidden, lr=lr, gamma=gamma, tau=tau)
        return math.prod(self.obs_shape)

    def _observation(self, value):
        value = torch.as_tensor(value, device=self.device, dtype=torch.float32).detach()
        if value.ndim != len(self.obs_shape) + 1 or tuple(value.shape[1:]) != self.obs_shape:
            raise ValueError("observations must have shape (batch, *obs_shape)")
        return value

    def _batch(self, batch):
        obs, next_obs = self._observation(batch["obs"]), self._observation(batch["next_obs"])
        count = obs.shape[0]
        if count < 1 or next_obs.shape[0] != count:
            raise ValueError("batch must contain matching nonempty observations")
        values = {}
        for key in ("actions", "rewards", "terminated"):
            value = torch.as_tensor(batch[key], device=self.device,
                                    dtype=torch.bool if key == "terminated" else torch.float32).detach()
            if value.numel() != count:
                raise ValueError(f"{key} must contain one value per transition")
            values[key] = value.reshape(count, 1)
        return obs, values["actions"], values["rewards"], next_obs, values["terminated"]

    def _common_state(self):
        return dict(version=1, algorithm=self.algorithm, config=self.config,
                    update_count=self.update_count, actor=self.actor.state_dict(),
                    critic=self.critic.state_dict(),
                    critic_target=None if self.critic_target is None else self.critic_target.state_dict(),
                    actor_optimizer=self.actor_optimizer.state_dict(),
                    critic_optimizer=self.critic_optimizer.state_dict())

    def _load_common(self, state):
        config = state["config"]
        if state.get("version") != 1 or state["algorithm"] != self.algorithm:
            raise ValueError("incompatible agent checkpoint")
        if tuple(config["obs_shape"]) != self.obs_shape or config["hidden"] != self.config["hidden"]:
            raise ValueError("checkpoint network architecture differs")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        if self.critic_target is not None:
            self.critic_target.load_state_dict(state["critic_target"])
        # Optimizer loading can retain same-device moment tensors from the
        # supplied dictionary; independent resumed agents must not share them.
        self.actor_optimizer.load_state_dict(copy.deepcopy(state["actor_optimizer"]))
        self.critic_optimizer.load_state_dict(copy.deepcopy(state["critic_optimizer"]))
        self.config = copy.deepcopy(config)
        self.gamma, self.tau = config["gamma"], config["tau"]
        self.update_count = int(state["update_count"])

    def checkpoint_state(self):
        return self.state_dict()

    def load_checkpoint_state(self, state):
        self.load_state_dict(state)


class SACAgent(_Agent):
    algorithm = "sac"
    actor_type = GaussianActor
    critic_type = TwinCritic
    uses_target_critic = True

    def __init__(self, obs_shape, device="cpu", hidden=64, lr=3e-4, gamma=.99,
                 tau=.005, alpha=.2, auto_alpha=True, target_entropy=None):
        inputs = self._initialize(obs_shape, device, hidden, lr, gamma, tau)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        target_entropy = -1.0 if target_entropy is None else float(target_entropy)
        if not math.isfinite(target_entropy):
            raise ValueError("target_entropy must be finite")
        self.config.update(alpha=alpha, auto_alpha=bool(auto_alpha), target_entropy=target_entropy)
        self.auto_alpha, self.target_entropy = bool(auto_alpha), target_entropy
        self.actor = self.actor_type(inputs, hidden).to(self.device)
        self.critic = self.critic_type(inputs, hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False) if self.uses_target_critic else None
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha), device=self.device, dtype=torch.float32),
                                      requires_grad=self.auto_alpha)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr) if self.auto_alpha else None

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        return self.actor.sample(self._observation(obs), deterministic=deterministic)[0]

    @torch.no_grad()
    def _target(self, rewards, next_obs, terminated):
        actions, log_prob, _ = self.actor.sample(next_obs)
        q1, q2 = self.critic_target(next_obs, actions)
        continuation = rewards + self.gamma * (torch.minimum(q1, q2) - self.alpha * log_prob)
        return torch.where(terminated, rewards, continuation)

    def _critic_values(self, obs, actions, rewards, next_obs, terminated):
        target = self._target(rewards, next_obs, terminated)
        q1, q2 = self.critic(obs, actions)
        return q1, q2, target

    def _after_critic_step(self):
        """Optional critic projection before the actor sees the updated values."""

    def _policy_values(self, obs, actions):
        return self.critic(obs, actions)

    def update(self, batch):
        obs, actions, rewards, next_obs, terminated = self._batch(batch)
        q1, q2, target = self._critic_values(obs, actions, rewards, next_obs, terminated)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self._after_critic_step()
        with _frozen(self.critic):
            policy_actions, log_prob, _ = self.actor.sample(obs)
            policy_q1, policy_q2 = self._policy_values(obs, policy_actions)
            actor_loss = (self.alpha.detach() * log_prob - torch.minimum(policy_q1, policy_q2)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        alpha_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
        if self.critic_target is not None:
            _soft_update(self.critic_target, self.critic, self.tau)
        self.update_count += 1
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                "alpha_loss": alpha_loss.detach(), "alpha": self.alpha.detach(),
                "q1": q1.detach().mean(), "q2": q2.detach().mean(),
                "target_q": target.detach().mean(), "entropy": -log_prob.detach().mean(),
                "update_count": self.update_count, "actor_updated": True}

    def state_dict(self):
        state = self._common_state()
        state.update(log_alpha=self.log_alpha.detach(),
                     alpha_optimizer=None if self.alpha_optimizer is None else self.alpha_optimizer.state_dict())
        return copy.deepcopy(state)

    def load_state_dict(self, state):
        self._load_common(state)
        self.auto_alpha = self.config["auto_alpha"]
        self.target_entropy = self.config["target_entropy"]
        self.log_alpha.requires_grad_(self.auto_alpha)
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        if self.auto_alpha:
            if self.alpha_optimizer is None:
                self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config["lr"])
            self.alpha_optimizer.load_state_dict(copy.deepcopy(state["alpha_optimizer"]))
        else:
            self.alpha_optimizer = None


class TD3Agent(_Agent):
    algorithm = "td3"

    def __init__(self, obs_shape, device="cpu", hidden=64, lr=3e-4, gamma=.99,
                 tau=.005, actor_delay=2, target_noise=.2, noise_clip=.5, exploration_noise=.1):
        inputs = self._initialize(obs_shape, device, hidden, lr, gamma, tau)
        if isinstance(actor_delay, bool) or not isinstance(actor_delay, int) or actor_delay < 1:
            raise ValueError("actor_delay must be a positive integer")
        if any(not math.isfinite(n) or n < 0 for n in (target_noise, noise_clip, exploration_noise)):
            raise ValueError("noise scales must be finite and nonnegative")
        self.actor_delay, self.target_noise = actor_delay, target_noise
        self.noise_clip, self.exploration_noise = noise_clip, exploration_noise
        self.config.update(actor_delay=actor_delay, target_noise=target_noise,
                           noise_clip=noise_clip, exploration_noise=exploration_noise)
        self.actor = DeterministicActor(inputs, hidden).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(inputs, hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        actions = self.actor(self._observation(obs))
        if not deterministic:
            actions = actions + self.exploration_noise * torch.randn_like(actions)
        return actions.clamp(-1, 1)

    @torch.no_grad()
    def _target(self, rewards, next_obs, terminated):
        actions = self.actor_target(next_obs)
        noise = (torch.randn_like(actions) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
        actions = (actions + noise).clamp(-1, 1)
        q1, q2 = self.critic_target(next_obs, actions)
        return torch.where(terminated, rewards, rewards + self.gamma * torch.minimum(q1, q2))

    def update(self, batch):
        obs, actions, rewards, next_obs, terminated = self._batch(batch)
        target = self._target(rewards, next_obs, terminated)
        q1, q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.update_count += 1
        actor_updated = self.update_count % self.actor_delay == 0
        actor_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        if actor_updated:
            with _frozen(self.critic):
                actor_loss = -self.critic.first(obs, self.actor(obs)).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            _soft_update(self.actor_target, self.actor, self.tau)
            _soft_update(self.critic_target, self.critic, self.tau)
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                "q1": q1.detach().mean(), "q2": q2.detach().mean(),
                "target_q": target.detach().mean(), "update_count": self.update_count,
                "actor_updated": actor_updated}

    def state_dict(self):
        state = self._common_state()
        state["actor_target"] = self.actor_target.state_dict()
        return copy.deepcopy(state)

    def load_state_dict(self, state):
        self._load_common(state)
        self.actor_target.load_state_dict(state["actor_target"])
        for key in ("actor_delay", "target_noise", "noise_clip", "exploration_noise"):
            setattr(self, key, self.config[key])
