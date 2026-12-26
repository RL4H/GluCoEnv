"""Two-critic TQC adaptation of the existing GluCoEnv SAC agent.

Kuznetsov et al., ICML 2020, equations 11–15 and Figure 7:
https://proceedings.mlr.press/v119/kuznetsov20a.html
"""

from functools import partial


import torch
from torch import nn

from glucoenv.learning.offpolicy import SACAgent, TwinCritic, _frozen, _mlp, _soft_update


class _TwinQuantileCritic(TwinCritic):
    def __init__(self, inputs, hidden, n_quantiles):
        nn.Module.__init__(self)
        self.q1 = _mlp(inputs + 1, n_quantiles, hidden)
        self.q2 = _mlp(inputs + 1, n_quantiles, hidden)
        fractions = (torch.arange(n_quantiles, dtype=torch.float32) + .5) / n_quantiles
        self.register_buffer("quantile_fractions", fractions, persistent=False)


def _quantile_huber_loss(predictions, targets, fractions):
    """Regress each predicted atom against every retained target atom."""
    errors = targets[:, None, None, :] - predictions[..., None]
    absolute_errors = errors.abs()
    huber = torch.where(absolute_errors <= 1., .5 * errors.square(), absolute_errors - .5)
    weights = (fractions[None, None, :, None] - (errors < 0).to(errors.dtype)).abs()
    return (weights * huber).mean()


def _validate_truncation(n_quantiles, drop_per_critic):
    if type(n_quantiles) is not int or n_quantiles < 1:
        raise ValueError("n_quantiles must be a positive integer")
    if type(drop_per_critic) is not int or not 0 <= drop_per_critic < n_quantiles:
        raise ValueError("drop_per_critic must be between 0 and n_quantiles - 1")


class TQCSACAgent(SACAgent):
    """Use the SAC actor and temperature with globally truncated target atoms."""

    algorithm = "sac-tqc"

    def __init__(self, obs_shape, device="cpu", hidden=64, lr=3e-4, gamma=.99,
                 tau=.005, alpha=.2, auto_alpha=True, target_entropy=None,
                 n_quantiles=25, drop_per_critic=2):
        _validate_truncation(n_quantiles, drop_per_critic)
        self.critic_type = partial(_TwinQuantileCritic, n_quantiles=n_quantiles)
        super().__init__(obs_shape, device=device, hidden=hidden, lr=lr, gamma=gamma,
                         tau=tau, alpha=alpha, auto_alpha=auto_alpha, target_entropy=target_entropy)
        self.config.update(n_quantiles=n_quantiles, drop_per_critic=drop_per_critic)

    @torch.no_grad()
    def _target(self, rewards, next_obs, terminated):
        next_actions, log_prob, _ = self.actor.sample(next_obs)
        critic_atoms = torch.cat(self.critic_target(next_obs, next_actions), dim=-1)
        retained = critic_atoms.shape[-1] - 2 * self.config["drop_per_critic"]
        target_atoms = critic_atoms.sort(dim=-1).values[:, :retained]
        continuation = rewards + self.gamma * (target_atoms - self.alpha * log_prob)
        return torch.where(terminated, rewards, continuation)

    def _policy_value(self, obs, actions):
        # Equation 15 averages both online critics' full distributions.
        q1, q2 = self.critic(obs, actions)
        return (q1.mean(dim=-1, keepdim=True) + q2.mean(dim=-1, keepdim=True)) * .5

    def update(self, batch):
        obs, actions, rewards, next_obs, terminated = self._batch(batch)
        target = self._target(rewards, next_obs, terminated)
        q1, q2 = self.critic(obs, actions)
        critic_loss = _quantile_huber_loss(torch.stack((q1, q2), dim=1), target, self.critic.quantile_fractions)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        with _frozen(self.critic):
            policy_actions, log_prob, _ = self.actor.sample(obs)
            actor_loss = (self.alpha.detach() * log_prob - self._policy_value(obs, policy_actions)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()

        alpha_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
        _soft_update(self.critic_target, self.critic, self.tau)
        self.update_count += 1

        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(),
                    alpha_loss=alpha_loss.detach(), alpha=self.alpha.detach(),
                    q1=q1.detach().mean(), q2=q2.detach().mean(), target_q=target.mean(),
                    entropy=-log_prob.detach().mean(), update_count=self.update_count, actor_updated=True)

    def load_state_dict(self, state):
        config = state["config"]
        if config.get("n_quantiles") != self.config["n_quantiles"]:
            raise ValueError("checkpoint quantile architecture differs")
        _validate_truncation(config["n_quantiles"], config["drop_per_critic"])
        super().load_state_dict(state)
