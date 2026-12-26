"""Campaign variants sharing the production SAC objectives and replay interface."""

from copy import deepcopy

import torch
from torch import nn

from .offpolicy import GaussianActor, SACAgent, TwinCritic, _frozen
from .costs import CostCritic
from .tqc import TQCSACAgent


class _ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(hidden, dtype=torch.float32),
                                    nn.Linear(hidden, 2 * hidden, dtype=torch.float32),
                                    nn.ReLU(),
                                    nn.Linear(2 * hidden, hidden, dtype=torch.float32))

    def forward(self, values):
        return values + self.branch(values)


def _residual_network(inputs, outputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden, dtype=torch.float32),
                         _ResidualBlock(hidden), _ResidualBlock(hidden),
                         nn.LayerNorm(hidden, dtype=torch.float32),
                         nn.Linear(hidden, outputs, dtype=torch.float32))


class _ResidualActor(GaussianActor):
    def __init__(self, inputs, hidden):
        nn.Module.__init__(self)
        self.network = _residual_network(inputs, 2, hidden)


class _ResidualCritic(TwinCritic):
    def __init__(self, inputs, hidden):
        nn.Module.__init__(self)
        self.q1 = _residual_network(inputs + 1, 1, hidden)
        self.q2 = _residual_network(inputs + 1, 1, hidden)


class SimBaSACAgent(SACAgent):
    """SimBa-inspired residual actor and critic with the fixed task normalizer."""

    algorithm = 'sac-simba'
    actor_type = _ResidualActor
    critic_type = _ResidualCritic


def _batch_normalized_q(inputs, hidden):
    return nn.Sequential(nn.BatchNorm1d(inputs, eps=.001, momentum=.01, dtype=torch.float32),
                         nn.Linear(inputs, hidden, dtype=torch.float32),
                         nn.ReLU(),
                         nn.BatchNorm1d(hidden, eps=.001, momentum=.01, dtype=torch.float32),
                         nn.Linear(hidden, hidden, dtype=torch.float32),
                         nn.ReLU(),
                         nn.BatchNorm1d(hidden, eps=.001, momentum=.01, dtype=torch.float32),
                         nn.Linear(hidden, 1, dtype=torch.float32))


class _BatchNormalizedCritic(TwinCritic):
    def __init__(self, inputs, hidden):
        nn.Module.__init__(self)
        self.q1 = _batch_normalized_q(inputs + 1, hidden)
        self.q2 = _batch_normalized_q(inputs + 1, hidden)


class CrossQSACAgent(SACAgent):
    """CrossQ-inspired joint critic normalization with no target networks."""

    algorithm = 'sac-crossq'
    critic_type = _BatchNormalizedCritic
    uses_target_critic = False

    def _critic_values(self, obs, actions, rewards, next_obs, terminated):
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_obs)
        values = self.critic(torch.cat((obs, next_obs)), torch.cat((actions, next_actions)))
        (q1, next_q1), (q2, next_q2) = [value.chunk(2) for value in values]
        with torch.no_grad():
            continuation = torch.minimum(next_q1, next_q2) - self.alpha * next_log_prob
            target = torch.where(terminated, rewards, rewards + self.gamma * continuation)
        return q1, q2, target

    def _policy_values(self, obs, actions):
        # Update running statistics only with the joint replay/next-state batch.
        self.critic.eval()
        try:
            return self.critic(obs, actions)
        finally:
            self.critic.train()


COST_WEIGHT = 1.
COST = dict(cgm_min_mg_dl=39., cgm_max_mg_dl=600., onset_mg_dl=90., full_cost_mg_dl=70.,
            terminal_cost=1., hidden=64, gamma=.99, tau=.005, lr=.0003)


class _CurrentPolicy:
    def __init__(self, actor, shape):
        self.actor, self.shape = actor, shape

    def normalized_action(self, observations):
        return self.actor(observations)[0].tanh()


class CostCrossQAgent(CrossQSACAgent):
    """Add cost learning without changing the inherited reward critic update."""

    algorithm = 'sac-crossq-cgm-cost'

    def __init__(self, *args, cost_weight=COST_WEIGHT, cost=None, **kwargs):
        if cost_weight != COST_WEIGHT or cost is not None and cost != COST:
            raise ValueError('Online CrossQ uses the single registered cost specification')
        super().__init__(*args, **kwargs)
        if len(self.obs_shape) != 2 or self.obs_shape[-1] != 2:
            raise ValueError('Public CGM cost requires (history, CGM/insulin) observations')
        self.config.update(cost_weight=COST_WEIGHT, cost=COST.copy())
        # Preserve the source actor and reward critic initialization and RNG.
        with torch.random.fork_rng(devices=[]):
            policy = _CurrentPolicy(self.actor, self.obs_shape)
            self.cost_learner = CostCritic(policy, COST.copy(), self.device)

    def _policy_values(self, observations, actions):
        q1, q2 = super()._policy_values(observations, actions)
        with _frozen(self.cost_learner.critic):
            cost = torch.maximum(*self.cost_learner.critic(observations, actions))
        penalty = self.config['cost_weight'] * cost
        return q1 - penalty, q2 - penalty

    def update(self, batch):
        obs, actions, _, following, terminal = self._batch(batch)
        cost_stats = self.cost_learner.update(dict(obs=obs, actions=actions, next_obs=following, terminated=terminal))
        reward_stats = super().update(batch)
        return dict(reward_stats, **cost_stats, cost_critic_updates=self.update_count)

    def state_dict(self):
        base = super().state_dict()
        return dict(base, cost_critic=deepcopy(self.cost_learner.critic.state_dict()),
                    cost_target=deepcopy(self.cost_learner.target.state_dict()),
                    cost_optimizer=deepcopy(self.cost_learner.optimizer.state_dict()))

    def load_state_dict(self, state):
        config = state['config']
        if config.get('cost_weight') != COST_WEIGHT or config.get('cost') != COST:
            raise ValueError('Checkpoint cost specification differs from the registered objective')
        super().load_state_dict(state)
        self.cost_learner.critic.load_state_dict(state['cost_critic'], strict=True)
        self.cost_learner.target.load_state_dict(state['cost_target'], strict=True)
        self.cost_learner.optimizer.load_state_dict(deepcopy(state['cost_optimizer']))


SAC_VARIANTS = {agent.algorithm: agent for agent in
                (SACAgent, SimBaSACAgent, CrossQSACAgent, CostCrossQAgent, TQCSACAgent)}
