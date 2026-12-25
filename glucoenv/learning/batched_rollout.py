"""One vectorized GluCoEnv simulator, with contiguous lanes for each policy."""
from __future__ import annotations

import numpy as np
import torch

from glucoenv import T1DEnv
from glucoenv.env.scenario import Scenario
from glucoenv.env.sensor import CGMNoise, noise15_iter
from .batched_graph import GraphStep
from .environment_state import _PATIENT_DYNAMIC, _ROOT_DYNAMIC, _SCENARIO_DYNAMIC, _SENSOR_DYNAMIC
from .task import normalize_observation, normalized_to_insulin
from .train import _training_scenario_parameters


class _RowKnots(noise15_iter):
    """The same AR process and draw sizes as independent seeded simulators."""

    def __init__(self, params, device, n, seeds):
        super().__init__(params, device, n * len(seeds), seed=seeds[0])
        self.n = n
        # The ordinary environment snapshot already contains the first generator.
        self.extra = [torch.Generator(device=device).manual_seed(seed) for seed in seeds[1:]]

    def _draw(self):
        return torch.cat([torch.randn(self.n, device=self.device, dtype=torch.float32, generator=g)
                          for g in (self.rand_gen, *self.extra)])


class _RolloutNoise(CGMNoise):
    """Fill one fixed-address buffer outside CUDA capture, including refills."""

    def __init__(self, params, device, n, seeds, horizon, cursor):
        source = _RowKnots(params, device, n, seeds)
        super().__init__(params, device, n * len(seeds), seeds[0], source=source)
        self.cursor = cursor
        self.buffer = torch.empty(self.n_env, horizon, dtype=torch.float64, device=device)

    def prepare(self):
        draw = super().__next__
        if self.buffer.shape[1] == 1:
            self.buffer.copy_(draw())
        else:
            self.buffer.copy_(torch.cat([draw() for _ in range(self.buffer.shape[1])], dim=1))

    def __next__(self):
        return self.buffer.index_select(1, self.cursor)


def _environment(configs, cursor, window):
    first = configs[0]
    if first.solver not in ('rk4', 'rk4-fused') or first.dtype != 'float32' or first.compile:
        raise ValueError('Packed simulation requires fixed RK4, float32 and compile=False')
    fields = ('solver', 'substeps', 'dtype', 'compile', 'max_insulin', 'action_curve', 'device',
              'n_envs')
    if any(getattr(c, f) != getattr(first, f) for c in configs for f in fields):
        raise ValueError(f'Group simulator configurations by {fields}')
    names = [p for c in configs for p in list(c.patients) * (c.n_envs // len(c.patients))]
    env = T1DEnv.make(env=names, n_env=len(names), env_type='train', obs_type='past_history',
                      start_time=0, scenario=first.training_scenarios[0], seed=first.seed,
                      device=first.device, solver=first.solver, substeps=first.substeps, dtype=first.dtype)
    # Scenario draws happen at reset. GluCoEnv reuses the meal calendar across
    # days and individual physiological resets, so concatenate the seeded draws.
    params = [_training_scenario_parameters(c) for c in configs]
    rows = [Scenario(c.device, p, c.n_envs, seed=c.seed) for c, p in zip(configs, params)]
    env.scenario_params = {key: np.concatenate([p[key] for p in params]) for key in params[0]}
    env.scenario = Scenario(first.device, env.scenario_params, len(names), seed=first.seed)
    for key in _SCENARIO_DYNAMIC:
        setattr(env.scenario, key, torch.cat([getattr(row, key) for row in rows]))
    sensor = env.sensor
    noise = _RolloutNoise(sensor._params, first.device, first.n_envs, [c.seed for c in configs],
                          window, cursor)
    sensor._noise_generator = noise
    # Match reset(seed) including the initial sample at minute zero.
    noise.buffer[:, :1].copy_(CGMNoise.__next__(noise))
    env.CGM_hist[:, -1:] = sensor.measure(env.env, sample=True)
    return env


class _Simulator:
    """Synchronous lanes on the stock simulator and task.

    Save or restore checkpoints only between rollouts. Construct a new collector
    for a resume so no CUDA graph points at pre-restore environment buffers.
    """

    def __init__(self, configs, agent, window):
        self.agent = agent
        self.first = configs[0]
        if len(configs) != agent.k or [c.seed for c in configs] != agent.config['seeds']:
            raise ValueError('Policy and simulator row order mismatch')
        if self.first.n_envs != agent.n:
            raise ValueError('Policy and simulator rollout shapes differ')
        self.cursor = torch.zeros(1, dtype=torch.long, device=agent.device)
        self.env = _environment(configs, self.cursor, window)
        self.noise = self.env.sensor._noise_generator
        self._advance = GraphStep(self._step, agent.device, agent.cuda_graphs)

    def extra_rng(self):
        return [g.get_state() for g in self.noise._noise15_gen.extra]

    def restore_extra_rng(self, states):
        streams = self.noise._noise15_gen.extra
        if len(streams) != len(states):
            raise ValueError('Incomplete sensor random streams')
        for stream, state in zip(streams, states):
            stream.set_state(state.cpu())

    def _normalize(self, obs):
        sensor = self.env.sensor
        norm = normalize_observation(obs, sensor.min(), sensor.max(), self.first.max_insulin)
        return norm.view(self.agent.k, self.agent.n, *self.agent.obs_shape)

    @torch.no_grad()
    def _simulate(self, actions):
        env, agent = self.env, self.agent
        if agent.cuda_graphs:
            # T1DSimEnv.step rebinds tensors. Replay must read the preceding
            # step's values at exactly the addresses used during capture.
            groups = ((env, _ROOT_DYNAMIC), (env.env, _PATIENT_DYNAMIC), (env.sensor, _SENSOR_DYNAMIC))
            original = [(obj, name, getattr(obj, name)) for obj, names in groups for name in names]
        action = normalized_to_insulin(actions.reshape(-1, 1), self.first.max_insulin, self.first.action_curve)
        following, reward, done, _ = env.step(action)
        if agent.cuda_graphs:
            for obj, name, target in original:
                output = getattr(obj, name)
                if target is not output:
                    target.copy_(output)
                    setattr(obj, name, target)
        return self._normalize(following), reward.view(agent.k, agent.n, 1), done.view(agent.k, agent.n, 1)


class BatchedRollout(_Simulator):
    """Collect a complete on-policy PPO rollout before optimizing."""

    def __init__(self, configs, agent):
        if any(c.horizon != agent.horizon for c in configs):
            raise ValueError('Policy and simulator horizon differ')
        super().__init__(configs, agent, agent.horizon)
        self.actions = torch.empty(agent.horizon, agent.k, agent.n, 1, device=agent.device, dtype=torch.float32)
        self.frames = self.actions.new_empty((agent.horizon, agent.k, agent.n, agent.width + 6))

    @torch.no_grad()
    def _step(self):
        agent = self.agent
        sample = agent.collect(self.obs, self.actions.index_select(0, self.cursor)[0])
        following, reward, done = self._simulate(sample['actions'])
        frame = torch.cat([self.obs.flatten(2), sample['actions'], sample['raw_actions'],
                           sample['old_log_probs'], sample['values'], reward.view(agent.k, agent.n, 1),
                           done.view(agent.k, agent.n, 1)], dim=2)
        self.frames.index_copy_(0, self.cursor, frame.unsqueeze(0))
        self.cursor.add_(1)
        self.obs.copy_(following)

    @torch.no_grad()
    def collect(self):
        """Returned views are valid until the next call to collect."""
        if not hasattr(self, 'obs'):
            self.obs = self._normalize(self.env._observation())
        start = self.env._elapsed_minutes
        self.cursor.zero_()
        self.actions.copy_(self.agent.action_noise())
        self.noise.prepare()
        for _ in range(self.agent.horizon):
            self._advance()
        # The host sampling clock is always at a sensor boundary at graph
        # entry. Python assignments inside capture are not repeated on replay.
        self.env._elapsed_minutes = start + self.agent.horizon * self.env._sample_minutes
        self.env.counter.fill_(self.env._elapsed_minutes)
        obs, action, raw, logp, values, reward, done = self.frames.split([self.agent.width] + [1] * 6, dim=-1)
        final = self.agent.critic.forward(self.obs, 'head')
        return dict(obs=obs.unflatten(-1, self.agent.obs_shape), actions=action, raw_actions=raw,
                    old_log_probs=logp, rewards=reward, terminated=done.bool(), values=values,
                    next_values=torch.cat([values[1:], final.unsqueeze(0)]))


class ReplayRollout(_Simulator):
    """Collect one vector step so updates can affect the very next decision."""

    def __init__(self, configs, agent):
        super().__init__(configs, agent, 1)
        self.lanes = torch.arange(agent.n, device=agent.device).view(1, -1, 1)
        self.warm_mask = torch.empty_like(self.lanes, dtype=torch.bool)
        self.random = torch.empty(agent.k, agent.n, 1, device=agent.device, dtype=torch.float32)
        self.start = self.random.new_empty((agent.k, agent.n, *agent.obs_shape))
        self.action, self.reward = torch.empty_like(self.random), torch.empty_like(self.random)
        self.done = torch.empty_like(self.random, dtype=torch.bool)

    @torch.no_grad()
    def _step(self):
        self.start.copy_(self.obs)
        self.action.copy_(self.agent.act(self.obs, self.random, self.warm_mask))
        following, reward, done = self._simulate(self.action)
        self.reward.copy_(reward)
        self.done.copy_(done)
        self.obs.copy_(following)

    @torch.no_grad()
    def collect(self, replay):
        if not hasattr(self, 'obs'):
            self.obs = self._normalize(self.env._observation())
        a = self.agent
        warm = min(a.n, max(0, self.first.learning_starts - a.interactions))
        self.warm_mask.copy_(self.lanes < warm)
        self.random.copy_(a.action_noise(warm))
        start = self.env._elapsed_minutes
        self.noise.prepare()
        self._advance()
        self.env._elapsed_minutes = start + self.env._sample_minutes
        self.env.counter.fill_(self.env._elapsed_minutes)
        replay.add(self.start, self.action, self.reward, self.obs, self.done)
        a.interactions += a.n
        a.credit += (a.n - warm) * self.first.utd_numerator
        return self.reward, self.done
