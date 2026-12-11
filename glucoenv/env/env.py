"""Vectorized, non-differentiable glucose simulation for RL rollouts."""
import torch
import torch.nn as nn
from glucoenv.env.core import setup_sensor, setup_pump, setup_scenario, setup_envs, Action, Info
from glucoenv.env.reward import reward


class T1DSimEnv(nn.Module):
    def __init__(self, device, patients=None, sensor=None, pump=None, scenario=None, n_env=None,
                 reward_fun=None, start_time=None, seed=0, obs_type=None, **solver_options):
        super().__init__()
        self.n_env, self.device = n_env, device
        self.dtype = solver_options.get('dtype') or torch.float32
        self.patient_params, self.sensor_params, self.pump_params = patients, sensor, pump
        self.scenario_params, self.seed = scenario, seed
        self.start_time = start_time
        self.obs_type = 'current' if obs_type is None else obs_type
        if self.obs_type not in ('current', 'past_history'):
            raise ValueError('obs_type must be current or past_history')
        self.sensor = setup_sensor(name=sensor, n_env=n_env, device=device, seed=seed)
        self.env = setup_envs(device, patients, n_env, seed, **solver_options)
        self.scenario = setup_scenario(device=device, params=scenario, n_env=n_env, seed=seed)
        self.pump = setup_pump(name=pump, device=device)
        self.sample_time = self.sensor.sample_time
        self._sample_minutes = int(self.sample_time.item())  # One setup-time device read.
        if self._sample_minutes <= 0 or self._sample_minutes != self.sample_time.item():
            raise ValueError('Sensor sample time must be a positive integer number of minutes')
        self.window = int(60 / self._sample_minutes)
        self.const_ones = torch.ones(n_env, 1, device=device, dtype=self.dtype)
        self.t_init = torch.as_tensor(start_time, device=device, dtype=self.dtype).clone()
        self.t0 = self.t_init.clone()
        self.counter = torch.zeros(1, device=device, dtype=self.dtype)
        self._elapsed_minutes = 0
        self._reset_count = 0
        # Optional evaluation instrumentation. Leave unset for normal rollouts;
        # copies/transfers and trace serialization belong to the observer.
        self._minute_observer = None
        self.BG_hist = torch.zeros(n_env, self.window, device=device, dtype=self.dtype)
        self.CGM_hist = torch.full_like(self.BG_hist, 40)
        self.ins_hist = torch.zeros_like(self.BG_hist)
        self.prev_ma = torch.zeros_like(self.const_ones)
        self.MA = 20
        self.MIN_GLUCOSE, self.MAX_GLUCOSE = 40, 600
        self.reward_fun = reward if reward_fun is None else reward_fun
        self.Action, self.info = Action(n_env, device), Info(n_env, device)
        self.info.update('sample_time', self.sample_time)
        # Match native startup: sample at t=0 before holding through minutes1..4.
        initial_cgm = self.sensor.measure(self.env, sample=True)
        self.CGM_hist[:, -1:] = initial_cgm

    def t(self):
        return self.t0

    def _observation(self):
        if self.obs_type == 'current':
            return self.CGM_hist[:, -1:].clone()
        return torch.stack((self.CGM_hist, self.ins_hist), dim=2)

    @torch.no_grad()
    def reset_env(self, envs_done):
        """Reset selected instances using a boolean mask or integer indices."""
        mask = torch.as_tensor(envs_done, device=self.device)
        if mask.dtype != torch.bool:
            indices = mask.to(torch.long).flatten()
            mask = torch.zeros(self.n_env, device=self.device, dtype=torch.bool)
            mask[indices] = True
        mask = mask.reshape(self.n_env, 1)
        self.env.reset(mask.flatten())
        self.t0 = torch.where(mask, self.t_init, self.t0)
        self.BG_hist = torch.where(mask, 0, self.BG_hist)
        self.CGM_hist = torch.where(mask, 40, self.CGM_hist)
        self.ins_hist = torch.where(mask, 0, self.ins_hist)
        self.prev_ma = torch.where(mask, 0, self.prev_ma)
        self.sensor.reset_envs(mask, initial_bg=self.env.observation())
        self.CGM_hist[:, -1:] = torch.where(mask, self.sensor._last_CGM, self.CGM_hist[:, -1:])

    @torch.no_grad()
    def reset(self, seed=None):
        if seed is None:
            self._reset_count += 1
            seed = self.seed + self._reset_count
        else:
            self.seed, self._reset_count = seed, 0
        self.sensor.reset(seed=seed)
        self.scenario.reset(seed=seed)
        self.env.full_reset()
        self.t0 = self.t_init.clone()
        self.counter.zero_()
        self._elapsed_minutes = 0
        self.BG_hist.zero_()
        self.CGM_hist.fill_(40)
        self.ins_hist.zero_()
        self.prev_ma.zero_()
        self.CGM_hist[:, -1:] = self.sensor.measure(self.env, sample=True)
        return self._observation(), torch.zeros(self.n_env, 1, device=self.device, dtype=torch.bool)

    def action_space(self):
        return self.const_ones * self.pump.min(), self.const_ones * self.pump.max()

    def observation_space(self):
        if self.obs_type == 'current':
            return self.const_ones * self.sensor.min(), self.const_ones * self.sensor.max()
        shape = (self.n_env, self.window, 2)
        ones = torch.ones(shape, device=self.device, dtype=self.dtype)
        return ones * self.sensor.min(), ones * self.sensor.max()

    def mini_step(self, action):
        meal = self.scenario.get_action(self.t0)
        self.Action.set_action(ins=action, cho=meal)
        self.env.step(self.Action.get_action())
        self._elapsed_minutes += 1
        sampled = self._elapsed_minutes % self._sample_minutes == 0
        cgm = self.sensor.measure(self.env, sample=sampled)
        if self._minute_observer is not None:
            self._minute_observer({
                'elapsed_minutes': self._elapsed_minutes,
                'plasma_glucose': (self.env.states[:, 3:4] / self.env.VG).detach().clone(),
                'interstitial_glucose': self.env.observation().detach().clone(),
                'cgm': cgm.detach().clone(),
                'meal': meal.detach().clone(),
                'insulin': action.detach().clone(),
                'sampled': sampled,
            })
        return meal, action, self.env.observation(), cgm

    @torch.no_grad()
    def step(self, action):
        if not isinstance(action, torch.Tensor) or tuple(action.shape) != (self.n_env, 1):
            raise ValueError(f'action must be a tensor with shape ({self.n_env}, 1)')
        if action.device != self.env.states.device:
            raise ValueError('action and simulator must use the same device')
        action = action.detach().to(dtype=self.dtype)
        self.s_CHO = torch.zeros_like(self.const_ones)
        self.s_BG = torch.zeros_like(self.const_ones)
        self.s_CGM = torch.zeros_like(self.const_ones)
        for _ in range(self._sample_minutes):
            meal, _, bg, cgm = self.mini_step(action)
            self.s_CHO += meal
            self.s_BG += bg / self._sample_minutes
            self.s_CGM += cgm / self._sample_minutes
            self.t0 = self.t0 + 1
        self.counter.fill_(self._elapsed_minutes)
        self.BG_hist = torch.cat((self.BG_hist[:, 1:], self.s_BG), dim=1)
        self.CGM_hist = torch.cat((self.CGM_hist[:, 1:], self.s_CGM), dim=1)
        self.ins_hist = torch.cat((self.ins_hist[:, 1:], action), dim=1)
        self.s_reward = self.reward_fun(self.BG_hist)
        self.s_done = (self.s_BG < self.MIN_GLUCOSE) | (self.s_BG > self.MAX_GLUCOSE)
        terminal_observation = self._observation()
        # No nonzero(), host condition or per-patient Python loop on the hot path.
        self.reset_env(self.s_done)
        meal_announcement, time_delta = self.scenario.meal_announcement(self.t0, self.MA)
        new_meal = (self.prev_ma == 0) * meal_announcement
        self.prev_ma = meal_announcement
        for key, value in {'meal': self.s_CHO, 'meal_announcement': meal_announcement,
                           'time2meal': time_delta, 'time': self.t0, 'SBB_MA': new_meal,
                           'BG': self.s_BG, 'terminal_observation': terminal_observation,
                           '_terminal_observation': self.s_done}.items():
            self.info.update(key, value)
        # No arbitrary cohort-wide 10-day reset: individual terminal states reset
        # above. Local autonomous ODE integration is independent of absolute time.
        return self._observation(), self.s_reward, self.s_done, self.info.get()
