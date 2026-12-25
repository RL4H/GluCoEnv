"""Vectorized PPO with device-resident rollout collection."""
import csv
import time

import torch
import torch.nn as nn

from glucoenv.agent.utils.utils import scale_observations, scale_actions
from glucoenv.agent.utils.buffers import RolloutBuffer
from glucoenv.agent.ppo.models import ActorCritic


class PPO:
    def __init__(self, args, env, eval_env, device):
        self.args, self.env, self.eval_env = args, env, eval_env
        self.n_env, self.env_device, self.device = env.n_env, env.device, device
        args.update({'device': device, 'env_device': self.env_device, 'n_env': self.n_env})
        for name in ('n_step', 'feature_history', 'n_features', 'grad_clip', 'entropy_coef',
                     'eps_clip', 'target_kl', 'pi_lr', 'vf_lr', 'batch_size'):
            setattr(self, name, getattr(args, name))
        self.train_v_iters, self.train_pi_iters = args.n_vf_epochs, args.n_pi_epochs
        self.eval_interval = getattr(args, 'eval_interval', 1)
        self.eval_timesteps = getattr(args, 'eval_timesteps', 288)
        self.log_interval = getattr(args, 'log_interval', 1)
        self.reset_interval = getattr(args, 'reset_interval', 5)
        if min(self.n_step, self.batch_size, self.train_pi_iters, self.train_v_iters, self.eval_timesteps) < 1:
            raise ValueError('Rollout, minibatch, epoch and evaluation sizes must be positive')
        if min(self.eval_interval, self.log_interval, self.reset_interval) < 0:
            raise ValueError('Intervals must be nonnegative (zero disables the corresponding operation)')
        self.counter = torch.zeros(1, device=device)  # compatibility; decisions use a host integer
        self._updates = 0
        self.t_sim, self.interactions = 0.0, 0
        self.update_timings = []
        self.policy = ActorCritic(args).to(device)
        self.value_criterion = nn.MSELoss()
        self.optimizer_Actor = torch.optim.Adam(self.policy.Actor.parameters(), lr=self.pi_lr)
        self.optimizer_Critic = torch.optim.Adam(self.policy.Critic.parameters(), lr=self.vf_lr)
        self.rollout_buffer = RolloutBuffer(args)
        init_obs, self._last_episode_starts = env.reset()
        self._last_obs = self._scale(init_obs, env)
        self.training_logs = torch.zeros(10, device=device)
        # NaN explicitly identifies unrun evaluation when eval_interval=0.
        self.training_logs[6] = float('nan')
        if self.log_interval:
            self.save_log([['policy_grad', 'value_grad', 'val_loss', 'exp_var', 'true_var',
                            'pi_loss', 'epi_rew', 't_sim', 't_update', 'interactions']], '/training_logs')
        if args.verbose:
            print('Policy Network Parameters:', sum(p.numel() for p in self.policy.Actor.parameters()))
            print('Value Network Parameters:', sum(p.numel() for p in self.policy.Critic.parameters()))

    def _scale(self, observations, env):
        return scale_observations(observations, [env.sensor.min(), 0],
                                  [env.sensor.max(), self.args.action_scale])

    def save_log(self, log_name, file_name):
        with open(self.args.experiment_dir + file_name + '.csv', 'a+', newline='') as stream:
            csv.writer(stream).writerows(log_name)

    def train_pi(self, data):
        loss_log = torch.zeros((), device=self.device)
        gradient_log = torch.zeros((), device=self.device)
        count, keep_training = 0, True
        for epoch in range(self.train_pi_iters):
            for start in range(0, data['states'].shape[0], self.batch_size):
                batch = slice(start, start + self.batch_size)
                advantages = data['adv'][batch]
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-5)
                self.optimizer_Actor.zero_grad(set_to_none=True)
                logprobs, entropy = self.policy.evaluate_actor(data['states'][batch], data['act'][batch])
                log_ratio = logprobs - data['logp'][batch]
                ratios = log_ratio.exp().squeeze(-1)
                clipped = ratios.clamp(1 - self.eps_clip, 1 + self.eps_clip)
                loss = -torch.minimum(ratios * advantages, clipped * advantages).mean() - self.entropy_coef * entropy.mean()
                # KL stopping is an intentional host decision once per minibatch, not per simulation step.
                approx_kl = (log_ratio.exp() - 1 - log_ratio).mean().detach()
                if approx_kl > 1.5 * self.target_kl:
                    keep_training = False
                    break
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite PPO policy loss')
                loss.backward()
                gradient_log += torch.nn.utils.clip_grad_norm_(self.policy.Actor.parameters(), self.grad_clip)
                self.optimizer_Actor.step()
                loss_log += loss.detach()
                count += 1
            if not keep_training:
                break
        return gradient_log / max(count, 1), loss_log

    def train_vf(self, data):
        logs = torch.zeros(4, device=self.device)
        count = 0
        for _ in range(self.train_v_iters):
            for start in range(0, data['states'].shape[0], self.batch_size):
                batch = slice(start, start + self.batch_size)
                self.optimizer_Critic.zero_grad(set_to_none=True)
                values = self.policy.evaluate_critic(data['states'][batch])
                returns = data['ret'][batch]
                loss = self.value_criterion(values, returns)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite PPO value loss')
                loss.backward()
                logs[0] += torch.nn.utils.clip_grad_norm_(self.policy.Critic.parameters(), self.grad_clip)
                self.optimizer_Critic.step()
                variance = returns.var(unbiased=False)
                logs[1] += loss.detach()
                logs[2] += 1 - (returns - values.detach()).var(unbiased=False) / (variance + 1e-5)
                logs[3] += variance
                count += 1
        return tuple(logs / count)

    def train(self, data):
        started = time.perf_counter()
        self.training_logs[0], self.training_logs[5] = self.train_pi(data)
        (self.training_logs[1], self.training_logs[2], self.training_logs[3],
         self.training_logs[4]) = self.train_vf(data)
        optimized = time.perf_counter()
        update = self._updates + 1
        evaluated = bool(self.eval_interval and (update == 1 or update % self.eval_interval == 0))
        if evaluated:
            self.training_logs[6] = self.evaluate(self.eval_timesteps).to(self.device)
        evaluated_at = time.perf_counter()
        self.training_logs[7] = self.t_sim
        self.training_logs[8] = evaluated_at - started
        self.training_logs[9] = self.interactions
        logged = bool(self.log_interval and update % self.log_interval == 0)
        if logged:
            self.save_log([self.training_logs.detach().cpu().tolist()], '/training_logs')
        self.update_timings.append(dict(
            rollout_seconds=self.t_sim,
            optimization_seconds=optimized - started,
            evaluation_seconds=evaluated_at - optimized,
            logging_seconds=time.perf_counter() - evaluated_at,
            evaluated=evaluated, logged=logged,
        ))

    def decay_lr(self):
        self.entropy_coef = 0
        self.pi_lr /= 10
        self.vf_lr /= 10
        for group in self.optimizer_Actor.param_groups:
            group['lr'] = self.pi_lr
        for group in self.optimizer_Critic.param_groups:
            group['lr'] = self.vf_lr

    def learn(self, total_timesteps=800000):
        """Collect at least total_timesteps additional transitions, in complete rollouts."""
        collected, started = 0, time.perf_counter()
        while collected < total_timesteps:
            rollout_started = time.perf_counter()
            with torch.no_grad():
                for _ in range(self.n_step):
                    actions, values, logprobs = self.policy.get_action(self._last_obs)
                    physical_actions = scale_actions(actions, self.args.action_type, self.args.action_scale)
                    observations, rewards, dones, _ = self.env.step(physical_actions)
                    observations = self._scale(observations, self.env)
                    self.rollout_buffer.add(self._last_obs, actions, rewards,
                                            self._last_episode_starts, values, logprobs)
                    self._last_obs, self._last_episode_starts = observations, dones
                final_value = self.policy.get_final_value(self._last_obs)
                data = self.rollout_buffer.prepare_rollout_buffer(final_value, self._last_episode_starts)
            transitions = self.n_env * self.n_step
            collected += transitions
            self.interactions += transitions
            self.t_sim = time.perf_counter() - rollout_started
            self.train(data)
            self._updates += 1
            self.counter.add_(1)
            if self.args.verbose:
                print(f'Training {min(100., collected / total_timesteps * 100):.2f}% '
                      f'({time.perf_counter() - started:.2f}s)')
            if self.reset_interval and self._updates % self.reset_interval == 0:
                observations, self._last_episode_starts = self.env.reset()
                self._last_obs = self._scale(observations, self.env)

    @torch.no_grad()
    def evaluate(self, total_timesteps=288):
        observations, _ = self.eval_env.reset()
        self._last_obs_eval = self._scale(observations, self.eval_env)
        finished = torch.zeros(self.eval_env.n_env, 1, dtype=torch.bool, device=self.eval_env.device)
        rewards_sum = torch.zeros(self.eval_env.n_env, 1, device=self.eval_env.device)
        for _ in range(total_timesteps):
            actions, _, _ = self.policy.get_action(self._last_obs_eval)
            actions = scale_actions(actions, self.args.action_type, self.args.action_scale).to(self.eval_env.device)
            observations, rewards, dones, _ = self.eval_env.step(actions)
            self._last_obs_eval = self._scale(observations, self.eval_env)
            rewards_sum.add_(rewards * ~finished)
            finished.logical_or_(dones)
            if getattr(self.args, 'eval_early_stop', True) and finished.all():
                break
        return rewards_sum.mean()
