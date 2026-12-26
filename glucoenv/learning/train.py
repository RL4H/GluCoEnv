"""Shared real PPO/SAC/TD3 training, evaluation and full-state continuation.

Every attempt writes a new directory. Original scientific configuration and wall
budgets remain immutable across resumes; runtime pause/attempt limits do not
create a new experiment budget. CUDA requests never fall back to CPU.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

_MODULE_STARTED = time.perf_counter()

import numpy as np
import torch

from glucoenv import T1DEnv
from glucoenv.env.scenario import Scenario
from .candidates import SAC_VARIANTS
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluation import evaluate_policy, make_evaluation_bank
from .offpolicy import TD3Agent
from .ppo import PPOAgent
from .variants import variant_factory
from .batch_memory import check_batch_memory
from .provenance import canonical_hash, continuation_identity, source_identity
from .replay import ReplayBuffer
from .task import TASK_VERSION, normalize_observation, normalized_to_insulin

ALGORITHMS = ('ppo-windowed-lstm', 'ppo-feedforward', 'ppo-predictive-lstm', *SAC_VARIANTS, 'td3')


@dataclass(frozen=True)
class TrainConfig:
    algorithm: str = 'ppo-windowed-lstm'
    patients: tuple = ('adolescent#001',)
    training_scenarios: tuple = ('moderate',)
    n_envs: int = 2
    horizon: int = 8
    total_transitions: int | None = 64
    wall_seconds: float | None = None
    hard_wall_cap_seconds: float = 3600.
    seed: int = 0
    device: str = 'cpu'
    solver: str = 'dopri5'
    substeps: int = 32
    dtype: str = 'float32'
    compile: bool = False
    hidden: int = 64
    lr: float = .0003
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    entropy_coef: float = .001
    value_coef: float = .5
    max_grad_norm: float = .5
    target_kl: float = .03
    minibatch_size: int = 1024
    epochs: int = 5
    replay_capacity: int = 1000000
    learning_starts: int = 10000
    replay_batch_size: int = 256
    utd_numerator: int = 1
    utd_denominator: int = 32
    tau: float = .005
    actor_delay: int = 2
    max_insulin: float = .1
    action_curve: float = 8.
    eval_patients: tuple = ('adolescent#007',)
    test_patients: tuple = ()
    eval_scenarios: tuple = ('moderate',)
    eval_seeds: tuple = (10000,)
    eval_burnin_minutes: int = 0
    eval_score_minutes: int = 30
    eval_interval_transitions: int = 0
    eval_interval_seconds: float = 0.
    checkpoint_interval_updates: int = 1000
    checkpoint_interval_seconds: float = 300.
    checkpoint_keep_recent: int = 2
    threads: int = 1
    study_config_sha256: str | None = None
    task_version: str = TASK_VERSION
    holdout_by_protocol_seed: bool = False
    variant: dict | None = None

    def validate(self):
        if self.variant is not None:
            allowed = {'ppo-feedforward': ('spo', 'lag', 'cspo', 'residual'), 'sac-crossq': ('crossq',)}
            if not isinstance(self.variant, dict) or self.variant.get('kind') not in allowed.get(self.algorithm, ()):
                raise ValueError('Training variant does not match algorithm')
        if self.algorithm not in ALGORITHMS:
            raise ValueError('Unknown algorithm')
        if (self.total_transitions is None) == (self.wall_seconds is None):
            raise ValueError('Choose exactly one total_transitions or wall_seconds budget')
        positive = ('n_envs', 'horizon', 'substeps', 'hidden', 'minibatch_size', 'epochs', 'replay_capacity',
                    'replay_batch_size', 'utd_numerator', 'utd_denominator', 'actor_delay', 'threads',
                    'eval_score_minutes', 'checkpoint_interval_updates', 'checkpoint_keep_recent')
        if any(type(getattr(self, key)) is not int or getattr(self, key) <= 0 for key in positive):
            raise ValueError('Counts, horizons, batch sizes and thread count must be positive integers')
        if type(self.learning_starts) is not int or self.learning_starts < 0 or self.eval_burnin_minutes < 0:
            raise ValueError('Learning starts and burn-in cannot be negative')
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError('Training seed must be an integer in [0,2**32)')
        if type(self.eval_burnin_minutes) is not int or type(self.eval_interval_transitions) is not int:
            raise ValueError('Burn-in and interaction evaluation intervals must be integers')
        for values in (self.patients, self.training_scenarios, self.eval_patients, self.eval_scenarios, self.eval_seeds):
            if not values or len(values) != len(set(values)):
                raise ValueError('Subject, scenario and evaluation seed sets must be nonempty and unique')
        if type(self.holdout_by_protocol_seed) is not bool:
            raise ValueError('holdout_by_protocol_seed must be boolean')
        if self.holdout_by_protocol_seed:
            if set(self.patients) != set(self.eval_patients) or self.seed in self.eval_seeds:
                raise ValueError('Protocol-seed holdout requires the same cohort and disjoint training and validation seeds')
            if self.test_patients and set(self.test_patients) != set(self.patients):
                raise ValueError('Protocol-seed holdout requires the same test cohort')
        else:
            if set(self.patients) & set(self.eval_patients):
                raise ValueError('Training and validation patients must be disjoint')
            if set(self.test_patients) & (set(self.patients) | set(self.eval_patients)):
                raise ValueError('Final-test patients must be disjoint from training and validation')
        if self.n_envs % (len(self.patients) * len(self.training_scenarios)):
            raise ValueError('n_envs must evenly represent every training patient/scenario combination')
        if self.total_transitions is not None:
            block = self.n_envs * self.horizon if self.algorithm.startswith('ppo') else self.n_envs
            if type(self.total_transitions) is not int or self.total_transitions <= 0 or self.total_transitions % block:
                raise ValueError('Interaction targets must be positive exact full-rollout (PPO) or vector-step multiples')
        for key in ('hard_wall_cap_seconds', 'lr', 'max_insulin', 'action_curve', 'value_coef',
                    'max_grad_norm', 'target_kl'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if self.wall_seconds is not None and (not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0 or self.wall_seconds > self.hard_wall_cap_seconds):
            raise ValueError('Wall target must be positive and cannot exceed the original hard cap')
        if not all(math.isfinite(value) for value in (self.gamma, self.gae_lambda, self.clip,
                                                     self.entropy_coef, self.tau, self.eval_interval_seconds,
                                                     self.checkpoint_interval_seconds)):
            raise ValueError('Discounts, optimizer parameters and evaluation intervals must be finite')
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1 or not 0 < self.clip < 1:
            raise ValueError('Invalid discount, GAE or clipping parameters')
        if self.entropy_coef < 0 or not 0 < self.tau <= 1 or self.action_curve > 20:
            raise ValueError('Entropy must be nonnegative, tau in (0,1] and action curve in (0,20]')
        if not self.algorithm.startswith('ppo') and self.replay_capacity < self.replay_batch_size:
            raise ValueError('Replay capacity must permit the configured update minibatch')
        if self.dtype not in ('float32', 'float64') or self.solver not in ('dopri5', 'rk4', 'rk4-fused'):
            raise ValueError('Unknown precision or solver')
        if self.solver == 'rk4-fused' and (torch.device(self.device).type != 'cuda' or
                                          self.dtype != 'float32' or self.compile):
            raise ValueError('rk4-fused requires CUDA float32 with compile=False')
        if self.eval_burnin_minutes % 5 or self.eval_score_minutes % 5:
            raise ValueError('GuardianRT evaluation horizons must be exact five-minute multiples')
        if self.eval_interval_transitions < 0 or self.eval_interval_seconds < 0 or self.checkpoint_interval_seconds < 0:
            raise ValueError('Evaluation intervals cannot be negative')
        if self.task_version != TASK_VERSION:
            raise ValueError('Unsupported task semantics')
        return self

    def validation_exclusions(self):
        if self.holdout_by_protocol_seed:
            return dict(forbidden_protocol_seeds=(self.seed,))
        return dict(training_patients=self.patients, forbidden_patients=self.test_patients)


def _json(path, value, *, replace_existing=False):
    path = Path(path)
    if path.exists() and not replace_existing:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if not replace_existing and path.exists():
        temporary.unlink()
        raise FileExistsError(path)
    temporary.replace(path)


def _file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(part)
    return hasher.hexdigest()


def _number(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError('Update metrics must be scalar')
        value = value.detach().cpu().item()
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError('Nonfinite learner metric')
    return value


def _minutes(days, name):
    value = float(days) * 1440
    if not math.isfinite(value) or abs(value - round(value)) > 1e-7:
        raise ValueError(f'{name} must specify exact whole simulated minutes')
    return int(round(value))


def study_overrides(study):
    """Project only scientific fields from the authoritative selected job."""
    if study.get('schema_version') != 1 or not isinstance(study.get('job'), dict):
        raise ValueError('Unsupported study configuration')
    job, population, evaluation = study['job'], study['population'], study['evaluation']
    budget = job['budget']
    values = dict(algorithm=job['algorithm'], patients=tuple(population['training_patients']),
                  training_scenarios=tuple(population['training_scenarios']), n_envs=job['n_envs'], seed=job['seed'],
                  total_transitions=budget['target'] if budget['kind'] == 'interactions' else None,
                  wall_seconds=budget['target'] if budget['kind'] == 'wall_seconds' else None,
                  hard_wall_cap_seconds=budget['hard_wall_cap_seconds'],
                  eval_patients=tuple(population['validation_patients']),
                  test_patients=tuple(population.get('test_patients', ())),
                  eval_scenarios=tuple(population['validation_scenarios']),
                  eval_seeds=tuple(evaluation['validation_protocol_seeds']),
                  eval_burnin_minutes=_minutes(evaluation['validation_burnin_days'], 'burn-in'),
                  eval_score_minutes=_minutes(evaluation['validation_scored_days_per_replica'], 'scored horizon'),
                  eval_interval_transitions=evaluation.get('validation_schedule_interactions', 0),
                  eval_interval_seconds=evaluation.get('validation_schedule_wall_seconds', 0) if budget['kind'] == 'wall_seconds' else 0.,
                  study_config_sha256=canonical_hash(study))
    simulation = study.get('simulation', {})
    if set(simulation) - {'device', 'solver', 'substeps', 'dtype', 'compile'}:
        raise ValueError('Unknown scientific simulation override')
    values.update(simulation)
    if job['algorithm'].startswith('ppo'):
        ppo = job['ppo']
        fixed_ppo = dict(adam_epsilon=1e-5, initial_log_std=-.5, log_std_min=-5., log_std_max=2.,
                         objective_version='discounted-gae-tanh-v1', forced_global_reset_interval=0)
        for key, supported in fixed_ppo.items():
            if key in ppo and ppo[key] != supported:
                raise ValueError(f'Study PPO {key} is unsupported; this implementation fixes it to {supported!r}')
        if ppo.get('return_type', 'discount') != 'discount':
            raise ValueError('Research PPO implements discounted GAE; average-return objectives need a distinct implementation')
        if ppo.get('actor_epochs', 5) != ppo.get('critic_epochs', 5) or ppo.get('actor_hidden_size', 64) != ppo.get('critic_hidden_size', 64):
            raise ValueError('This PPO implementation requires matched actor/critic epoch counts and hidden widths')
        if ppo.get('observation_history_samples', 12) != 12:
            raise ValueError('This task currently provides 12 observation-history samples')
        values.update(horizon=job['horizon_steps'], hidden=ppo.get('actor_hidden_size', 64),
                      lr=ppo.get('policy_lr', .0003), gamma=ppo.get('gamma', .99), gae_lambda=ppo.get('gae_lambda', .95),
                      clip=ppo.get('clip_ratio', .2), entropy_coef=ppo.get('entropy_coefficient', .001),
                      value_coef=ppo.get('value_coef', .5), max_grad_norm=ppo.get('max_grad_norm', .5),
                      target_kl=ppo.get('target_kl', .03), minibatch_size=ppo.get('minibatch_size', 1024),
                      epochs=ppo.get('actor_epochs', 5))
        if ppo.get('value_lr', values['lr']) != values['lr']:
            raise ValueError('Shared research PPO currently uses the same actor/critic learning rate')
    else:
        off = job['off_policy']
        fixed_off = (dict(alpha=.2, auto_alpha=True, adam_epsilon=1e-8) if job['algorithm'] == 'sac'
                     else dict(target_noise=.2, noise_clip=.5, exploration_noise=.1, adam_epsilon=1e-8))
        for key, supported in fixed_off.items():
            if key in off and off[key] != supported:
                raise ValueError(f'Study {job["algorithm"]} {key} is unsupported; this implementation fixes it to {supported!r}')
        if job['algorithm'] == 'sac':
            if off.get('target_entropy') not in (None, -1.) or off.get('actor_update_delay', 1) != 1:
                raise ValueError('SAC currently uses target entropy -1 and one actor update per critic update')
            if any(key in off for key in ('target_noise', 'noise_clip', 'exploration_noise')):
                raise ValueError('TD3 noise parameters cannot be silently applied to SAC')
        elif any(key in off for key in ('alpha', 'auto_alpha', 'target_entropy')):
            raise ValueError('SAC entropy parameters cannot be silently applied to TD3')
        ratio = off['gradient_updates_per_new_individual_transition']
        values.update(replay_capacity=off['replay_capacity'], replay_batch_size=off['replay_batch_size'],
                      learning_starts=off['learning_starts_individual_transitions'],
                      utd_numerator=ratio['numerator'], utd_denominator=ratio['denominator'],
                      actor_delay=off.get('actor_update_delay', 2), hidden=off.get('hidden', 64),
                      lr=off.get('lr', .0003), gamma=off.get('gamma', .99), tau=off.get('tau', .005))
    task = study.get('task', job.get('task', {}))
    values['task_version'] = task.get('task_version', task.get('version', study.get('task_version', TASK_VERSION)))
    if values['task_version'] != TASK_VERSION:
        raise ValueError('Study configuration requests unsupported task semantics')
    if task:
        for source, destination in (('max_insulin_u_min', 'max_insulin'), ('max_insulin', 'max_insulin'),
                                    ('action_curve', 'action_curve'), ('curve', 'action_curve')):
            if source in task:
                values[destination] = task[source]
        if task.get('observation_history_samples', 12) != 12:
            raise ValueError('Study task observation history must match the implemented 12 samples')
        if task.get('objective_version', 'discounted-gae-tanh-v1') != 'discounted-gae-tanh-v1':
            raise ValueError('Unsupported study task objective version')
        if 'action_endpoints_u_min' in task and list(task['action_endpoints_u_min']) != [0., values.get('max_insulin', .1)]:
            raise ValueError('Study physical action endpoints must equal [0,max_insulin]')
    logging = study.get('logging', {})
    for key in ('checkpoint_interval_updates', 'checkpoint_interval_seconds', 'checkpoint_keep_recent'):
        if key in logging:
            values[key] = logging[key]
    return values


def _training_scenario_parameters(config):
    """Cycle patients first and scenarios second, preserving per-fit lane order."""
    recipes = [T1DEnv.get_scenario(name, config.n_envs) for name in config.training_scenarios]
    if len(recipes) == 1:
        return recipes[0]
    selected = [(index // len(config.patients)) % len(recipes) for index in range(config.n_envs)]
    return {key: np.stack([recipes[selected[index]][key][index] for index in range(config.n_envs)])
            for key in recipes[0]}


def _make_environment(config):
    names = list(config.patients) * (config.n_envs // len(config.patients))
    env = T1DEnv.make(env=names, n_env=config.n_envs, env_type='train', obs_type='past_history', start_time=0,
                      scenario=config.training_scenarios[0], seed=config.seed, device=config.device,
                      solver=config.solver, substeps=config.substeps, dtype=config.dtype, compile=config.compile)
    if len(config.training_scenarios) > 1:
        parameters = _training_scenario_parameters(config)
        env.scenario = Scenario(config.device, parameters, config.n_envs, seed=config.seed)
        env.scenario_params = parameters
    return env


def _make_agent(config, obs_shape):
    common = dict(obs_shape=obs_shape, device=config.device, hidden=config.hidden, lr=config.lr, gamma=config.gamma)
    if config.algorithm.startswith('ppo'):
        predictive = {'prediction_coef': .25} if config.algorithm == 'ppo-predictive-lstm' else {}
        encoder = 'mlp' if config.algorithm == 'ppo-feedforward' else 'windowed-lstm'
        factory = PPOAgent
        if config.variant:
            if config.variant['kind'] == 'residual':
                encoder = 'residual-mlp'
            else:
                factory = variant_factory(config.variant)
        return factory(**common, encoder=encoder,
                       gae_lambda=config.gae_lambda, clip=config.clip, entropy_coef=config.entropy_coef,
                       value_coef=config.value_coef, epochs=config.epochs, minibatch_size=config.minibatch_size,
                       max_grad_norm=config.max_grad_norm, target_kl=config.target_kl, **predictive)
    if config.algorithm in SAC_VARIANTS:
        factory = variant_factory(config.variant) if config.variant else SAC_VARIANTS[config.algorithm]
        return factory(**common, tau=config.tau)
    return TD3Agent(**common, tau=config.tau, actor_delay=config.actor_delay)


def _resolve_checkpoint(path):
    path = Path(path).resolve()
    if path.is_dir():
        path /= 'checkpoint.json'
    if path.suffix == '.json':
        pointer = json.loads(path.read_text())
        target = Path(pointer['path'])
        if not target.is_absolute():
            target = path.parent / target
        target = target.resolve()
        if pointer.get('sha256') and _file_hash(target) != pointer['sha256']:
            raise ValueError('Checkpoint pointer integrity mismatch')
        return target
    return path


def _resume_charged_elapsed(path, payload):
    elapsed = float(payload['budget_state']['elapsed_seconds_total'])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid checkpoint elapsed wall charge')
    if (payload['budget_state']['hard_wall_cap_seconds'] != payload['config']['hard_wall_cap_seconds']
            or payload['budget_state']['wall_target_seconds'] != payload['config']['wall_seconds']):
        raise ValueError('Checkpoint budget ledger and immutable configuration differ')
    charge_path = path.with_name(path.name + '.charge.json')
    if charge_path.exists():
        charge = json.loads(charge_path.read_text())
        if charge['checkpoint_sha256'] != payload['manifest']['sha256']:
            raise ValueError('Checkpoint wall-charge ledger does not match its payload')
        charged = float(charge['elapsed_seconds_total'])
        if not math.isfinite(charged) or charged < 0:
            raise ValueError('Invalid durable checkpoint wall charge')
        elapsed = max(elapsed, charged)
    else:
        charge = None
    origin = path.parent.parent
    result_path = origin / 'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result.get('config_sha256') != canonical_hash(payload['config']):
            raise ValueError('Origin result and checkpoint configurations differ')
        charged = float(result['elapsed_seconds_total'])
        if not math.isfinite(charged) or charged < 0:
            raise ValueError('Invalid original attempt elapsed wall charge')
        elapsed = max(elapsed, charged)
    elif charge is not None:
        # A crash without a final result has an unknown uncheckpointed tail.
        # Conservatively charge elapsed real time since its last durable ledger.
        elapsed += max(0., (time.time_ns() - int(charge['saved_wall_time_ns'])) / 1e9)
    else:
        raise ValueError('Cannot safely resume without a durable original wall-charge ledger')
    return elapsed, origin


def run_training(config, output, *, resume=None, attempt_wall_cap_seconds=None,
                 stop_after_transitions=None, study_config_path=None, _started=None):
    """Run a new attempt; paused attempts retain pending rollout/gradient debt."""
    if isinstance(config, dict):
        config = TrainConfig(**config)
    study = None
    if study_config_path is not None:
        study = json.loads(Path(study_config_path).read_text())
        config = replace(config, **study_overrides(study))
    config.validate()
    if attempt_wall_cap_seconds is not None and (not math.isfinite(attempt_wall_cap_seconds) or attempt_wall_cap_seconds <= 0):
        raise ValueError('Attempt wall cap must be positive and finite')
    if stop_after_transitions is not None and (type(stop_after_transitions) is not int or stop_after_transitions <= 0 or stop_after_transitions % config.n_envs):
        raise ValueError('Pause threshold must be a positive exact vector-step multiple')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter() if _started is None else _started
    config_data = json.loads(json.dumps(asdict(config), allow_nan=False))
    config_hash = canonical_hash(config_data)
    identity = source_identity()
    continuation = continuation_identity(identity)
    origin, prior_elapsed = None, 0.
    agent = env = replay = None
    latest_checkpoint = None
    collection_started = None
    signal_reason = None
    safe = True
    resume_verified = resume is None
    state = None
    previous_handlers = {}
    owned_checkpoints = []
    events_path = output / 'events.jsonl'
    events = events_path.open('x')

    def elapsed():
        return prior_elapsed + time.perf_counter() - started

    def remaining_deadline():
        original = started + config.hard_wall_cap_seconds - prior_elapsed
        if config.wall_seconds is not None:
            original = min(original, started + config.wall_seconds - prior_elapsed)
        if attempt_wall_cap_seconds is not None:
            original = min(original, started + attempt_wall_cap_seconds)
        return original

    def synchronize():
        if torch.device(config.device).type == 'cuda':
            torch.cuda.synchronize(config.device)

    def event(event_type, **values):
        began = time.perf_counter()
        payload = {'type': event_type, 'elapsed_seconds_total': elapsed(), **values}
        events.write(json.dumps(payload, sort_keys=True, allow_nan=False) + '\n')
        events.flush()
        if state is not None:
            state['phase_seconds']['serialization'] += time.perf_counter() - began

    def flush_collection():
        nonlocal collection_started
        if collection_started is not None:
            synchronize()
            state['phase_seconds']['collection'] += time.perf_counter() - collection_started
            collection_started = None

    def prune_checkpoints():
        # This list contains only paths created by THIS attempt. Parent attempts
        # are immutable lineage and are never candidates for deletion here.
        existing = [item for item in owned_checkpoints if Path(item['path']).exists()]
        keep = {item['path'] for item in existing[-config.checkpoint_keep_recent:]}
        if state['best_validation_checkpoint']:
            keep.add(state['best_validation_checkpoint'])
        # A retained predecessor may refer to an earlier validation winner.
        # Keep that selection dependency too, so every retained continuation
        # still has a usable secondary policy artifact. Bests self-reference.
        lookup = {item['path']: item for item in existing}
        while True:
            dependencies = {lookup[path]['best_validation_dependency'] for path in keep if path in lookup
                            and lookup[path].get('best_validation_dependency') is not None}
            expanded = keep | dependencies
            if expanded == keep:
                break
            keep = expanded
        directory = (output / 'checkpoints').resolve()
        for item in existing:
            if item['path'] in keep:
                continue
            path = Path(item['path'])
            manifest_path = Path(item['manifest_path'])
            charge_path = path.with_name(path.name + '.charge.json')
            try:
                if any(candidate.is_symlink() or candidate.resolve().parent != directory for candidate in (path, manifest_path, charge_path)):
                    raise ValueError('Checkpoint retention cannot remove symlinks or paths outside this attempt')
                manifest = json.loads(manifest_path.read_text())
                charge = json.loads(charge_path.read_text())
                if (_file_hash(path) != item['sha256'] or manifest['sha256'] != item['sha256']
                        or charge['checkpoint_sha256'] != item['sha256'] or manifest['config_sha256'] != config_hash):
                    raise ValueError('Checkpoint retention integrity mismatch')
            except (OSError, ValueError, KeyError) as error:
                event('checkpoint_retention_preserved', path=str(path), sha256=item['sha256'], reason=str(error))
                continue
            for candidate in (path, manifest_path, charge_path):
                candidate.unlink()
            event('checkpoint_pruned', path=str(path), sha256=item['sha256'],
                  reason='prespecified per-attempt latest-full-checkpoints, validation-best and retained-checkpoint dependency retention')

    def checkpoint_payload(reason, *, select_best=False):
        nonlocal latest_checkpoint
        flush_collection()
        synchronize()
        checkpoint_started = time.perf_counter()
        state['checkpoint_sequence'] += 1
        state['last_checkpoint_updates'] = state['updates']
        state['next_checkpoint_elapsed'] = elapsed() + config.checkpoint_interval_seconds
        name = f"checkpoint-step-{state['interactions']:012d}-update-{state['updates']:08d}-{state['checkpoint_sequence']:04d}.pt"
        path = output / 'checkpoints' / name
        if select_best:
            state['best_validation_checkpoint'] = str(path)
        info = save_checkpoint(path, agent=agent, env=env, replay=replay,
                               runner_state=state, config=config_data, source_identity=continuation,
                               budget_state=dict(elapsed_seconds_total=elapsed(),
                                                 hard_wall_cap_seconds=config.hard_wall_cap_seconds,
                                                 wall_target_seconds=config.wall_seconds))
        saved_manifest = json.loads(Path(info['manifest_path']).read_text())
        if _file_hash(path) != saved_manifest['sha256'] or saved_manifest['config_sha256'] != config_hash:
            raise ValueError('Newly saved checkpoint did not pass payload/manifest verification')
        state['phase_seconds']['checkpoint'] += time.perf_counter() - checkpoint_started
        charge = dict(checkpoint_sha256=info['sha256'], elapsed_seconds_total=elapsed(),
                      saved_wall_time_ns=time.time_ns(), checkpoint_seconds_total=state['phase_seconds']['checkpoint'])
        _json(path.with_name(path.name + '.charge.json'), charge)
        latest_checkpoint = dict(path=str(path), manifest_path=info['manifest_path'], sha256=info['sha256'],
                                 interactions=state['interactions'], updates=state['updates'], reason=reason,
                                 best_validation_dependency=state['best_validation_checkpoint'],
                                 elapsed_seconds_total=elapsed())
        _json(output / 'checkpoint.json', latest_checkpoint, replace_existing=True)
        if select_best:
            _json(output / 'best-validation-checkpoint.json', dict(latest_checkpoint, validation_score=state['best_validation_score'],
                                                                 selection='secondary validation only; final-budget checkpoint is primary'), replace_existing=True)
        event('checkpoint', **latest_checkpoint)
        owned_checkpoints.append(latest_checkpoint.copy())
        prune_checkpoints()
        return latest_checkpoint

    def checkpoint(reason, *, select_best=False):
        nonlocal safe
        if not resume_verified:
            raise ValueError('Cannot publish a continuation checkpoint before validating the original wall ledger')
        previous_safe = safe
        safe = False
        try:
            return checkpoint_payload(reason, select_best=select_best)
        finally:
            safe = previous_safe

    def evaluate(kind):
        if signal_reason is not None:
            # Signals received while an atomic physics/optimizer/checkpoint
            # operation was running must not launch a new, potentially long
            # validation bank after that operation safely completes.
            raise KeyboardInterrupt(signal_reason)
        flush_collection()
        state['evaluation_attempts'] += 1
        index = state['evaluation_attempts']
        state['last_evaluation_complete'] = False
        before = time.perf_counter()
        def policy(observations):
            return normalized_to_insulin(agent.act(observations, deterministic=True), config.max_insulin, config.action_curve)
        try:
            result = evaluate_policy(
                policy, bank, output / 'evaluations' / f'eval-{index:06d}',
                env_options=dict(device=config.device, solver=config.solver, substeps=config.substeps,
                                 dtype=config.dtype, compile=config.compile),
                burnin_minutes=config.eval_burnin_minutes, score_minutes=config.eval_score_minutes,
                policy_module=agent.actor, max_insulin=config.max_insulin,
                **config.validation_exclusions(),
                policy_id=f"{config.algorithm}-step{state['interactions']}-update{state['updates']}",
                policy_metadata=dict(config_sha256=config_hash, source_identity=continuation,
                                     interactions=state['interactions'], updates=state['updates']),
                deadline=remaining_deadline())
        finally:
            state['phase_seconds']['evaluation'] += time.perf_counter() - before
        if result['status'] != 'complete':
            raise RuntimeError('Evaluation bank did not complete')
        score = result['equal_patient_weighted']['interstitial_glucose']['time_fractions']['tir_70_180']
        state['evaluation_count'] += 1
        state['last_evaluation_complete'] = True
        state['last_evaluation_interactions'] = state['interactions']
        state['last_evaluation_updates'] = state['updates']
        state['last_evaluation_seconds'] = time.perf_counter() - before
        state['last_evaluation_path'] = str(output / 'evaluations' / f'eval-{index:06d}' / 'metrics.json')
        best = state['best_validation_score'] is None or score > state['best_validation_score']
        if best:
            state['best_validation_score'] = score
        if config.eval_interval_transitions:
            while state['next_eval_interactions'] <= state['interactions']:
                state['next_eval_interactions'] += config.eval_interval_transitions
        if config.eval_interval_seconds:
            while state['next_eval_elapsed'] <= elapsed():
                state['next_eval_elapsed'] += config.eval_interval_seconds
        event('evaluation', kind=kind, interactions=state['interactions'], updates=state['updates'],
              metrics=state['last_evaluation_path'], tir_interstitial=score, selected_best_validation=best)
        if best:
            checkpoint('best-validation', select_best=True)

    def budget_stop():
        now = time.perf_counter()
        if signal_reason is not None:
            return signal_reason
        if attempt_wall_cap_seconds is not None and now - started >= attempt_wall_cap_seconds:
            return 'attempt_wall_cap'
        if elapsed() >= config.hard_wall_cap_seconds:
            return 'original_hard_wall_cap'
        if config.wall_seconds is not None and elapsed() >= config.wall_seconds:
            return 'wall_budget_expired_before_finalization'
        return None

    def pause_requested():
        return (stop_after_transitions is not None and state['interactions'] >= stop_after_transitions
                and not (config.total_transitions is not None and state['interactions'] >= config.total_transitions))

    def maybe_checkpoint():
        if (state['updates'] - state['last_checkpoint_updates'] >= config.checkpoint_interval_updates
                or config.checkpoint_interval_seconds and elapsed() >= state['next_checkpoint_elapsed']):
            checkpoint('periodic')

    def training_diagnostics():
        # One device-to-host transfer at a logging/update boundary, never a
        # per-environment or per-simulation-step scalar synchronization.
        values = torch.stack((state['cumulative_reward'], state['completed_episode_return_sum'],
                              state['completed_episode_count'].to(torch.float64))).detach().cpu().tolist()
        count = int(values[2])
        return dict(transition_reward_mean=values[0] / max(1, state['interactions']),
                    cumulative_reward=values[0], completed_episode_count=count,
                    completed_episode_return_sum=values[1],
                    completed_episode_return_mean=values[1] / count if count else None,
                    scope='cumulative actual training transitions and completed physiological episodes; evaluation is separate')

    def update_agent(batch, *, ppo=False):
        nonlocal safe
        flush_collection()
        safe = False
        began = time.perf_counter()
        metrics = {key: _number(value) for key, value in agent.update(batch).items()}
        if ppo:
            # Log public-sensor and reset counts for paired constraint budgets.
            # Use the actual sensor bounds, not normalize_observation's defaults.
            low = env.sensor.min()
            threshold = 2 * (54. - low) / (env.sensor.max() - low) - 1
            metrics['observed_cgm54_count'] = int((batch['obs'][..., -1, 0] < threshold).sum().item())
            metrics['reset_count'] = int(batch['terminated'].sum().item())
        synchronize()
        state['phase_seconds']['optimization'] += time.perf_counter() - began
        state['updates'] += 1
        if ppo:
            state['actor_updates'] += metrics['actor_steps']
            state['critic_updates'] += metrics['critic_steps']
            state['actor_optimizer_examples'] = metrics['actor_optimizer_examples']
            state['critic_optimizer_examples'] = metrics['critic_optimizer_examples']
        else:
            state['critic_updates'] += 1
            state['critic_optimizer_examples'] += config.replay_batch_size
            if metrics.get('actor_updated', True):
                state['actor_updates'] += 1
                state['actor_optimizer_examples'] += config.replay_batch_size
        safe = True
        event('update', interactions=state['interactions'], updates=state['updates'], metrics=metrics,
              phase_seconds=state['phase_seconds'].copy(), actor_updates=state['actor_updates'],
              critic_updates=state['critic_updates'], training=training_diagnostics())

    def handle_signal(signum, frame):
        nonlocal signal_reason
        signal_reason = 'signal_' + signal.Signals(signum).name
        if safe:
            # Evaluation has isolated RNG/mode restoration and does not mutate
            # training state. Interrupt it promptly; finish only genuinely
            # atomic physics/optimizer/checkpoint operations before stopping.
            raise KeyboardInterrupt(signal_reason)

    try:
        import threading
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, handle_signal)
        device = torch.device(config.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; CPU fallback is forbidden')
        if device.type == 'cuda' and config.algorithm in ('sac', 'td3', 'ppo-feedforward'):
            check_batch_memory([config])
        torch.set_num_threads(config.threads)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        env = _make_environment(config)
        observations, _ = env.reset(seed=config.seed)
        obs_shape = tuple(observations.shape[1:])
        agent = _make_agent(config, obs_shape)
        if not config.algorithm.startswith('ppo'):
            generator = torch.Generator(device=device).manual_seed(config.seed + 7919)
            replay = ReplayBuffer(config.replay_capacity, obs_shape, device=device, generator=generator)
        normalize = lambda value: normalize_observation(value, cgm_min=env.sensor.min(), cgm_max=env.sensor.max(), max_insulin=config.max_insulin)
        bank = make_evaluation_bank('validation', config.eval_patients, config.eval_scenarios, config.eval_seeds)
        pending = {key: [] for key in ('obs', 'actions', 'raw_actions', 'old_log_probs', 'values',
                                        'rewards', 'terminated', 'next_values')}
        if config.algorithm == 'ppo-predictive-lstm':
            pending['next_cgm'] = []
        if getattr(agent, 'needs_next_observation', False):
            pending['next_obs'] = []
        state = dict(
            interactions=0, updates=0, actor_updates=0, critic_updates=0,
            actor_optimizer_examples=0, critic_optimizer_examples=0, utd_credit=0,
            obs=normalize(observations), pending=pending,
            checkpoint_sequence=0, last_checkpoint_updates=0, next_checkpoint_elapsed=config.checkpoint_interval_seconds,
            evaluation_count=0, evaluation_attempts=0, initial_evaluation_done=False,
            last_evaluation_complete=False, last_evaluation_interactions=-1, last_evaluation_updates=-1,
            last_evaluation_seconds=0., last_evaluation_path=None,
            next_eval_interactions=config.eval_interval_transitions, next_eval_elapsed=config.eval_interval_seconds,
            best_validation_score=None, best_validation_checkpoint=None,
            initial_actor=torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().clone(),
            initial_critic=torch.nn.utils.parameters_to_vector(agent.critic.parameters()).detach().clone(),
            episode_return=torch.zeros(config.n_envs, 1, dtype=torch.float32, device=device),
            completed_episode_return_sum=torch.zeros((), dtype=torch.float32, device=device),
            completed_episode_count=torch.zeros((), dtype=torch.int64, device=device),
            cumulative_reward=torch.zeros((), dtype=torch.float32, device=device),
            phase_seconds=dict(collection=0., optimization=0., evaluation=0., serialization=0., checkpoint=0.))
        lineage = None
        if resume is not None:
            path = _resolve_checkpoint(resume)
            safe = False
            restored = load_checkpoint(path, agent=agent, env=env, replay=replay,
                                       expected_config=config_data, expected_source=continuation)
            prior_elapsed, origin = _resume_charged_elapsed(path, restored)
            state = restored['runner_state']
            lineage = dict(parent_run=str(origin), parent_checkpoint=str(path),
                           parent_checkpoint_sha256=restored['manifest']['sha256'],
                           parent_events_sha256=_file_hash(origin / 'events.jsonl') if (origin / 'events.jsonl').exists() else None,
                           charged_prior_elapsed_seconds=prior_elapsed)
            charge_path = path.with_name(path.name + '.charge.json')
            if charge_path.exists():
                state['phase_seconds']['checkpoint'] = max(state['phase_seconds']['checkpoint'], json.loads(charge_path.read_text())['checkpoint_seconds_total'])
            resume_verified = True
            safe = True
        _json(output / 'config.json', config_data)
        _json(output / 'validation-bank.json', bank)
        if study is not None:
            _json(output / 'study-config.json', study)
        _json(output / 'run-manifest.json', dict(schema_version=1, config=config_data, config_sha256=config_hash,
                                                source_identity=identity, continuation_identity=continuation,
                                                study_config_sha256=config.study_config_sha256, lineage=lineage,
                                                runtime_controls=dict(attempt_wall_cap_seconds=attempt_wall_cap_seconds,
                                                                      stop_after_transitions=stop_after_transitions),
                                                primary_checkpoint_selection='final-budget; validation-best is secondary',
                                                phase_timing='Collection/update wall measurements synchronize CUDA at phase boundaries; inclusive elapsed time also includes imports/init/evaluation/I/O.'))
        event('start' if resume is None else 'resume', lineage=lineage, interactions=state['interactions'])
        checkpoint('attempt-start')
        if not state['initial_evaluation_done']:
            evaluate('initial')
            state['initial_evaluation_done'] = True
        reason, target_reached = None, False
        while True:
            reason = budget_stop()
            if reason:
                break
            if pause_requested():
                reason = 'stop_after_transitions'
                break
            # Resume pending full PPO rollouts or off-policy gradient credit
            # BEFORE sampling another action, preserving the stochastic order.
            if config.algorithm.startswith('ppo'):
                if len(state['pending']['obs']) == config.horizon:
                    update_agent({key: torch.stack(values) for key, values in state['pending'].items()}, ppo=True)
                    state['pending'] = {key: [] for key in state['pending']}
                    maybe_checkpoint()
            else:
                while state['utd_credit'] >= config.utd_denominator and len(replay) >= config.replay_batch_size:
                    reason = budget_stop()
                    if reason:
                        break
                    update_agent(replay.sample(config.replay_batch_size))
                    state['utd_credit'] -= config.utd_denominator
                    maybe_checkpoint()
                if reason:
                    break
            if config.total_transitions is not None and state['interactions'] == config.total_transitions:
                target_reached, reason = True, 'interaction_target_reached'
                break
            maybe_checkpoint()
            if ((config.eval_interval_transitions and state['interactions'] >= state['next_eval_interactions'])
                    or (config.eval_interval_seconds and elapsed() >= state['next_eval_elapsed'])):
                evaluate('interval')
            reserve = max(.02, state['last_evaluation_seconds'] * 1.5 + .02)
            if config.wall_seconds is not None and state['updates'] > 0 and elapsed() >= config.wall_seconds - reserve:
                target_reached, reason = True, 'wall_training_boundary_reserved_for_final_evaluation'
                break
            if collection_started is None:
                synchronize()
                collection_started = time.perf_counter()
            safe = False
            with torch.no_grad():
                obs = state['obs']
                if config.algorithm.startswith('ppo'):
                    sample = agent.collect(obs)
                    action = sample['action']
                else:
                    warmup_count = min(config.n_envs, max(0, config.learning_starts - state['interactions']))
                    parts = []
                    if warmup_count:
                        parts.append(2 * torch.rand(warmup_count, 1, device=device) - 1)
                    if warmup_count < config.n_envs:
                        parts.append(agent.act(obs[warmup_count:]))
                    action = torch.cat(parts, dim=0)
                physical = normalized_to_insulin(action, config.max_insulin, config.action_curve)
                following, rewards, terminated, _ = env.step(physical)
                following = normalize(following)
                state['episode_return'].add_(rewards)
                state['completed_episode_return_sum'].add_((state['episode_return'] * terminated).sum())
                state['completed_episode_count'].add_(terminated.sum())
                state['cumulative_reward'].add_(rewards.sum())
                state['episode_return'].masked_fill_(terminated, 0)
                if config.algorithm.startswith('ppo'):
                    values = dict(obs=obs, actions=action, raw_actions=sample['raw_action'],
                                  old_log_probs=sample['log_prob'], values=sample['value'],
                                  rewards=rewards, terminated=terminated, next_values=agent.value(following))
                    if config.algorithm == 'ppo-predictive-lstm':
                        values['next_cgm'] = following[:, -1, 0:1]
                    if 'next_obs' in state['pending']:
                        values['next_obs'] = following
                    for key, value in values.items():
                        state['pending'][key].append(value.detach().clone())
                else:
                    replay.add(obs, action, rewards, following, terminated)
                    before = state['interactions']
                    after = before + config.n_envs
                    eligible = max(0, after - config.learning_starts) - max(0, before - config.learning_starts)
                    state['utd_credit'] += eligible * config.utd_numerator
                state['obs'] = following
                state['interactions'] += config.n_envs
            safe = True
        flush_collection()
        changed_actor = not torch.equal(torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach(), state['initial_actor'])
        changed_critic = not torch.equal(torch.nn.utils.parameters_to_vector(agent.critic.parameters()).detach(), state['initial_critic'])
        finite = all(torch.isfinite(parameter).all().item() for module in (agent.actor, agent.critic) for parameter in module.parameters())
        if not finite:
            raise FloatingPointError('Trained network parameters are nonfinite')
        learned = state['updates'] > 0 and state['actor_updates'] > 0 and state['critic_updates'] > 0 and changed_actor and changed_critic
        if target_reached and not learned:
            target_reached, reason = False, 'no_complete_actor_and_critic_learning_update'
        if target_reached:
            if not (state['last_evaluation_complete'] and state['last_evaluation_interactions'] == state['interactions'] and state['last_evaluation_updates'] == state['updates']):
                evaluate('final')
        checkpoint('final' if target_reached else 'paused')
        if target_reached and elapsed() > min(config.hard_wall_cap_seconds, config.wall_seconds or math.inf):
            target_reached, reason = False, 'inclusive_original_wall_budget_exceeded_during_finalization'
        status = 'completed' if target_reached and state['last_evaluation_complete'] else 'incomplete'
        result = dict(schema_version=1, status=status, algorithm=config.algorithm,
                      completion=dict(target_reached=target_reached, reason=reason,
                                      wall_protocol='inclusive-cap-reserved-finalization-v1' if config.wall_seconds is not None else None,
                                      used_seconds=elapsed(), unused_seconds=max(0., config.wall_seconds - elapsed()) if config.wall_seconds is not None else None),
                      interactions=state['interactions'], updates=state['updates'],
                      actor_updates=state['actor_updates'], critic_updates=state['critic_updates'],
                      actor_optimizer_examples=state['actor_optimizer_examples'], critic_optimizer_examples=state['critic_optimizer_examples'],
                      evaluation_count=state['evaluation_count'], evaluation_attempts=state['evaluation_attempts'],
                      training=training_diagnostics(),
                      checkpoint=latest_checkpoint, best_validation_checkpoint=state['best_validation_checkpoint'],
                      final_evaluation=state['last_evaluation_path'] if target_reached else None,
                      weights_finite=finite, actor_weights_changed=changed_actor, critic_weights_changed=changed_critic,
                      checkpoint_retention=dict(scope='current attempt only; parent attempt lineage is preserved',
                                                keep_recent=config.checkpoint_keep_recent, keep_validation_best=True,
                                                keep_retained_best_dependencies=True,
                                                max_full_checkpoints_per_attempt=2 * config.checkpoint_keep_recent + 1,
                                                interval_updates=config.checkpoint_interval_updates,
                                                interval_seconds=config.checkpoint_interval_seconds),
                      pending_ppo_steps=len(state['pending']['obs']), utd_credit=state['utd_credit'],
                      phase_seconds=state['phase_seconds'], config=config_data, config_sha256=config_hash,
                      source_identity=identity, study_config_sha256=config.study_config_sha256,
                      lineage=lineage, elapsed_seconds_total=elapsed(), elapsed_total_seconds=elapsed())
        event('finish', status=status, reason=reason, interactions=state['interactions'], updates=state['updates'])
        result['events_sha256'] = _file_hash(events_path)
        _json(output / 'result.json', result)
        return result
    except BaseException as error:
        interrupted = isinstance(error, (TimeoutError, KeyboardInterrupt))
        if safe and resume_verified and state is not None and agent is not None and env is not None:
            try:
                checkpoint('interrupted' if interrupted else 'failure-boundary')
            except BaseException:
                pass
        result = dict(schema_version=1, status='incomplete' if interrupted else 'failed',
                      completion=dict(target_reached=False, reason=type(error).__name__),
                      error_type=type(error).__name__, error=str(error), config=config_data,
                      config_sha256=config_hash, source_identity=identity, study_config_sha256=config.study_config_sha256,
                      interactions=state['interactions'] if state else 0, updates=state['updates'] if state else 0,
                      actor_updates=state['actor_updates'] if state else 0, critic_updates=state['critic_updates'] if state else 0,
                      evaluation_count=state['evaluation_count'] if state else 0, checkpoint=latest_checkpoint,
                      elapsed_seconds_total=elapsed(), elapsed_total_seconds=elapsed())
        event('error', error_type=type(error).__name__, error=str(error))
        result['events_sha256'] = _file_hash(events_path)
        _json(output / 'result.json', result)
        return result
    finally:
        events.close()
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def _csv(value):
    values = tuple(part.strip() for part in value.split(',') if part.strip())
    if not values:
        raise argparse.ArgumentTypeError('CSV list must be nonempty')
    return values


def _seed_csv(value):
    return tuple(int(seed) for seed in _csv(value))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--algorithm', '--algo', choices=ALGORITHMS)
    cli.add_argument('--patients', type=_csv)
    cli.add_argument('--training-scenarios', '--scenario', type=_csv)
    cli.add_argument('--eval-patients', type=_csv)
    cli.add_argument('--test-patients', type=_csv)
    cli.add_argument('--eval-scenarios', type=_csv)
    cli.add_argument('--eval-seeds', type=_seed_csv)
    budget = cli.add_mutually_exclusive_group()
    budget.add_argument('--total-transitions', type=int)
    budget.add_argument('--wall-seconds', type=float)
    aliases = {'n_envs': ['--n-envs', '--n-env'], 'horizon': ['--horizon', '--n-step'],
               'minibatch_size': ['--minibatch-size', '--batch-size'], 'epochs': ['--epochs', '--ppo-epochs'],
               'eval_burnin_minutes': ['--eval-burnin-minutes', '--burnin-minutes'],
               'eval_score_minutes': ['--eval-score-minutes', '--score-minutes', '--eval-minutes']}
    integers = ('n_envs', 'horizon', 'seed', 'substeps', 'hidden', 'minibatch_size', 'epochs', 'replay_capacity',
                'learning_starts', 'replay_batch_size', 'utd_numerator', 'utd_denominator', 'actor_delay',
                'eval_burnin_minutes', 'eval_score_minutes', 'eval_interval_transitions',
                'checkpoint_interval_updates', 'checkpoint_keep_recent', 'threads')
    for name in integers:
        cli.add_argument(*aliases.get(name, ['--' + name.replace('_', '-')]), dest=name, type=int)
    for name in ('hard_wall_cap_seconds', 'lr', 'gamma', 'gae_lambda', 'clip', 'entropy_coef', 'value_coef',
                 'max_grad_norm', 'target_kl', 'tau', 'max_insulin', 'action_curve', 'eval_interval_seconds',
                 'checkpoint_interval_seconds'):
        cli.add_argument('--' + name.replace('_', '-'), type=float)
    cli.add_argument('--device')
    cli.add_argument('--solver', choices=('dopri5', 'rk4', 'rk4-fused'))
    cli.add_argument('--dtype', choices=('float32', 'float64'))
    cli.add_argument('--compile', action='store_true', default=None)
    cli.add_argument('--holdout-by-protocol-seed', action='store_true', default=None)
    cli.add_argument('--study-config', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--resume', type=Path)
    cli.add_argument('--attempt-wall-cap-seconds', type=float)
    cli.add_argument('--stop-after-transitions', type=int)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    names = {field.name for field in fields(TrainConfig)}
    explicit = {key: value for key, value in vars(args).items() if key in names and value is not None}
    if 'wall_seconds' in explicit:
        explicit['total_transitions'] = None
    if args.study_config is not None:
        try:
            study = json.loads(args.study_config.read_text())
            overrides = study_overrides(study)
            for key, value in explicit.items():
                if key in overrides and value != overrides[key]:
                    raise ValueError(f'Explicit --{key.replace("_", "-")} disagrees with the authoritative study configuration')
            explicit.update(overrides)
        except (KeyError, TypeError, ValueError) as error:
            cli.error(str(error))
    try:
        result = run_training(TrainConfig(**explicit), args.output, resume=args.resume,
                              attempt_wall_cap_seconds=args.attempt_wall_cap_seconds,
                              stop_after_transitions=args.stop_after_transitions,
                              study_config_path=args.study_config, _started=_MODULE_STARTED)
    except (ValueError, FileExistsError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1
    print(json.dumps({key: result.get(key) for key in ('status', 'completion', 'interactions', 'updates', 'evaluation_count', 'elapsed_seconds_total')}))
    return {'completed': 0, 'incomplete': 2, 'failed': 1}[result['status']]


if __name__ == '__main__':
    raise SystemExit(main())
