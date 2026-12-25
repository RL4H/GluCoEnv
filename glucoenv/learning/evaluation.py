"""Fixed-bank policy evaluation with source-correct, complete glucose traces.

A policy callable receives normalized observation history and returns physical
continuous insulin in U/min. The caller selects deterministic actions in its
closure. Evaluation preserves process RNGs and an explicitly supplied module's
training flags. It never uses final-test data to choose a checkpoint.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import gzip
from importlib.resources import files
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from glucoenv import T1DEnv
from glucoenv.env.scenario import Scenario
from .metrics import summarize_trace, open_trace


SOURCES = ('plasma_glucose', 'interstitial_glucose', 'cgm')
SCENARIOS = {'easy', 'moderate', 'hard', 'benchmark'}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _parameters(scenarios):
    root = files('glucoenv')
    paths = ['env/params/vpatient_params.csv', 'env/params/sensor_params.csv', 'env/params/pump_params.csv']
    paths += ['settings/scenarios/' + name + '.yaml' for name in scenarios]
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


def _unique(values, name):
    values = list(values)
    if not values or len(values) != len(set(values)):
        raise ValueError(f'{name} must be nonempty and unique')
    return values


def _validate_identifiers(patients, scenarios, seeds):
    if not all(isinstance(patient, str) and re.fullmatch(r'(adult|adolescent|child)#(00[1-9]|010)', patient)
               for patient in patients):
        raise ValueError('Evaluation subjects must belong to the current 30-patient cohort')
    if any(scenario not in SCENARIOS for scenario in scenarios):
        raise ValueError('Evaluation requires a named preset scenario')
    if any(type(seed) is not int or not 0 <= seed < 2 ** 32 for seed in seeds):
        raise ValueError('Protocol seeds must be integers in [0, 2**32)')


def make_evaluation_bank(split, patients, scenarios, protocol_seeds, replicas_per_patient=1):
    """Freeze exact meal recipes, patient order and scenario/parameter identities.

    Each scenario/seed is one batched cohort with patient order repeated evenly.
    Protocol days repeat their frozen recipe, matching the current simulator.
    CGM noise uses the named seed on its execution device; CPU and CUDA RNG
    implementations are not claimed to generate identical sensor noise.
    """
    patients = _unique(patients, 'patients')
    scenarios = _unique(scenarios, 'scenarios')
    seeds = _unique(protocol_seeds, 'protocol seeds')
    if split not in ('validation', 'test'):
        raise ValueError('Evaluation split must be validation or test')
    if not all(isinstance(value, str) and value for value in patients + scenarios):
        raise ValueError('Patient and scenario identifiers must be nonempty strings')
    if type(replicas_per_patient) is not int or replicas_per_patient <= 0:
        raise ValueError('replicas_per_patient must be a positive integer')
    _validate_identifiers(patients, scenarios, seeds)
    recipes = []
    names = patients * replicas_per_patient
    for scenario in scenarios:
        parameters = T1DEnv.get_scenario(scenario, len(names))
        for seed in seeds:
            sampled = Scenario('cpu', parameters, len(names), seed=seed)
            for index, patient in enumerate(names):
                replica = index // len(patients)
                recipes.append(dict(patient=patient, scenario=scenario, protocol_seed=seed,
                                    replica_index=replica, replica_id=f'seed{seed}-replica{replica}',
                                    meal_times_minutes=sampled.meal_times[index].tolist(),
                                    meal_grams=sampled.meals[index].tolist()))
    bank = dict(schema_version=1, kind='glucoenv-fixed-evaluation-bank', split=split,
                patient_order=patients, scenario_order=scenarios, protocol_seed_order=seeds,
                replicas_per_patient=replicas_per_patient, parameter_sha256=_parameters(scenarios),
                daily_recipe_rule='Repeat the frozen daily meal recipe across days and partial resets.',
                sensor_noise_rule='Protocol seed per batched cohort; device-native sensor RNG, never claimed bitwise CPU/CUDA equal.',
                recipes=recipes)
    bank['sha256'] = _digest(bank)
    verify_bank(bank)
    return bank


def verify_bank(bank, *, training_patients=(), forbidden_patients=(), forbidden_protocol_seeds=()):
    if not isinstance(bank, dict) or bank.get('schema_version') != 1 or bank.get('kind') != 'glucoenv-fixed-evaluation-bank':
        raise ValueError('Unsupported evaluation bank')
    content = {key: value for key, value in bank.items() if key != 'sha256'}
    if bank.get('sha256') != _digest(content):
        raise ValueError('Evaluation bank SHA256 mismatch')
    if bank.get('split') not in ('validation', 'test'):
        raise ValueError('Evaluation bank must identify validation or test')
    patients = _unique(bank['patient_order'], 'patients')
    scenarios = _unique(bank['scenario_order'], 'scenarios')
    seeds = _unique(bank['protocol_seed_order'], 'protocol seeds')
    _validate_identifiers(patients, scenarios, seeds)
    replicas = bank['replicas_per_patient']
    if type(replicas) is not int or replicas <= 0:
        raise ValueError('Invalid evaluation replica count')
    if set(patients) & (set(training_patients) | set(forbidden_patients)):
        raise ValueError('Evaluation patients overlap a forbidden/training population')
    if set(seeds) & set(forbidden_protocol_seeds):
        raise ValueError('Evaluation protocol seeds overlap the forbidden seed bank')
    if bank['parameter_sha256'] != _parameters(scenarios):
        raise ValueError('Evaluation bank parameter files differ from the current simulator')
    expected = [(scenario, seed, replica, patient) for scenario in scenarios for seed in seeds
                for replica in range(replicas) for patient in patients]
    actual = []
    for recipe in bank['recipes']:
        actual.append((recipe['scenario'], recipe['protocol_seed'], recipe['replica_index'], recipe['patient']))
        if recipe['replica_id'] != f"seed{recipe['protocol_seed']}-replica{recipe['replica_index']}":
            raise ValueError('Evaluation replica identifier mismatch')
        times, meals = recipe['meal_times_minutes'], recipe['meal_grams']
        if not times or len(times) != len(meals):
            raise ValueError('Invalid frozen daily meal recipe')
        if any(not math.isfinite(float(t)) or not -1 <= float(t) <= 1440 for t in times):
            raise ValueError('Invalid meal time in frozen evaluation bank')
        if any(not math.isfinite(float(m)) or float(m) < 0 for m in meals):
            raise ValueError('Invalid carbohydrate amount in frozen evaluation bank')
    if actual != expected:
        raise ValueError('Incomplete, reordered or duplicate evaluation bank coverage')
    return True


@contextmanager
def isolated_evaluation_rng(seed, module=None):
    """Restore Python/NumPy/Torch CPU/CUDA RNG and per-module training flags."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes = [(item, item.training) for item in module.modules()] if module is not None else []
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if module is not None:
            module.eval()
        yield
    finally:
        for item, training in modes:
            item.training = training
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


@contextmanager
def _trace_writer(path, compressed):
    """Stream deterministic gzip bytes and finalize partial traces on failure."""
    with path.open('xb') as raw:
        if compressed:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=1) as stream:
                yield stream
        else:
            yield raw


def _file_digest(path, check_deadline):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            check_deadline()
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _serializable(value):
    if isinstance(value, dict):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    if isinstance(value, (torch.dtype, torch.device, Path)):
        return str(value).removeprefix('torch.')
    return value


def _aggregate(summary, returns):
    per_patient, overall = {}, {}
    for source in SOURCES:
        by_patient = {}
        for group in summary['groups']:
            if group['glucose_source'] == source:
                by_patient.setdefault(group['patient'], []).append(group)
        per_patient[source] = []
        for patient, groups in sorted(by_patient.items()):
            rewards = [value for (name, _, _), value in returns.items() if name == patient]
            per_patient[source].append(dict(
                patient=patient, scenario_count=len(groups),
                mean_glucose_mg_dl=sum(group['mean_glucose_mg_dl'] for group in groups) / len(groups),
                time_fractions={band: sum(group['time_fractions'][band] for group in groups) / len(groups)
                                for band in groups[0]['time_fractions']},
                mean_scored_undiscounted_return=sum(rewards) / len(rewards),
                scored_patient_days=sum(group['observed_patient_days'] for group in groups),
                terminal_intervals=sum(group['terminal_intervals'] for group in groups)))
        values = per_patient[source]
        overall[source] = dict(
            patients=len(values), weighting='Equal weight per patient, then equal weight per prescribed scenario/seed/replica.',
            mean_glucose_mg_dl=sum(item['mean_glucose_mg_dl'] for item in values) / len(values),
            time_fractions={band: sum(item['time_fractions'][band] for item in values) / len(values)
                            for band in values[0]['time_fractions']},
            mean_scored_undiscounted_return=sum(item['mean_scored_undiscounted_return'] for item in values) / len(values))
    return per_patient, overall


def evaluate_policy(policy, bank, output_dir, *, env_options=None, burnin_minutes=1440,
                    score_minutes=2880, deterministic=True, policy_id='policy',
                    policy_module=None, max_insulin=.1, normalize=True,
                    training_patients=(), forbidden_patients=(), forbidden_protocol_seeds=(),
                    evaluation_id=None, policy_metadata=None, env_factory=None, deadline=None,
                    compress_trace=True):
    """Run every frozen recipe for its full elapsed horizon, including failures.

    ``policy='sbb-perfect'`` optionally runs a distinctly labeled privileged SBB
    baseline, clipped to the same maximum continuous insulin as learned policies.
    A callable receives normalized observations and returns physical insulin;
    use ``policy_module=agent.actor`` for a closure to preserve its eval/train
    flags. A deterministic closure must not mutate private agent generators or
    exploration counters; global Python/NumPy/Torch RNGs are restored even on
    failure. Every trace row is retained in streaming gzip (level1) by default;
    ``compress_trace=False`` selects plain JSONL. The trace SHA256 always hashes
    logical uncompressed bytes, with a separate digest for the stored file.
    No training optimizer, checkpoint selection or test tuning occurs.
    """
    bank = deepcopy(bank)
    verify_bank(bank, training_patients=training_patients, forbidden_patients=forbidden_patients,
                forbidden_protocol_seeds=forbidden_protocol_seeds)
    if type(burnin_minutes) is not int or burnin_minutes < 0 or type(score_minutes) is not int or score_minutes <= 0:
        raise ValueError('Burn-in must be nonnegative and scoring positive integer minutes')
    if not isinstance(deterministic, bool) or not math.isfinite(max_insulin) or max_insulin <= 0:
        raise ValueError('deterministic must be boolean and max_insulin positive/finite')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Evaluation deadline must be a finite absolute perf_counter timestamp')
    if not isinstance(compress_trace, bool):
        raise ValueError('compress_trace must be boolean')
    baseline = isinstance(policy, str) and policy == 'sbb-perfect'
    if not baseline and not callable(policy):
        raise ValueError('policy must be callable or the named sbb-perfect baseline')
    if baseline and policy_id == 'policy':
        policy_id = 'sbb-perfect'
    options = dict(device='cpu', solver='dopri5', substeps=32, dtype='float32',
                   sensor='GuardianRT', pump='Insulet')
    options.update(env_options or {})
    forbidden_options = {'env', 'n_env', 'seed', 'scenario', 'start_time', 'env_type', 'obs_type', 'settings'}
    if set(options) & forbidden_options:
        raise ValueError('Evaluation recipe/clock/observation options cannot be overridden')
    module = policy_module if policy_module is not None else (policy if isinstance(policy, torch.nn.Module) else None)
    if module is not None and not isinstance(module, torch.nn.Module):
        raise TypeError('policy_module must be a Torch module whose inference modes can be restored')
    factory = T1DEnv.make if env_factory is None else env_factory
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    trace_name = 'trace.jsonl.gz' if compress_trace else 'trace.jsonl'
    trace_path = output / trace_name
    evaluation_id = evaluation_id or f'{policy_id}:{bank["sha256"][:16]}'
    config = dict(schema_version=1, bank_sha256=bank['sha256'], split=bank['split'],
                  evaluation_id=evaluation_id, burnin_minutes=burnin_minutes, score_minutes=score_minutes,
                  deterministic_policy_requested=deterministic, policy_id=policy_id,
                  has_inclusive_wall_deadline=deadline is not None,
                  trace_compression='gzip' if compress_trace else 'none',
                  trace_compresslevel=1 if compress_trace else None,
                  policy_metadata=policy_metadata or {}, max_insulin_u_min=max_insulin,
                  normalized_observations=normalize, env_options=_serializable(options),
                  training_patient_exclusions=list(training_patients),
                  forbidden_patient_exclusions=list(forbidden_patients),
                  forbidden_protocol_seed_exclusions=list(forbidden_protocol_seeds),
                  environment_factory=factory.__module__ + '.' + factory.__qualname__,
                  action_semantics='Continuous physical U/min; no pump quantization in this task.',
                  policy_observation='Past history of outer-interval mean held CGM and applied continuous infusion.',
                  privileged_baseline=baseline,
                  privileged_information=['patient-specific TDI/BW/u2ss, clinical controller parameters and perfect meal announcements'] if baseline else [],
                  baseline_action_rule='SBB action clipped to shared [0,max_insulin] task bounds.' if baseline else None,
                  daily_recipe_rule=bank['daily_recipe_rule'],
                  sensor_noise_rule=bank['sensor_noise_rule'],
                  trace_rule='One-minute physiological right-endpoint samples; native-cadence right-endpoint CGM intervals. Burn-in/scoring align with the sensor interval.',
                  reward_trace_rule='Outer-step reward is recorded once, on the final interstitial minute row only.',
                  terminal_rule='Termination is decided at the outer-step boundary; mark its last minute and continue the same elapsed clock in a new episode.')
    _json(output / 'bank.json', bank)
    _json(output / 'config.json', config)
    started, trace_digest = time.perf_counter(), hashlib.sha256()
    total = burnin_minutes + score_minutes
    returns, terminals, row_count, logical_bytes = {}, {}, 0, 0
    active_env = previous_observer = None
    def check_deadline():
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError('Evaluation exceeded its inclusive wall deadline; fixed-bank coverage is incomplete')
    try:
        with isolated_evaluation_rng(int(bank['sha256'][:8], 16), module), torch.no_grad(), _trace_writer(trace_path, compress_trace) as trace:
            def write(record):
                nonlocal row_count, logical_bytes
                content = _canonical(record) + b'\n'
                trace.write(content)
                trace_digest.update(content)
                row_count += 1
                logical_bytes += len(content)
            for scenario in bank['scenario_order']:
                for seed in bank['protocol_seed_order']:
                    check_deadline()
                    recipes = [item for item in bank['recipes'] if item['scenario'] == scenario and item['protocol_seed'] == seed]
                    patients = [item['patient'] for item in recipes]
                    env = factory(env=patients, n_env=len(patients), scenario=scenario, seed=seed,
                                  env_type='eval', obs_type='past_history', start_time=0, **options)
                    cadence = env._sample_minutes
                    if burnin_minutes % cadence or score_minutes % cadence:
                        raise ValueError('Burn-in and scored horizons must align with the native sensor cadence')
                    obs, _ = env.reset(seed=seed)
                    env.scenario.meal_times = torch.tensor([item['meal_times_minutes'] for item in recipes],
                                                          device=env.device, dtype=env.scenario.meal_times.dtype)
                    env.scenario.meals = torch.tensor([item['meal_grams'] for item in recipes],
                                                     device=env.device, dtype=env.scenario.meals.dtype)
                    if env.scenario.meals.shape != env.scenario.prob.shape:
                        raise ValueError('Frozen evaluation recipe shape differs from the selected scenario')
                    pending, episodes = [], [0] * len(recipes)
                    active_env, previous_observer = env, env._minute_observer
                    env._minute_observer = pending.append
                    keys = [(item['patient'], scenario, item['replica_id']) for item in recipes]
                    for key in keys:
                        returns[key], terminals[key] = 0., dict(all=0, scored=0)
                    if baseline:
                        controller = T1DEnv.benchmark_controller(env=patients, n_env=len(patients), mode='perfect',
                                                                sample_time=env.sample_time, device=env.device,
                                                                env_device=env.device)
                        action = controller.init_action()
                    for outer_end in range(cadence, total + 1, cadence):
                        check_deadline()
                        if not baseline:
                            policy_obs = obs
                            if normalize:
                                from glucoenv.learning.task import normalize_observation
                                policy_obs = normalize_observation(obs, cgm_min=env.sensor.min(),
                                                                   cgm_max=env.sensor.max(), max_insulin=max_insulin)
                            action = policy(policy_obs)
                        if not isinstance(action, torch.Tensor) or tuple(action.shape) != (env.n_env, 1):
                            raise ValueError('Evaluation policy must return a tensor of physical U/min actions shaped (n_env,1)')
                        if not bool(torch.isfinite(action).all()) or bool((action < 0).any()) or bool((action > max_insulin + 1e-7).any()):
                            raise ValueError('Evaluation policy returned nonfinite or out-of-task-bound insulin')
                        check_deadline()
                        pending.clear()
                        obs, rewards, done, info = env.step(action)
                        if len(pending) != cadence or [item['elapsed_minutes'] for item in pending] != list(range(outer_end - cadence + 1, outer_end + 1)):
                            raise ValueError('Incomplete or inconsistent minute observer coverage')
                        done_values = done.detach().cpu().flatten().tolist()
                        reward_values = rewards.detach().cpu().flatten().tolist()
                        interval_meals = [0.] * len(recipes)
                        for frame in pending:
                            minute = frame['elapsed_minutes']
                            values = torch.cat([frame[name] for name in ('plasma_glucose', 'interstitial_glucose', 'cgm', 'meal', 'insulin')], dim=1).cpu().tolist()
                            for index, recipe in enumerate(recipes):
                                interval_meals[index] += values[index][3]
                                common = dict(evaluation_id=evaluation_id, patient=recipe['patient'], scenario=scenario,
                                              replica_id=recipe['replica_id'], protocol_seed=seed,
                                              episode_id=episodes[index], elapsed_minutes=minute - 1, duration_minutes=1,
                                              scored=minute > burnin_minutes,
                                              terminated=bool(done_values[index] and minute == outer_end),
                                              observation_time_minutes=minute, sensor_sampled=frame['sampled'],
                                              sensor_sample_minutes=cadence, meal_grams=values[index][3],
                                              insulin_u_min=values[index][4])
                                for position, source in enumerate(SOURCES[:2]):
                                    record = dict(common, glucose_source=source, glucose_mg_dl=values[index][position])
                                    if source == 'interstitial_glucose' and minute == outer_end:
                                        record['reward'] = reward_values[index]
                                        record['reward_duration_minutes'] = cadence
                                    write(record)
                                if frame['sampled']:
                                    write(dict(common, elapsed_minutes=minute - cadence, duration_minutes=cadence,
                                               meal_grams=interval_meals[index],
                                               glucose_source='cgm', glucose_mg_dl=values[index][2]))
                        for index, key in enumerate(keys):
                            if outer_end > burnin_minutes:
                                returns[key] += reward_values[index]
                            if done_values[index]:
                                terminals[key]['all'] += 1
                                terminals[key]['scored'] += int(outer_end > burnin_minutes)
                                episodes[index] += 1
                        if baseline:
                            action = controller.get_action(glucose=obs[:, -1:, 0] if obs.ndim == 3 else obs,
                                                           done=done, meal=info['SBB_MA'], t=info['time']).clamp(0, max_insulin)
                        trace.flush()
                    env._minute_observer = previous_observer
                    active_env = None
            # The observer's detached CPU trace is the sole metric input.
        with open_trace(trace_path) as stream:
            def records():
                for index, line in enumerate(stream):
                    if index % 4096 == 0:
                        check_deadline()
                    if line.strip():
                        yield json.loads(line)
            summary = summarize_trace(records())
        expected = {(item['patient'], item['scenario'], item['replica_id'], source)
                    for item in bank['recipes'] for source in SOURCES}
        observed = {(item['patient'], item['scenario'], item['replica_id'], item['glucose_source']) for item in summary['streams']}
        if observed != expected or any(item['observed_minutes'] != total for item in summary['streams']):
            raise ValueError('Incomplete evaluation bank/horizon coverage in recorded streams')
        per_patient, equal_patient = _aggregate(summary, returns)
        file_sha256 = _file_digest(trace_path, check_deadline)
        check_deadline()
        result = dict(schema_version=1, status='complete', bank_sha256=bank['sha256'],
                      evaluation_id=evaluation_id, config=config, trace_sha256=trace_digest.hexdigest(),
                      trace_sha256_scope='Uncompressed canonical JSONL bytes.',
                      trace_path=str(trace_path.resolve()), trace_file=trace_name,
                      trace_compression='gzip' if compress_trace else 'none',
                      trace_file_sha256=file_sha256,
                      compressed_trace_sha256=file_sha256 if compress_trace else None,
                      trace_uncompressed_bytes=logical_bytes, trace_file_bytes=trace_path.stat().st_size,
                      trace_rows=row_count, elapsed_wall_seconds=time.perf_counter() - started,
                      coverage=dict(status='complete', recipes=len(bank['recipes']), streams=len(observed),
                                    total_minutes_per_replica=total, scored_minutes_per_replica=score_minutes,
                                    total_scored_patient_days=len(bank['recipes']) * score_minutes / 1440),
                      terminal_counts=[dict(patient=key[0], scenario=key[1], replica_id=key[2], **value)
                                       for key, value in sorted(terminals.items())],
                      summary=summary, per_patient=per_patient, equal_patient_weighted=equal_patient,
                      statistical_unit='One trained policy/checkpoint. Independent-training-seed aggregation is a separate later analysis.')
        _json(output / 'metrics.json', result)
        return result
    except BaseException as error:
        _json(output / 'failure.json', dict(status='incomplete' if isinstance(error, TimeoutError) else 'failed',
                                          bank_sha256=bank['sha256'],
                                          error_type=type(error).__name__, error=str(error),
                                          trace_file=trace_name, trace_compression='gzip' if compress_trace else 'none',
                                          recorded_trace_rows=row_count, experiment_status='incomplete'))
        raise
    finally:
        if active_env is not None:
            active_env._minute_observer = previous_observer
