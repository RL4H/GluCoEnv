"""Write immutable learning-study DESIGNS, not executable training job manifests.

The existing PPO benchmark validates throughput only. Every job produced here is
blocked until a corrected bounded-action policy, learning runner, trace recorder
and checkpoint/reload/evaluation workflow have been implemented and validated.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess


ALGORITHMS = ('ppo-windowed-lstm', 'ppo-feedforward', 'sac', 'td3')
REPORT_CORE_RULES = (
    ('ppo-windowed-lstm', 'fixed_batch', ((36, 512), (144, 128), (288, 64))),
    ('ppo-windowed-lstm', 'batch_rescue', ((144, 256),)),
    ('ppo-feedforward', 'fixed_batch', ((144, 128),)),
    ('sac', 'off_policy_parallelism', ((144, None),)),
    ('td3', 'off_policy_parallelism', ((144, None),)),
)
READINESS = {
    'bounded_action_likelihood': 'research tanh-Normal implementation present; requires source-bound CPU proof (legacy benchmark retains its different sampler)',
    'learning_runner': 'research PPO/SAC/TD3 runner present; source-bound CPU integration proof required before admission',
    'evaluation_trace_recorder': 'typed plasma/interstitial/CGM evaluation collector present; complete-bank CPU evidence required before admission',
    'checkpoint_reload': 'immutable full-state checkpoint/resume present; source-bound continuation proof required before admission',
    'learning_curve_validation': 'unrun: independent seed curves, held-out evaluation, predefined selection and uncertainty',
    'gpu_numerics_and_execution': 'unrun: GPU numerical gates and actual training/device execution',
    'quality_threshold_registration': 'missing: prespecify any quality/cost-to-quality target before confirmatory runs',
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_plan(plan):
    if plan.get('manifest_type') != 'learning-study-design' or plan.get('executable') is not False:
        raise ValueError('This schema describes a blocked study design, never an executable training manifest')
    if not plan.get('algorithms') or set(plan['algorithms']) - set(ALGORITHMS):
        raise ValueError('Unknown algorithm identifier; windowed LSTM is not episode-recurrent PPO')
    simulation = plan.get('simulation')
    if simulation is not None:
        if simulation.get('solver') not in ('dopri5', 'rk4') or simulation.get('dtype') not in ('float32', 'float64'):
            raise ValueError('Unknown frozen numerical solver/precision')
        if isinstance(simulation.get('substeps'), bool) or not isinstance(simulation.get('substeps'), int) or simulation['substeps'] < 1:
            raise ValueError('Substeps must be a positive integer')
    training, validation, test = (set(plan['population'][key]) for key in ('training_patients', 'validation_patients', 'test_patients'))
    if training & validation or training & test or validation & test:
        raise ValueError('Training, validation and test patients must be disjoint')
    identifiers = set()
    for job in plan['jobs']:
        if job['algorithm'] not in plan['algorithms']:
            raise ValueError('Job algorithm is not declared in the study')
        if job['id'] in identifiers:
            raise ValueError('Duplicate learning job identifier')
        identifiers.add(job['id'])
        if not isinstance(job['id'], str) or not job['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in job['id']):
            raise ValueError('Job identifiers must be safe unique filenames')
        cap = job['budget']['hard_wall_cap_seconds']
        target = job['budget']['target']
        if not isinstance(cap, (float, int)) or not math.isfinite(cap) or cap <= 0 or not isinstance(target, (float, int)) or not math.isfinite(target) or target <= 0:
            raise ValueError('Trial budgets must be finite and positive')
        if isinstance(job['n_envs'], bool) or not isinstance(job['n_envs'], int) or job['n_envs'] < 1:
            raise ValueError('Environment count must be a positive integer')
        if job['budget']['kind'] not in ('interactions', 'wall_seconds'):
            raise ValueError('Unknown trial stopping policy')
        if job['budget']['kind'] == 'interactions' and (isinstance(target, bool) or not isinstance(target, int)):
            raise ValueError('Interaction targets must be exact positive integers')
        if job['execution']['runnable'] or job['execution']['command'] is not None:
            raise ValueError('A design cannot claim a training command is implemented')
        if job['n_envs'] % len(training):
            raise ValueError('Each training subject must have the same number of environment replicas')
        if job['algorithm'].startswith('ppo'):
            if job['rollout_batch'] != job['n_envs'] * job['horizon_steps']:
                raise ValueError('PPO rollout batch must equal N*H')
            if job['budget']['kind'] == 'interactions' and job['budget']['target'] % job['rollout_batch']:
                raise ValueError('Fixed interaction targets must be divisible by the full PPO rollout batch')
    if plan['profile'] not in ('engineering-pilot', 'cpu-debug') and plan['seeds'] != [0, 1, 2, 3, 4]:
        raise ValueError('Confirmatory designs require five prespecified independent training seeds')
    if not plan['jobs']:
        raise ValueError('Empty learning plan')
    if plan['profile'] == 'report-core':
        expected = {(algorithm, group, n, h, seed, budget)
                    for algorithm, group, settings in REPORT_CORE_RULES for n, h in settings
                    for seed in range(5) for budget in ('interactions', 'wall_seconds')}
        actual = {(job['algorithm'], job['study_group'], job['n_envs'], job['horizon_steps'],
                   job['seed'], job['budget']['kind']) for job in plan['jobs']}
        if len(plan['jobs']) != 70 or actual != expected or plan['algorithms'] != list(ALGORITHMS):
            raise ValueError('report-core must retain its exact prespecified 70-trial composition')
        if plan['budget'].get('total_project_budget_usd') != 100 or any(job['budget']['hard_wall_cap_seconds'] > 7200 for job in plan['jobs']):
            raise ValueError('report-core must preserve the US$100 allocation and at-most-two-hour trial caps')


def make_plan(profile='minimal', algorithms=None, include_rescue=False,
              include_exploratory=False, wall_seconds=None, hourly_rate=None, currency='USD',
              source_identity=None, simulation=None):
    if profile == 'cpu-debug':
        return make_cpu_debug_plan(algorithms, wall_seconds, source_identity)
    if profile == 'report-core':
        if algorithms is not None or include_rescue or include_exploratory:
            raise ValueError('report-core locks its algorithm/settings selection; do not supply --algorithms or generic rescue/exploratory flags')
        return make_report_core(wall_seconds, hourly_rate, currency, source_identity, simulation)
    algorithms = ('ppo-windowed-lstm',) if algorithms is None else tuple(algorithms)
    if profile not in ('engineering-pilot', 'minimal', 'full') or not algorithms or set(algorithms) - set(ALGORITHMS):
        raise ValueError('Unknown profile or algorithm')
    if len(set(algorithms)) != len(algorithms):
        raise ValueError('Algorithms must be unique')
    if wall_seconds is None:
        wall_seconds = 900 if profile == 'engineering-pilot' else 7200
    if wall_seconds <= 0 or hourly_rate is not None and (hourly_rate < 0 or not math.isfinite(hourly_rate)):
        raise ValueError('Wall budget must be positive and supplied hourly rate nonnegative')
    ages = ('adolescent', 'adult', 'child')
    training = [f'{age}#{number:03d}' for age in ages for number in range(1, 7)]
    validation = [f'{age}#007' for age in ages]
    test = [f'{age}#{number:03d}' for age in ages for number in range(8, 11)]
    seeds = [100, 101] if profile == 'engineering-pilot' else [0, 1, 2, 3, 4]
    primary_grid = [(18, 1024), (36, 512), (72, 256), (144, 128), (288, 64)]
    if profile == 'engineering-pilot':
        primary_grid = [(36, 512), (288, 64)]
    elif profile == 'minimal':
        primary_grid = [(36, 512), (144, 128), (288, 64)]
    interactions = 18432 * (4 if profile == 'engineering-pilot' else 256)
    jobs = []
    for algorithm in algorithms:
        if algorithm.startswith('ppo'):
            groups = [('fixed_batch', primary_grid, interactions)]
            if profile == 'full':
                # This group uses another EXACT sample budget; comparisons to
                # fixed_batch require matching checkpoints over a common range.
                groups.append(('fixed_day_horizon', [(36, 288), (144, 288), (576, 288)], 5308416))
            if include_rescue:
                rescue_grid = primary_grid + ([(576, 32), (1152, 16)] if include_exploratory else [])
                groups.append(('batch_rescue', [(n, h * 2) for n, h in rescue_grid], interactions))
            if include_exploratory:
                groups.append(('short_credit_horizon', [(576, 32), (1152, 16)], interactions))
        else:
            # Off-policy algorithms do not have a PPO H or N*H rollout batch.
            groups = [('off_policy_parallelism', [(36, None), (144, None), (288, None)], interactions)]
        for group, grid, target in groups:
            for n_envs, horizon in grid:
                for seed in seeds:
                    for budget in ('interactions', 'wall_seconds'):
                        label = f'{algorithm}-{group}-n{n_envs}-seed{seed}-{budget}'
                        missing = list(READINESS)
                        if algorithm != 'ppo-windowed-lstm':
                            missing.append('algorithm_implementation:' + algorithm)
                        if group in ('batch_rescue', 'short_credit_horizon'):
                            missing.append('prespecified_ablation_decision_rule')
                        if n_envs % (len(training) * 2):
                            missing.append('balanced_scenario_replication')
                        job = dict(
                            id=label, algorithm=algorithm, study_group=group, n_envs=n_envs,
                            horizon_steps=horizon, rollout_batch=n_envs * horizon if horizon else None,
                            credit_horizon_hours=horizon * 5 / 60 if horizon else None,
                            training_replicas_per_patient=n_envs // len(training), seed=seed,
                            budget=dict(kind=budget, target=target if budget == 'interactions' else wall_seconds,
                                        hard_wall_cap_seconds=wall_seconds,
                                        completion_rule='Interaction target must be reached exactly; otherwise incomplete.' if budget == 'interactions' else 'Inclusive wall cap with reserved final evaluation/checkpoint time; no idle padding. Record used/unused time and boundary reason.'),
                            execution=dict(runnable=False, command=None, blocked_by=missing),
                        )
                        if horizon:
                            job['ppo'] = dict(minibatch_size=1024, actor_epochs=5, critic_epochs=5,
                                              policy_lr=.0003, value_lr=.0003, clip_ratio=.2,
                                              target_kl=.03, entropy_coefficient=.001, value_coef=.5,
                                              max_grad_norm=.5, adam_epsilon=1e-5,
                                              initial_log_std=-.5, log_std_min=-5., log_std_max=2.,
                                              objective_version='discounted-gae-tanh-v1',
                                              return_type='discount', gamma=.99, gae_lambda=.95,
                                              observation_history_samples=12, observation_history_hours=1.,
                                              recurrent_state='Windowed LSTM; hidden/cell initialized for each decision, not persisted across environment steps.',
                                              actor_hidden_size=64, critic_hidden_size=64,
                                              normalized_action_distribution='research tanh-transformed Normal with exact log-Jacobian; source-bound CPU/GPU admission required',
                                              action_mapping='Common exponential transform and explicit U/min bounds; identical across families after validation.',
                                              forced_global_reset_interval=0,
                                              exact_rollout_updates_at_interaction_target=target // (n_envs * horizon) if budget == 'interactions' else None)
                        else:
                            job['off_policy'] = dict(
                                implementation_status='research implementation present; source-bound CPU/GPU admission required', observation='same 12-sample CGM/insulin history flattened for feedforward policies',
                                replay_capacity=1000000, replay_batch_size=256, learning_starts_individual_transitions=10000,
                                gradient_updates_per_new_individual_transition=dict(numerator=1, denominator=32),
                                gradient_schedule='Carry an integer transition accumulator across vector steps; never round N/32 independently each step.',
                                replay_sample_reuse_per_new_transition=8.,
                                actor_update_delay=2 if algorithm == 'td3' else 1,
                                entropy='normalized-action-coordinate entropy with exact bounded density' if algorithm == 'sac' else None,
                                hyperparameter_status='provisional; tune on validation only within an equal prespecified search budget',
                            )
                        jobs.append(job)
    hard_cap_hours = sum(job['budget']['hard_wall_cap_seconds'] for job in jobs) / 3600
    plan = dict(
        schema_version=1, manifest_type='learning-study-design', executable=False, readiness='blocked',
        profile=profile, research=True, algorithms=list(algorithms), seeds=seeds,
        simulation=dict(simulation or dict(device='cuda', solver='rk4', substeps=32, dtype='float32', compile=False)),
        task=dict(task_version='continuous-infusion-history-v1', max_insulin_u_min=.1, action_curve=8.,
                  action_endpoints_u_min=[0., .1], observation_history_samples=12,
                  objective_version='discounted-gae-tanh-v1',
                  interpretation='Registered research task; different from the legacy clipped-Gaussian average-return timing benchmark.'),
        future_variants={'episode_recurrent_ppo': dict(
            implementation_status='not implemented', included_in_generated_jobs=False,
            requirements=['persistent hidden/cell state', 'episode reset masks',
                          'sequence-preserving minibatches', 'validated truncated BPTT'])},
        source_identity=source_identity, readiness_gates=READINESS.copy(),
        executor_compatibility={'experiments/run_matrix.py': False},
        population=dict(training_patients=training, validation_patients=validation, test_patients=test,
                        training_scenarios=['easy', 'moderate'], validation_scenarios=['moderate', 'hard'],
                        final_test_scenarios=['easy', 'moderate', 'hard'],
                        assignment='Balance exact per-patient replication; never truncate a cohort to fit N.'),
        evaluation=dict(
            validation_protocol_seeds=[10000, 10001, 10002], final_test_protocol_seeds=list(range(20000, 20010)),
            validation_burnin_days=1, validation_scored_days_per_replica=2,
            final_test_burnin_days=1, final_test_scored_days_per_replica=7,
            validation_schedule_interactions=18432 * 16,
            validation_schedule_wall_seconds=300,
            final_evaluation='All prespecified test strata at the selected final checkpoint, once after selection. Never tune or stop training using test results.',
            selection_rule='Final budget checkpoint is primary; validation-best checkpoint is a separately labeled secondary result. No test-based checkpoint selection.',
            episodes='Fixed elapsed simulated horizon for every replica, with explicit terminal/autoreset records and time-to-first-terminal censoring. Continue counting post-reset time and report failures; do not omit failed patients.',
            glucose_metrics=['TIR[70,180]', 'TBR<70', 'TBR<54', 'TAR>180', 'TAR>250', 'mean glucose', 'low40/high600 biochemical-proxy episodes', 'terminal episodes', 'first-terminal time', 'observed undiscounted reward return', 'evaluated patient-days'],
            trace_sources=['plasma_glucose: one-minute instantaneous states[:,3]/VG (state4, Gp/VG)',
                           'interstitial_glucose: one-minute instantaneous states[:,12]/VG (state13, Gsc/VG)',
                           'cgm: sensor CGM at its native cadence, separately labeled'],
            trace_implementation='missing; patient.observation() is interstitial state13/VG. Current info[BG] is its five-minute interval mean, not instantaneous plasma state4/VG. blood_glucose remains a compatibility tag only for actual plasma input.',
            subgroup_reports=['patient', 'age group', 'scenario', 'training seed'],
            quality_target=None,
        ),
        logging=dict(
            checkpoint_interval_updates=1000, checkpoint_interval_seconds=300, checkpoint_keep_recent=2,
            axes=['actual elapsed inclusive wall seconds', 'individual environment interactions', 'simulated patient-minutes', 'completed rollout updates', 'actor/critic optimizer updates'],
            phase_times=['startup/import', 'device initialization', 'compilation', 'collection', 'normalization/GAE', 'actor optimization', 'critic optimization', 'evaluation', 'serialization', 'checkpoint'],
            timing='Synchronize CUDA at declared measurement boundaries, retain both host wall and CUDA events when available; distinguish submission timings.',
            checkpoint='Atomic policy/value/optimizer/normalizer/RNG/config/source state; load-and-continue and evaluation equality tests required.',
            files=['immutable manifest', 'source snapshot', 'per-update JSONL', 'evaluation JSONL', 'checkpoints', 'hardware/software/price metadata', 'failures and interruption statuses'],
        ),
        analysis=dict(
            ablation_decision_rule='Compare the prespecified paired settings over all five seeds and identical evaluation banks; retain every outcome. No seed/result-based scope selection or automatic profile promotion.',
            primary_units='independent training seeds, not correlated minibatches, patient samples or timing repetitions',
            curves='Reward and glucose metrics versus actual interactions AND inclusive wall time, including evaluation/checkpoint/compile cost.',
            uncertainty='Report per-seed values and mean/standard deviation; hierarchical or seed-level bootstrap intervals with fixed bootstrap seed. Five seeds are a minimum, not a power calculation.',
            comparisons='Constant N*H holds PPO batch size, not temporal credit horizon. Constant-H changes optimization batch and update frequency. Off-policy replay/gradient ratios use individual transitions.',
            quality_and_cost='A time/cost-to-quality result is blocked until its target, safe-metric constraints and sustained crossing rule are prespecified. Missing GPU runs remain unrun.',
            incomplete='OOM, solver failure, budget exhaustion before interaction target and interrupted trials remain separate explicit outcomes; never silently drop them.',
        ),
        budget=dict(number_of_jobs=len(jobs), summed_hard_wall_caps_hours=hard_cap_hours,
                    total_estimated_runtime_hours=None,
                    hourly_rate_supplied=hourly_rate, currency=currency if hourly_rate is not None else None,
                    hard_cap_compute_cost=hard_cap_hours * hourly_rate if hourly_rate is not None else None,
                    interpretation='Summed trial caps are upper bounds, not convergence/runtime forecasts. Setup, idle allocation, storage, transfer and provider billing minima are additional.'),
        jobs=jobs,
    )
    validate_plan(plan)
    return plan


def make_report_core(wall_seconds=None, hourly_rate=None, currency='USD', source_identity=None, simulation=None):
    """Select the declared budgeted design BEFORE sealing; no execution implied."""
    if currency != 'USD':
        raise ValueError('report-core is allocated in USD; supply a verified USD quote rather than mixing currencies')
    if wall_seconds is not None and wall_seconds > 7200:
        raise ValueError('report-core trial caps cannot exceed two hours within this allocation')
    if hourly_rate is not None and hourly_rate > .5:
        raise ValueError('report-core requires a quoted compute rate <=US$0.50/hour; otherwise create a newly budgeted study')
    # The larger unsealed candidate design reuses the same scientific contracts.
    # Only the declared rules below are selected; no result/seed-based selection.
    plan = make_plan('minimal', ALGORITHMS, include_rescue=True, wall_seconds=wall_seconds,
                     hourly_rate=hourly_rate, currency=currency, source_identity=source_identity, simulation=simulation)
    selections = {(algorithm, group, n, h) for algorithm, group, settings in REPORT_CORE_RULES for n, h in settings}
    plan['jobs'] = [job for job in plan['jobs']
                    if (job['algorithm'], job['study_group'], job['n_envs'], job['horizon_steps']) in selections]
    plan['profile'] = 'report-core'
    plan['design_selection'] = dict(
        preset='report-core', applied_before_sealing=True, post_seal_selection_permitted=False,
        rules=[dict(algorithm=algorithm, study_group=group,
                    settings=[dict(n_envs=n, horizon_steps=h) for n, h in settings])
               for algorithm, group, settings in REPORT_CORE_RULES],
        interpretation='Five training seeds and both budget views at every declared setting. No outcomes, failed seeds or algorithms may be silently dropped after sealing.',
    )
    cap_hours = sum(job['budget']['hard_wall_cap_seconds'] for job in plan['jobs']) / 3600
    plan['budget'].update(
        number_of_jobs=70, summed_hard_wall_caps_hours=cap_hours,
        hard_cap_compute_cost=cap_hours * hourly_rate if hourly_rate is not None else None,
        total_project_budget_usd=100,
        allocation_usd=dict(engineering_pilot=5, core_trial_compute=70, second_gpu_confirmation=5, reserve=20),
        compute_price_ceiling_usd_per_hour=.5,
        core_trial_compute_cap_at_price_ceiling_usd=cap_hours * .5,
        advisory_only=True, authorizes_rental=False,
        admission='Missing learner/numerical gates must pass; inspect real pilot costs and an actual USD quote <=0.50/hour before admitting the 70-trial design. Convergence and completion under caps are not guaranteed.',
        total_cost_accounting='All billed setup/idle/compute/storage/transfer/rounding across machines must fit the US$100 project total. A reserve is not automatic spending authorization; stop or version a new reduced design before exceeding an allocation.',
    )
    validate_plan(plan)
    return plan


def make_cpu_debug_plan(algorithms=None, wall_seconds=None, source_identity=None):
    """Small local orchestration check, explicitly excluded from research results."""
    algorithms = tuple(algorithms or ('ppo-feedforward',))
    if not algorithms or len(algorithms) > 2 or len(set(algorithms)) != len(algorithms) or set(algorithms) - set(ALGORITHMS):
        raise ValueError('cpu-debug admits at most two known algorithms')
    cap = 60 if wall_seconds is None else wall_seconds
    if not isinstance(cap, int) or not 1 <= cap <= 60:
        raise ValueError('cpu-debug wall cap must be 1..60 seconds')
    plan = make_plan('engineering-pilot', algorithms, wall_seconds=cap, source_identity=source_identity)
    plan.update(profile='cpu-debug', research=False, seeds=[100],
                simulation=dict(device='cpu', solver='rk4', substeps=32, dtype='float32', compile=False))
    plan['population'].update(training_patients=['adolescent#001'], validation_patients=['adolescent#007'],
                              test_patients=['adolescent#008'], training_scenarios=['moderate'],
                              validation_scenarios=['moderate'], final_test_scenarios=['moderate'])
    selected = []
    for algorithm in algorithms:
        job = deepcopy(next(j for j in plan['jobs'] if j['algorithm'] == algorithm and j['budget']['kind'] == 'interactions'))
        horizon = 4 if algorithm.startswith('ppo') else None
        job.update(id='cpu-debug-' + algorithm, n_envs=2, horizon_steps=horizon,
                   rollout_batch=8 if horizon else None, training_replicas_per_patient=2, seed=100)
        job['budget'].update(target=16, hard_wall_cap_seconds=cap)
        if horizon:
            job['ppo'].update(minibatch_size=4, actor_epochs=1, critic_epochs=1,
                              exact_rollout_updates_at_interaction_target=2)
        else:
            job['off_policy'].update(replay_capacity=128, replay_batch_size=4,
                                     learning_starts_individual_transitions=2,
                                     gradient_updates_per_new_individual_transition=dict(numerator=1, denominator=2))
        selected.append(job)
    plan['jobs'] = selected
    plan['evaluation'].update(validation_protocol_seeds=[10000], final_test_protocol_seeds=[20000],
                              validation_burnin_days=0, validation_scored_days_per_replica=1 / 288,
                              final_test_burnin_days=0, final_test_scored_days_per_replica=1 / 288,
                              validation_schedule_interactions=16, validation_schedule_wall_seconds=60)
    plan['budget'].update(number_of_jobs=len(selected), summed_hard_wall_caps_hours=len(selected) * cap / 3600,
                          total_project_budget_usd=100,
                          allocation_usd=dict(engineering_pilot=5, core_trial_compute=70, second_gpu_confirmation=5, reserve=20),
                          hourly_rate_supplied=0, hard_cap_compute_cost=0)
    validate_plan(plan)
    return plan


def source_identity(root):
    from glucoenv.learning.provenance import source_identity as shared_identity
    return shared_identity(root)


def seal(plan):
    result = deepcopy(plan)
    result.pop('integrity', None)
    result['integrity'] = dict(algorithm='sha256', canonical_payload_sha256=digest(result))
    return result


def verify(plan):
    payload = deepcopy(plan)
    integrity = payload.pop('integrity', {})
    if integrity.get('algorithm') != 'sha256':
        raise ValueError('Unsupported manifest integrity algorithm')
    recorded = integrity.get('canonical_payload_sha256')
    if not recorded or digest(payload) != recorded:
        raise ValueError('Manifest checksum mismatch; create a new manifest instead of mutating one')
    validate_plan(payload)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--profile', choices=('engineering-pilot', 'minimal', 'full', 'report-core', 'cpu-debug'), default='minimal')
    cli.add_argument('--algorithms', nargs='+', choices=ALGORITHMS, default=None)
    cli.add_argument('--include-rescue', action='store_true')
    cli.add_argument('--include-exploratory', action='store_true')
    cli.add_argument('--wall-seconds', type=int)
    cli.add_argument('--hourly-rate', type=float)
    cli.add_argument('--currency', default='USD')
    cli.add_argument('--solver', choices=('dopri5', 'rk4'), default='rk4')
    cli.add_argument('--substeps', type=int, default=32)
    cli.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    cli.add_argument('--compile', action='store_true')
    cli.add_argument('--cpu-proof', type=Path, help='Source-bound CPU validation evidence, never a GPU qualification')
    cli.add_argument('--output', type=Path)
    cli.add_argument('--verify', type=Path)
    args = cli.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
        print('Design checksum and schema verified; this does not make its blocked jobs executable.')
        return
    if not args.output or args.output.exists():
        cli.error('Choose a new --output path; existing manifests are never overwritten')
    try:
        plan = make_plan(args.profile, args.algorithms, args.include_rescue, args.include_exploratory,
                         args.wall_seconds, args.hourly_rate, args.currency,
                         source_identity(Path(__file__).resolve().parents[1]),
                         dict(device='cuda', solver=args.solver, substeps=args.substeps, dtype=args.dtype, compile=args.compile))
        if args.cpu_proof:
            from experiments.learning_study import apply_cpu_proof
            plan = apply_cpu_proof(plan, args.cpu_proof)
    except ValueError as error:
        cli.error(str(error))
    plan['created_at_utc'] = datetime.now(timezone.utc).isoformat()
    plan = seal(plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(output=str(args.output), readiness=plan['readiness'], jobs=len(plan['jobs']), budget=plan['budget'])))


if __name__ == '__main__':
    main()
