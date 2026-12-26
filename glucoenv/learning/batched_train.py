"""Train independent feedforward PPO, SAC or TD3 fits on one vectorized simulator.

    python -m glucoenv.learning.batched_train --configs rows.json --output NEW_DIR

The input is a JSON list of TrainConfig objects, one per independently seeded
fit. Use --preflight to check the group before allocating the policies.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import signal
import threading
import time

import torch

from .batch_memory import check_batch_memory
from .batched_offpolicy import BatchedOffPolicy
from .batched_ppo import BatchedPPO
from .batched_replay import BatchedReplay
from .batched_rollout import BatchedRollout, ReplayRollout
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluation import evaluate_policy, make_evaluation_bank
from .policy import _write_policy, file_hash
from .provenance import canonical_hash, continuation_identity, source_identity
from .task import normalized_to_insulin
from .train import TrainConfig, _json, _resolve_checkpoint, _resume_charged_elapsed


def _validate_row(agent, row, cfg, output, bank, source, deadline):
    model = agent.export(row)

    def policy(obs):
        return normalized_to_insulin(model.act(obs, deterministic=True), cfg.max_insulin, cfg.action_curve)

    steps = agent.interactions
    result = evaluate_policy(
        policy, bank, output, env_options=dict(device=cfg.device, solver=cfg.solver, substeps=cfg.substeps,
                                               dtype=cfg.dtype, compile=cfg.compile),
        burnin_minutes=cfg.eval_burnin_minutes, score_minutes=cfg.eval_score_minutes,
        policy_module=model.actor, max_insulin=cfg.max_insulin, deadline=deadline,
        **cfg.validation_exclusions(),
        policy_id=f'{cfg.algorithm}-row{row}-step{steps}',
        policy_metadata=dict(source_identity=source, config_sha256=canonical_hash(asdict(cfg)),
                             interactions=steps, updates=agent.updates))
    if result['status'] != 'complete':
        raise RuntimeError('Incomplete validation bank')
    return result['equal_patient_weighted']


def _group(configs, cuda_graphs):
    rows = tuple(TrainConfig(**c) if isinstance(c, dict) else c for c in configs)
    if not rows:
        raise ValueError('Empty policy batch')
    first = rows[0]
    if first.algorithm not in ('ppo-feedforward', 'sac', 'td3'):
        raise ValueError('Expected ppo-feedforward, sac or td3')
    if first.solver not in ('rk4', 'rk4-fused') or first.dtype != 'float32' or first.compile:
        raise ValueError('Packed simulation requires fixed RK4, float32 and compile=False')
    on_policy = first.algorithm == 'ppo-feedforward'
    schedule = ('algorithm', 'device', 'n_envs', 'solver', 'substeps', 'dtype', 'compile', 'hidden',
                'max_insulin', 'action_curve', 'total_transitions', 'hard_wall_cap_seconds', 'threads', 'checkpoint_interval_updates',
                'checkpoint_interval_seconds', 'checkpoint_keep_recent', 'eval_interval_transitions')
    if on_policy:
        schedule += ('horizon', 'epochs', 'minibatch_size')
    else:
        schedule += ('lr', 'replay_capacity', 'replay_batch_size', 'learning_starts', 'utd_numerator', 'utd_denominator')
        if first.algorithm == 'td3':
            schedule += ('actor_delay',)
    for row in rows:
        row.validate()
        if row.variant is not None:
            raise ValueError('Training variants require their own learner and cannot use this batch')
        if row.total_transitions is None or row.eval_interval_seconds or row.study_config_sha256 is not None:
            raise ValueError('Use standalone interaction-budget configs with transition-based evaluation')
        if any(getattr(row, key) != getattr(first, key) for key in schedule):
            raise ValueError(f'Group fits with matching settings {schedule}')
    training_seeds = {c.seed for c in rows}
    if any(c.holdout_by_protocol_seed and training_seeds.intersection(c.eval_seeds) for c in rows):
        raise ValueError('Protocol-seed holdout requires disjoint training and validation seeds across rows')
    block = first.horizon * first.n_envs if on_policy else first.n_envs
    if first.eval_interval_transitions % block:
        raise ValueError('Validation must align with whole PPO rollouts or replay vector steps')
    if cuda_graphs and first.solver != 'rk4-fused':
        raise ValueError('CUDA graph simulation requires rk4-fused')
    if on_policy and cuda_graphs and block % min(first.minibatch_size, block):
        raise ValueError('CUDA graphs require equal-size minibatches')
    if not on_policy:
        updates = (first.total_transitions - first.learning_starts) * first.utd_numerator // first.utd_denominator
        if first.total_transitions < first.replay_batch_size or updates < (first.actor_delay if first.algorithm == 'td3' else 1):
            raise ValueError('Budget must permit at least one post-warmup actor and critic update per policy')
    return rows, block


def preflight(configs, *, cuda_graphs=False):
    """Check compatibility and estimate memory without creating an output or a model."""
    rows, _ = _group(configs, cuda_graphs)
    return check_batch_memory(rows, cuda_graphs=cuda_graphs, dry_run=True)


def _update_due(agent, replay, cfg):
    return replay is not None and agent.credit >= cfg.utd_denominator and replay.size >= cfg.replay_batch_size


def _replay_window(agent, collector, replay, state, end_step, stop):
    """Alternate collection and updates. Read device diagnostics once per window."""
    cfg = agent.rows[0]
    sums = torch.zeros_like(agent.diagnostics)
    previous, actors = agent.updates, agent.actor_updates
    finite = torch.ones((), device=agent.device, dtype=torch.bool)
    while True:
        # A large vector step may earn many updates. Finish the debt before
        # collecting, validating or exporting, even when resuming mid-step.
        if _update_due(agent, replay, cfg):
            batch = (replay.sample(cfg.replay_batch_size) if agent.native_rng else
                     replay.sample_scheduled(cfg, agent.updates))
            sums.add_(agent.update(batch))
            agent.credit -= cfg.utd_denominator
        elif agent.interactions < end_step:
            rewards, done = collector.collect(replay)
            state['reward'].add_(rewards.sum((1, 2), dtype=torch.float64))
            state['resets'].add_(done.sum((1, 2)))
            finite.logical_and_(torch.isfinite(collector.obs).all() & torch.isfinite(collector.action).all())
        else:
            break
        if (stop() or agent.updates - previous >= 64 or
                agent.updates - state['last_saved_updates'] >= cfg.checkpoint_interval_updates):
            break
    if not (finite & torch.isfinite(sums).all() & torch.isfinite(state['reward']).all()):
        raise FloatingPointError('Nonfinite replay simulation or learner diagnostics')
    updates, actor_steps = agent.updates - previous, agent.actor_updates - actors
    metrics = []
    for row in sums.cpu().tolist():
        record = dict(critic_steps=updates, actor_steps=actor_steps, interactions=agent.interactions)
        if updates:
            for key, value in zip(agent.metrics, row):
                if not agent.sac and key in ('alpha', 'alpha_loss', 'entropy'):
                    continue
                divisor = actor_steps if key == 'actor_loss' else updates
                if divisor:
                    record[key] = value / divisor
        metrics.append(record)
    return metrics


def run_batched_training(configs, output, *, cuda_graphs=False, native_rng=False,
                         resume=None, stop_after_transitions=None):
    """Train a synchronous group. All learning budgets and interaction counts are per row."""
    started = time.perf_counter()
    rows, block = _group(configs, cuda_graphs)
    first = rows[0]
    training_seeds = {c.seed for c in rows}
    if stop_after_transitions is not None and (type(stop_after_transitions) is not int
                                                or stop_after_transitions <= 0 or stop_after_transitions % block):
        raise ValueError('Pause at a positive whole PPO rollout or replay vector step')
    device = torch.device(first.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    on_policy = first.algorithm == 'ppo-feedforward'
    configs = [asdict(row) for row in rows]
    settings = dict(engine='batched-ppo-v1' if on_policy else 'batched-replay-v1',
                    rows=configs, cuda_graphs=cuda_graphs, native_rng=native_rng,
                    hard_wall_cap_seconds=first.hard_wall_cap_seconds, wall_seconds=None)
    identity = source_identity()
    source = continuation_identity(identity)
    # Both constructors check live free memory before allocating device tensors.
    agent_type = BatchedPPO if on_policy else BatchedOffPolicy
    agent = agent_type(rows, cuda_graphs=cuda_graphs, native_rng=native_rng)
    replay = None if on_policy else BatchedReplay(first.replay_capacity, agent.config['seeds'], device)
    collector = (BatchedRollout if on_policy else ReplayRollout)(rows, agent)
    banks = [make_evaluation_bank('validation', c.eval_patients, c.eval_scenarios, c.eval_seeds)
             for c in rows]
    state = dict(last_validation=-1, evaluation_count=0, last_saved_updates=0,
                 reward=torch.zeros(agent.k, device=device, dtype=torch.float64),
                 resets=torch.zeros(agent.k, device=device, dtype=torch.long))
    prior, parent = 0., None
    if resume is not None:
        path = _resolve_checkpoint(resume)
        restored = load_checkpoint(path, agent=agent, env=collector.env, replay=replay,
                                   expected_config=settings, expected_source=source)
        prior, _ = _resume_charged_elapsed(path, restored)
        state = restored['runner_state']
        collector.restore_extra_rng(state.pop('sensor_rng'))
        parent = dict(path=str(path), sha256=restored['manifest']['sha256'])
        if agent.interactions > first.total_transitions:
            raise ValueError('Checkpoint exceeds the training budget')
        if replay is not None:
            earned = max(0, agent.interactions - first.learning_starts) * first.utd_numerator
            if (agent.interactions % block or replay.size != min(agent.interactions, replay.capacity)
                    or replay.pointer != agent.interactions % replay.capacity
                    or earned != agent.credit + agent.updates * first.utd_denominator):
                raise ValueError('Replay checkpoint counters do not match the training schedule')
    deadline = started + first.hard_wall_cap_seconds - prior
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    _json(output / 'config.json', settings)
    _json(output / 'run-manifest.json', dict(source_identity=identity, parent=parent, banks=banks,
                                             rng=agent.config['rng'], policies=agent.k, memory_plan=agent.memory_plan))
    checkpoint = None
    recent = []
    last_save = time.perf_counter()
    phases = dict(collection=0., optimization=0., evaluation=0., checkpoint=0., interleaved_training=0.)
    handlers, interrupted = {}, []

    def elapsed():
        return prior + time.perf_counter() - started

    def event(kind, **values):
        with (output / 'events.jsonl').open('a') as stream:
            record = dict(event=kind, updates=agent.updates, interactions_per_policy=agent.interactions,
                          elapsed_seconds_total=elapsed(), **values)
            stream.write(json.dumps(record, allow_nan=False) + '\n')

    def save():
        nonlocal checkpoint, last_save
        if (checkpoint and checkpoint['interactions_per_policy'] == agent.interactions
                and checkpoint['updates'] == agent.updates):
            return
        start = time.perf_counter()
        name = f'update-{agent.updates:08d}.pt'
        if not on_policy:
            name = f'step-{agent.interactions:012d}-' + name
        path = output / 'checkpoints' / name
        state['last_saved_updates'] = agent.updates
        info = save_checkpoint(
            path, agent=agent, env=collector.env, replay=replay, config=settings, source_identity=source,
            runner_state=dict(state, sensor_rng=collector.extra_rng()),
            budget_state=dict(elapsed_seconds_total=elapsed(), hard_wall_cap_seconds=first.hard_wall_cap_seconds,
                              wall_target_seconds=None))
        _json(path.with_name(path.name + '.charge.json'), dict(checkpoint_sha256=info['sha256'],
                                                              elapsed_seconds_total=elapsed(),
                                                              saved_wall_time_ns=time.time_ns()))
        checkpoint = dict(path=str(path), sha256=info['sha256'], updates=agent.updates,
                          interactions_per_policy=agent.interactions)
        _json(output / 'checkpoint.json', checkpoint, replace_existing=True)
        event('checkpoint', checkpoint=checkpoint)
        # Own only periodic checkpoints published by this attempt. Keep every
        # validation point, and never prune a resume parent's files.
        if state['last_validation'] != agent.interactions:
            recent.append((path, info['sha256']))
        if len(recent) > first.checkpoint_keep_recent:
            old, digest = recent.pop(0)
            manifest = old.with_name(old.name + '.manifest.json')
            charge = old.with_name(old.name + '.charge.json')
            if (file_hash(old) == digest and json.loads(manifest.read_text())['sha256'] == digest
                    and json.loads(charge.read_text())['checkpoint_sha256'] == digest):
                for item in (old, manifest, charge):
                    item.unlink()
                event('pruned_periodic_checkpoint', path=str(old), sha256=digest)
        last_save = time.perf_counter()
        phases['checkpoint'] += last_save - start

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def request_stop(signum, frame):
        interrupted.append(signal.Signals(signum).name)

    initial_interactions = agent.interactions
    policies = []
    status, reason = 'incomplete', None
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, request_stop)
        while True:
            steps = agent.interactions
            if interrupted or time.perf_counter() >= deadline:
                reason = interrupted[0] if interrupted else 'wall_cap'
                break
            pending = _update_due(agent, replay, first)
            final = steps == first.total_transitions and not pending
            due = steps == 0 or final or (first.eval_interval_transitions and steps % first.eval_interval_transitions == 0)
            if due and not pending and state['last_validation'] != steps:
                start = time.perf_counter()
                try:
                    for i, (row, bank) in enumerate(zip(rows, banks)):
                        if interrupted:
                            break
                        folder = output / f'row-{i:03d}' / f'validation-{steps:012d}'
                        metrics = _validate_row(agent, i, row, folder, bank, source, deadline)
                        event('validation', row=i, metrics=metrics, output=str(folder))
                except TimeoutError:
                    reason = 'wall_cap'
                    break
                finally:
                    phases['evaluation'] += time.perf_counter() - start
                if interrupted:
                    reason = interrupted[0]
                    break
                state['last_validation'] = steps
                state['evaluation_count'] += 1
                save()
            if final:
                save()
                params = agent.actor_weights()
                for i, cfg in enumerate(configs):
                    actor = dict(algorithm=agent.algorithm, config=agent.config['rows'][i],
                                 actor={key: tensor[i] for key, tensor in params.items()})
                    exported = dict(cfg, batch_row=i, batch_rng=agent.config['rng'])
                    if rows[i].holdout_by_protocol_seed:
                        exported.update(batch_training_seeds=sorted(training_seeds),
                                        batch_validation_seeds=sorted({s for c in rows for s in c.eval_seeds}))
                    policies.append(_write_policy(actor, output / f'row-{i:03d}' / 'policy.pt',
                                                  exported, source, checkpoint['sha256']))
                if time.perf_counter() < deadline:
                    status, reason = 'completed', 'interaction_target_reached'
                else:
                    reason = 'wall_cap'
                break
            if not pending and stop_after_transitions is not None and steps >= stop_after_transitions:
                reason = 'stop_after_transitions'
                break
            if (agent.updates - state['last_saved_updates'] >= first.checkpoint_interval_updates or
                    (first.checkpoint_interval_seconds and time.perf_counter() - last_save >= first.checkpoint_interval_seconds)):
                save()
            if interrupted or time.perf_counter() >= deadline:
                continue
            sync()
            start = time.perf_counter()
            if replay is not None:
                end_step = min(steps + 64 * block, first.total_transitions)
                if stop_after_transitions:
                    end_step = min(end_step, stop_after_transitions)
                if pending and due:
                    # Finish exactly this validation point before collecting.
                    end_step = steps
                elif first.eval_interval_transitions:
                    interval = first.eval_interval_transitions
                    end_step = min(end_step, steps + interval - steps % interval)
                boundary = deadline
                if first.checkpoint_interval_seconds:
                    boundary = min(boundary, last_save + first.checkpoint_interval_seconds)
                metrics = _replay_window(agent, collector, replay, state, end_step,
                                         lambda: interrupted or time.perf_counter() >= boundary)
                sync()
                duration = time.perf_counter() - start
                phases['interleaved_training'] += duration
                event('replay_window', rows=metrics, replay_size=replay.size, utd_credit=agent.credit,
                      training_seconds=duration)
                continue
            rollout = collector.collect()
            state['reward'].add_(rollout['rewards'].sum((0, 2, 3), dtype=torch.float64))
            state['resets'].add_(rollout['terminated'].sum((0, 2, 3)))
            sync()
            middle = time.perf_counter()
            metrics = agent.update(rollout)
            sync()
            end = time.perf_counter()
            phases['collection'] += middle - start
            phases['optimization'] += end - middle
            event('update', rows=metrics, collection_seconds=middle-start, optimization_seconds=end-middle)
        save()
    except Exception as exc:
        event('failure', error=repr(exc))
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    total = elapsed()
    transitions = (agent.interactions - initial_interactions) * agent.k
    training = phases['collection'] + phases['optimization'] + phases['interleaved_training']
    result = dict(status=status, reason=reason, config_sha256=canonical_hash(settings), checkpoint=checkpoint,
                  policies=policies, parent=parent, interactions_per_policy=agent.interactions,
                  evaluation_count_per_policy=state['evaluation_count'], cumulative_reward=state['reward'].tolist(),
                  resets=state['resets'].tolist(), elapsed_seconds_total=total, attempt_seconds=total-prior,
                  attempt_transitions=transitions, attempt_phase_seconds=phases,
                  training_transitions_per_second=transitions / training if training else 0.,
                  end_to_end_transitions_per_second=transitions / (total - prior))
    if replay is not None:
        result.update(critic_updates_per_policy=agent.updates, actor_updates_per_policy=agent.actor_updates,
                      replay_size_per_policy=replay.size, utd_credit=agent.credit)
    _json(output / 'result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true', help='Print a memory plan without starting training')
    parser.add_argument('--cuda-graphs', action='store_true')
    parser.add_argument('--native-rng', action='store_true', help='Match native sampling order per fit')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-after-transitions', type=int)
    args = parser.parse_args(argv)
    rows = json.loads(args.configs.read_text())
    if not isinstance(rows, list) or not rows:
        parser.error('Provide a nonempty list of training configurations')
    if args.preflight:
        try:
            plan = preflight(rows, cuda_graphs=args.cuda_graphs)
        except (TypeError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps(plan, indent=2))
        return 2 if plan['fits'] is False else 0
    if args.output is None:
        parser.error('--output is required for training')
    torch.set_num_threads(TrainConfig(**rows[0]).validate().threads)
    try:
        result = run_batched_training(rows, args.output, cuda_graphs=args.cuda_graphs, native_rng=args.native_rng,
                                      resume=args.resume, stop_after_transitions=args.stop_after_transitions)
    except MemoryError as exc:
        parser.error(str(exc))
    except torch.cuda.OutOfMemoryError:
        parser.error('CUDA allocation failed despite the estimate. Use fewer policies or a larger free GPU.')
    print(json.dumps(result, allow_nan=False))
    return 0 if result['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
