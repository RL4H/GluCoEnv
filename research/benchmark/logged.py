"""Study I fixed datasets, prefix training and frozen CrossQ cost fitting."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from glucoenv.learning.candidates import COST, CrossQSACAgent
from glucoenv.learning.checkpoint import read_checkpoint
from glucoenv.learning.costs import CostCritic, FrozenCrossQ, RerankedPolicy
from glucoenv.learning.evaluation import evaluate_policy, make_evaluation_bank
from glucoenv.learning.offline import IQL, FlowQLearner, MODEL, Planner
from glucoenv.learning.policy import file_hash
from glucoenv.learning.provenance import continuation_identity, source_identity
from glucoenv.learning.replay import ReplayBuffer
from glucoenv.learning.task import normalized_to_insulin
from glucoenv.learning.train import _json

from .design import protocol


def replay_from(donor, cfg):
    """Reject a mismatched donor, an overwritten ring or an incomplete chronological prefix."""
    path = Path(donor['checkpoint']['path'])
    if donor['status'] != 'completed' or donor['interactions'] != cfg.total_transitions:
        raise ValueError('Incomplete donor')
    checked = read_checkpoint(path, expected_config=asdict(cfg),
                              expected_source=continuation_identity(source_identity()), mmap=True)
    if donor['checkpoint']['sha256'] != checked['manifest']['sha256']:
        raise ValueError('Unexpected donor checkpoint')
    payload = checked['payload']
    logged = payload['replay']
    n = cfg.total_transitions
    if (not n == logged['size'] == logged['pointer'] < logged['capacity']
            or cfg.replay_capacity != logged['capacity'] or logged['version'] != 1
            or payload['agent']['algorithm'] != cfg.algorithm):
        raise ValueError('Incomplete chronological replay')
    shape, data = tuple(logged['obs_shape']), logged['data']
    if shape != (12, 2) or set(data) != set(ReplayBuffer.keys):
        raise ValueError('Unexpected public observation contract')
    for key, values in data.items():
        expected = (n, *shape) if key in ('obs', 'next_obs') else (n, 1)
        dtype = torch.bool if key == 'terminated' else torch.float32
        if values.shape != expected or values.dtype != dtype:
            raise ValueError(f'Invalid replay column {key}')
    return data, payload['agent']


def sample(data, indices):
    return {key: column.index_select(0, indices) for key, column in data.items()}


def model_rows(prefix, device):
    # Withhold one rotating observation per block to avoid selecting the same patients.
    stride = MODEL['audit_every_n_rows']
    blocks = torch.arange((prefix + stride - 1) // stride, device=device)
    audit = blocks * stride + blocks.remainder(stride)
    return audit[audit < prefix]


def model_update(planner, optimizer, data, cfg, generator, available):
    stride = MODEL['audit_every_n_rows']
    draws = torch.randint(available, (MODEL['members'], cfg.replay_batch_size),
                          device=cfg.device, generator=generator)
    block, within = draws // (stride - 1), draws.remainder(stride - 1)
    rows = block * stride + within + (within >= block.remainder(stride))
    batches = [sample(data, r) for r in rows]
    losses = [planner.model_loss(i, batch) for i, batch in enumerate(batches)]
    support = planner.support_loss(batches[0])
    loss = torch.stack(losses).mean() + support
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return dict(loss=loss.item(), support_loss=support.item())


def prior_at(prior, planner, prefix, updates, donor_hash):
    snapshot = prior['prefixes'][str(prefix)]
    if (prior['method'] != 'iql' or prior['donor_sha256'] != donor_hash
            or snapshot['updates'] != updates or file_hash(snapshot['path']) != snapshot['sha256']):
        raise ValueError('Mismatched IQL prior or prefix')
    saved = torch.load(snapshot['path'], map_location='cpu', weights_only=True)
    for name in ('actor', 'value'):
        getattr(planner, name).load_state_dict(saved['learner'][name])


def fit_logged(method, cfg, donor, output, prior=None):
    """Offline policies are screened only. The reranker also retains its frozen source."""
    started = time.perf_counter()
    output.mkdir(parents=True)
    torch.set_num_threads(cfg.threads)
    logged, agent = replay_from(donor, cfg)
    device, total = cfg.device, cfg.total_transitions
    shape = tuple(agent['config']['obs_shape'])
    donor_hash = donor['checkpoint']['sha256']
    kind = method.split('-crossq-data')[0]
    model, cost = kind == 'iql-model', kind == 'crossq-cgm-cost'
    if (method.endswith('-crossq-data') or cost) != (cfg.algorithm == 'sac-crossq'):
        raise ValueError('Incorrect replay source for this method')
    s = protocol('cost-rerank')
    spec = s['cost']
    if cost:
        if any(spec[k] != v for k, v in COST.items()):
            raise ValueError('Cost signal mismatch')
        source = CrossQSACAgent(**dict(agent['config'], device=device))
        source.actor.load_state_dict(agent['actor'])
        source.critic.load_state_dict(agent['critic'])
        frozen = FrozenCrossQ(source, cfg.max_insulin, cfg.action_curve)
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device=device).manual_seed(cfg.seed + (11321 if model else 7919))
    config = dict(asdict(cfg), obs_shape=list(shape))
    if cost:
        learner = CostCritic(frozen, spec, device)
        interval = total
        deadline = started + spec['hard_wall_cap_seconds']
    else:
        interval = cfg.eval_interval_transitions or total
        bank = make_evaluation_bank('validation', cfg.eval_patients, cfg.eval_scenarios, cfg.eval_seeds)
        deadline = started + cfg.hard_wall_cap_seconds
        if model:
            learner = Planner(shape, cfg.hidden, config, device)
            optimizer = torch.optim.Adam((p for p in learner.parameters() if p.requires_grad), lr=cfg.lr)
            policy = module = learner
        elif kind == 'iql':
            learner = IQL(shape, config, device)
            module = learner.actor

            def policy(obs):
                actions, _, _ = module.sample(obs, deterministic=True)
                return normalized_to_insulin(actions, cfg.max_insulin, cfg.action_curve)
        elif kind == 'fql':
            learner = FlowQLearner(config, device)
            policy = module = learner.actor
        else:
            raise ValueError(method)

    dataset = {key: torch.empty_like(x, device=device) for key, x in logged.items()}
    history, previous, updates, validation = {}, 0, 0, None
    with (output / 'events.jsonl').open('x') as journal:
        for prefix in [*range(interval, total, interval), total]:
            for name, values in dataset.items():
                values[previous:prefix].copy_(logged[name][previous:prefix])
                if not torch.isfinite(values[previous:prefix]).all():
                    raise ValueError('Nonfinite donor data')
            previous = prefix
            target = max(0, prefix - cfg.learning_starts) * cfg.utd_numerator // cfg.utd_denominator
            if prefix < cfg.replay_batch_size:
                target = 0
            if model:
                prior_at(prior, learner, prefix, target, donor_hash)
                audit = model_rows(prefix, device)
                target = max(1, target // MODEL['updates_per_prior_updates']) if target else 0
            if cost and total == s['source_interactions']:
                if (target, cfg.replay_batch_size) != (spec['updates'], spec['batch_size']):
                    raise ValueError('Cost budget mismatch')
            while updates < target:
                if time.perf_counter() >= deadline:
                    raise TimeoutError('Offline training cap exceeded')
                if model:
                    stats = model_update(learner, optimizer, dataset, cfg, generator, prefix - len(audit))
                else:
                    indices = torch.randint(prefix, (cfg.replay_batch_size,), generator=generator, device=device)
                    stats = learner.update(sample(dataset, indices))
                if not all(math.isfinite(x) for x in stats.values()):
                    raise FloatingPointError('Nonfinite offline update')
                updates += 1
                print(json.dumps(dict(prefix=prefix, updates=updates, **stats)), file=journal)
            if model:
                ids = torch.linspace(0, len(audit) - 1, min(256, len(audit)), device=device).long()
                check = learner.one_step_audit(sample(dataset, audit.index_select(0, ids)))
                print(json.dumps(dict(prefix=prefix, audit=check)), file=journal)
                state = dict(planner=learner.state_dict(), optimizer=optimizer.state_dict())
            elif cost:
                state = dict(critic=learner.critic.state_dict(), target=learner.target.state_dict(),
                             optimizer=learner.optimizer.state_dict())
            else:
                state = learner.snapshot() if kind == 'iql' else learner.state_dict()
            path = output / f'prefix-{prefix}.pt'
            torch.save(dict(learner=state, generator=generator.get_state(), updates=updates), path)
            history[str(prefix)] = dict(path=str(path), sha256=file_hash(path), updates=updates)
            if not cost:
                directory = output / f'validation-{prefix}'
                result = evaluate_policy(
                    policy, bank, directory, policy_id=method, policy_module=module,
                    env_options=simulator(cfg), max_insulin=cfg.max_insulin,
                    burnin_minutes=cfg.eval_burnin_minutes, score_minutes=cfg.eval_score_minutes,
                    deadline=deadline, **cfg.validation_exclusions(),
                    policy_metadata=dict(interactions=prefix, updates=updates, donor=donor_hash))
                if result['status'] != 'complete':
                    raise RuntimeError('Incomplete offline validation')
                validation = str(directory / 'metrics.json')
    if updates < 1 or time.perf_counter() > deadline:
        raise RuntimeError('Incomplete offline budget')
    result = dict(status='completed', method=method, source_config=config,
                  donor_sha256=donor_hash, prefixes=history, checkpoint=history[str(total)],
                  final_evaluation=validation, interactions=0, dataset_size=total, updates=updates,
                  elapsed_seconds_total=time.perf_counter() - started)
    _json(output / 'result.json', result)
    return result


def simulator(cfg):
    return {name: getattr(cfg, name) for name in ('device', 'solver', 'substeps', 'dtype', 'compile')}


def reranker(cfg, result, donor):
    _, agent = replay_from(donor, cfg)
    checkpoint = result['checkpoint']
    if (result['donor_sha256'] != donor['checkpoint']['sha256']
            or file_hash(checkpoint['path']) != checkpoint['sha256']):
        raise ValueError('Frozen cost critic lineage mismatch')
    source = CrossQSACAgent(**dict(agent['config'], device=cfg.device))
    source.actor.load_state_dict(agent['actor'])
    source.critic.load_state_dict(agent['critic'])
    frozen = FrozenCrossQ(source, cfg.max_insulin, cfg.action_curve)
    spec = protocol('cost-rerank')
    learner = CostCritic(frozen, spec['cost'], cfg.device)
    state = torch.load(checkpoint['path'], map_location='cpu', weights_only=True)
    learner.critic.load_state_dict(state['learner']['critic'])
    return RerankedPolicy(frozen, learner.critic, spec['variants']['crossq-cgm-cost'], cfg.device)
