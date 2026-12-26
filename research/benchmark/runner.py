"""Replay the locked design with independent fits, immutable receipts and explicit scoring."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import time

import torch

from glucoenv.learning.batch_memory import check_batch_memory
from glucoenv.learning.batched_train import preflight, run_batched_training
from glucoenv.learning.costs import MeasuredPolicy
from glucoenv.learning.evaluation import evaluate_policy, make_evaluation_bank
from glucoenv.learning.policy import export_policy, file_hash, load_policy
from glucoenv.learning.provenance import canonical_hash, continuation_identity, source_identity
from glucoenv.learning.train import _json, run_training

from .design import (DATA, HERE, OFFLINE, bank_for, config, evaluation_recipe, ordered_fits,
                     patients, protocol, read)
from .logged import fit_logged, reranker, simulator


def probe_config(cfg, device):
    """Small correctness fixture with a separate namespace for every random stream."""
    return replace(cfg, device=device, solver='rk4-fused' if device == 'cuda' else 'rk4',
                   seed=40000000 + cfg.seed, eval_seeds=(70000001,), eval_scenarios=('moderate',),
                   eval_score_minutes=10, eval_burnin_minutes=0, eval_interval_transitions=80,
                   total_transitions=160, n_envs=20, horizon=4, hard_wall_cap_seconds=300,
                   epochs=2, minibatch_size=40, replay_capacity=200, learning_starts=20,
                   replay_batch_size=16, utd_denominator=20, checkpoint_keep_recent=2)


def checked_file(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f'Artifact digest mismatch for {path}')
    return Path(path)


def bind(path, record):
    """Publish once. A rerun may reuse only an identical lock."""
    if path.exists():
        if canonical_hash(record) != canonical_hash(read(path)):
            raise ValueError(f'Run identity mismatch at {path}. Use a separate output root.')
    else:
        _json(path, record)


def groups(fits, width):
    """Keep the same algorithm, schedule, cohort and phase in each group."""
    if width < 1:
        raise ValueError('Width must be positive')
    buckets = {}
    for fit in fits:
        key = (fit.study, fit.phase, fit.cohort, fit.method)
        buckets.setdefault(key, []).append(fit)
    for jobs in buckets.values():
        size = width if jobs[0].packable else 1
        for i in range(0, len(jobs), size):
            yield jobs[i:i + size]


def resources(output, configs, graphs):
    """Include measured host and disk availability beside the per-device estimate."""
    plan = admission(configs, graphs)
    free = shutil.disk_usage(output).free
    meminfo = Path('/proc/meminfo')
    host = None
    if meminfo.exists():
        host = next((int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()
                     if line.startswith('MemAvailable:')), None)
    # Check for at least the next snapshot and its temporary copy. Full-run
    # retention depends on progress, validation frequency and the number of attempts.
    snapshot = plan['replay_bytes'] + plan['estimated_model_bytes'] + (64 << 20) * len(configs)
    plan.update(host_available_bytes=host, disk_free_bytes=free, snapshot_estimate_bytes=snapshot)
    if free < 2 * snapshot or (host is not None and host < 2 * snapshot):
        plan['fits'] = False
    return plan


def admission(configs, graphs):
    """Live memory checks for packed fits and the reference implementations."""
    if len(configs) > 1:
        return preflight(configs, cuda_graphs=graphs)
    cfg = configs[0]
    if cfg.algorithm in ('ppo-feedforward', 'sac', 'td3') and not cfg.variant:
        return check_batch_memory(configs, dry_run=True)
    # Bound the larger reference learners using the base replay/rollout sizes plus
    # additional model and activation space. These jobs are never packed.
    base = 'ppo-feedforward' if cfg.algorithm.startswith('ppo') else 'sac'
    estimate = check_batch_memory([replace(cfg, algorithm=base, variant=None)], dry_run=True)
    extra = 512 * 1024**2
    estimate.update(algorithm=cfg.algorithm, variant_reserve_bytes=extra)
    estimate['estimated_total_bytes'] += extra
    if 'budget_bytes' in estimate:
        estimate['fits'] = estimate['estimated_total_bytes'] <= estimate['budget_bytes']
    return estimate


class Run:
    def __init__(self, output, *, probe=None, graphs=False):
        self.root = Path(output).resolve()
        self.probe, self.graphs = probe, graphs
        if self.root.is_relative_to(HERE) or self.root.is_relative_to(DATA.parent.parent):
            raise ValueError('Use a separate results directory')
        if probe not in (None, 'cuda', 'cpu') or (graphs and probe == 'cpu'):
            raise ValueError('Invalid probe device or graph mode')
        self.root.mkdir(parents=True, exist_ok=True)
        inputs = sorted([*HERE.glob('*.py'), *HERE.glob('*.json'), HERE / 'schedule.csv',
                         *DATA.glob('*-settings.json'), *DATA.glob('*-protocol.json'),
                         *DATA.glob('*-selection.json')])
        self.identity = dict(schema=1, probe_device=probe,
                             code=continuation_identity(source_identity()),
                             inputs={p.name: file_hash(p) for p in inputs})
        bind(self.root / 'design-lock.json', self.identity)

    def cfg(self, fit):
        cfg = config(fit)
        return probe_config(cfg, self.probe) if self.probe else cfg

    def recipe(self, row):
        if not self.probe:
            return evaluation_recipe(row)
        split, scenarios, _, _, _ = evaluation_recipe(row)
        seed = 70000001 if row.tracked else 80000000 + ('dev', 'test', 'stress').index(row.phase) + 1
        return split, ('moderate',) if row.tracked else scenarios, (seed,), 0, 10

    def bank(self, row):
        if not self.probe:
            return bank_for(row)
        split, scenarios, seeds, _, _ = self.recipe(row)
        return make_evaluation_bank(split, patients(row.cohort), scenarios, seeds)

    def receipt(self, fit):
        return self.root / 'fits' / fit.key / 'receipt.json'

    def load(self, fit):
        record = read(self.receipt(fit))
        if record['fit'] != fit.key or record['config'] != canonical_hash(asdict(self.cfg(fit))):
            raise ValueError(f'Wrong fit identity for {fit.key}')
        return record

    def _publish(self, fit, cfg, attempt, result, index=None):
        record = dict(fit=fit.key, config=canonical_hash(asdict(cfg)),
                      checkpoint=result['checkpoint'], result=str(attempt / 'result.json'),
                      elapsed_seconds=result['elapsed_seconds_total'], row=index)
        if index is not None:
            folder = attempt / f'row-{index:03d}'
            record['policy'] = result['policies'][index]
            validation = folder / f'validation-{cfg.total_transitions:012d}' / 'metrics.json'
        else:
            validation = result['final_evaluation']
            if fit.method not in OFFLINE:
                record['policy'] = export_policy(result['checkpoint']['path'], attempt / 'policy.pt')
                if fit.study == 'checkpoint':
                    record['best-validation'] = export_policy(result['best_validation_checkpoint'],
                                                              attempt / 'best-validation.pt')
        if validation:
            record.update(validation=str(validation), validation_sha256=file_hash(validation))
        record['result_sha256'] = file_hash(record['result'])
        path = self.receipt(fit)
        path.parent.mkdir(exist_ok=True, parents=True)
        bind(path, record)

    def _result(self, fit):
        record = self.load(fit)
        return read(checked_file(record['result'], record['result_sha256']))

    def train(self, endpoints, *, width=1, resume=False, dry=False):
        pending = []
        for fit in ordered_fits(endpoints):
            if self.receipt(fit).exists():
                self._result(fit)
            else:
                pending.append(fit)
        for batch in groups(pending, width):
            cfgs = [self.cfg(fit) for fit in batch]
            memory = resources(self.root, cfgs, self.graphs)
            print(json.dumps(dict(group=[f.key for f in batch], memory=memory)), flush=True)
            if memory['fits'] is False:
                raise MemoryError('Insufficient headroom. Split this group or choose a larger GPU.')
            if not dry:
                self._train_group(batch, cfgs, resume, memory)

    def _train_group(self, batch, cfgs, resume, memory):
        packed = len(batch) > 1
        key = dict(fits=[job.key for job in batch], packed=packed,
                   graphs=packed and self.graphs, native_rng=packed)
        folder = self.root / 'training' / canonical_hash(key)
        folder.mkdir(parents=True, exist_ok=True)
        for f in batch:
            directory = self.receipt(f).parent
            directory.mkdir(parents=True, exist_ok=True)
            bind(directory / 'group.json', key)
        bind(folder / 'group.json', key)
        attempts = sorted(folder.glob('attempt-*'))
        parent = None
        if attempts:
            latest = attempts[-1]
            if (latest / 'result.json').exists():
                result = read(latest / 'result.json')
                if result['status'] == 'completed':
                    for i, (f, cfg) in enumerate(zip(batch, cfgs)):
                        self._publish(f, cfg, latest, result, i if packed else None)
                    return
            if not resume or batch[0].method in OFFLINE:
                raise RuntimeError(f'Existing incomplete attempt {latest}. Inspect it before resuming.')
            parent = latest / 'checkpoint.json'
            if not parent.is_file():
                raise RuntimeError('No verified continuation checkpoint')
        attempt = folder / f'attempt-{len(attempts) + 1:04d}'
        _json(folder / f'admission-{len(attempts) + 1:04d}.json', memory)
        if packed:
            result = run_batched_training(cfgs, attempt, resume=parent, native_rng=True,
                                          cuda_graphs=self.graphs)
        elif batch[0].method in OFFLINE:
            sources = [self._result(job) for job in batch[0].dependencies]
            result = fit_logged(batch[0].method, cfgs[0], sources[0], attempt,
                                sources[1] if len(sources) > 1 else None)
        else:
            result = run_training(cfgs[0], attempt, resume=parent)
        if result['status'] != 'completed':
            raise RuntimeError(f'Incomplete attempt {attempt}. See result.json.')
        for i, (fit, cfg) in enumerate(zip(batch, cfgs)):
            self._publish(fit, cfg, attempt, result, i if packed else None)

    def _policy(self, row, record, cfg):
        if row.method == 'crossq-cgm-cost':
            wrapper = reranker(cfg, self._result(row.fit), self._result(row.fit.dependencies[0]))
            return wrapper, wrapper.original, record['checkpoint']['sha256']
        entry = record['best-validation' if row.rule == 'best-validation' else 'policy']
        loaded = load_policy(checked_file(entry['path'], entry['sha256']), cfg.device)
        if any(canonical_hash(loaded.config[k]) != canonical_hash(v) for k, v in asdict(cfg).items()):
            raise ValueError('Policy does not match scheduled training configuration')
        policy = loaded
        if row.study == 'attenuation' and row.method.startswith('crossq-'):
            spec = protocol(row.study)
            policy = MeasuredPolicy(loaded, spec['variants'][row.method], spec['gate'], cfg.device)
        return policy, loaded.module, entry['sha256']

    def score_dir(self, row):
        return self.root / 'scores' / row.key / row.rule.replace(' ', '-')

    def evaluate(self, endpoints):
        # Precommit the source identities for every requested score before drawing any bank.
        records = {r: self.load(r.fit) for r in endpoints if not r.tracked}
        for row, record in records.items():
            out = self.score_dir(row)
            out.mkdir(parents=True, exist_ok=True)
            bind(out / 'source.json', dict(endpoint=asdict(row), fit=canonical_hash(record)))
        for row, record in records.items():
            folder = self.score_dir(row)
            if (folder / 'receipt.json').exists():
                self.metrics(row)
                continue
            cap = 1800
            if row.study == 'cost-rerank':
                phase = 'development' if row.phase == 'dev' else 'confirmation'
                cap = protocol(row.study)['evaluation'][f'{phase}_wall_cap_seconds']
            deadline = time.perf_counter() + cap
            cfg = self.cfg(row.fit)
            torch.set_num_threads(cfg.threads)
            policy, module, digest = self._policy(row, record, cfg)
            _, _, seeds, burn, score = self.recipe(row)
            blocked = (cfg.seed, *cfg.eval_seeds)
            if set(blocked).intersection(seeds):
                raise ValueError('Evaluation seed overlaps training or tracking')
            output = folder / 'evaluation'
            result = evaluate_policy(
                policy, self.bank(row), output, env_options=simulator(cfg),
                burnin_minutes=burn, score_minutes=score, policy_id=row.method, policy_module=module,
                max_insulin=cfg.max_insulin, forbidden_protocol_seeds=blocked,
                policy_metadata=dict(fit=row.fit.key, artifact_sha256=digest, rule=row.rule),
                deadline=deadline)
            if result['status'] != 'complete':
                raise RuntimeError(f'Incomplete endpoint {row.key}')
            _json(folder / 'receipt.json', dict(sha256=file_hash(output / 'metrics.json'),
                                               artifact_sha256=digest))

    def metrics(self, row):
        record = self.load(row.fit)
        if row.tracked:
            path = checked_file(record['validation'], record['validation_sha256'])
        else:
            folder = self.score_dir(row)
            if read(folder / 'source.json') != dict(endpoint=asdict(row), fit=canonical_hash(record)):
                raise ValueError('Evaluation source does not match the locked model')
            path = checked_file(folder / 'evaluation' / 'metrics.json', read(folder / 'receipt.json')['sha256'])
        result = read(path)
        split, _, _, burn, score = self.recipe(row)
        expected = self.bank(row)['sha256'] if self.probe else row.bank_sha256
        if (result['status'] != 'complete' or result['coverage']['status'] != 'complete'
                or result['bank_sha256'] != expected
                or (result['config']['split'], result['config']['burnin_minutes'],
                    result['config']['score_minutes']) != (split, burn, score)):
            raise ValueError(f'Incomplete or mismatched measurement for {row.key}')
        return result
