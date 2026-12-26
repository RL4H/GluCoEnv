"""Immutable manuscript design. Only roster identifiers enter the scheduler."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

from glucoenv.learning.evaluation import make_evaluation_bank
from glucoenv.learning.train import TrainConfig

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / 'report' / 'benchmark-tuning'
DATA = PAPER / 'analysis' / 'data'
COHORTS = ('adult', 'adolescent')
PHASES = ('dev', 'confirm', 'test', 'stress')
STUDIES = ('short', 'long', 'checkpoint', 'hard-stress', 'attenuation',
           'cost-rerank', 'online-cost', 'II', 'III')
OFFLINE = ('iql', 'iql-model', 'fql', 'iql-crossq-data', 'fql-crossq-data', 'crossq-cgm-cost')
BASELINES = ('ppo-feedforward', 'sac', 'td3')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(None)
def protocol(study):
    if study in ('short', 'long'):
        return read(DATA / f'I-{study}-protocol.json')
    if study == 'II':
        return read(DATA / 'II-protocol.json')
    if study == 'hard-stress':
        study = 'depth-stress'
    return read(HERE / f'{study}-protocol.json')


@lru_cache(None)
def settings(study):
    records = read(DATA / f'{study}-settings.json')
    return {(r['cohort'], r['method']): r for r in records}


@dataclass(frozen=True, order=True)
class Fit:
    study: str
    phase: str
    cohort: str
    method: str
    seed: int

    @property
    def key(self):
        return f'{self.study}/{self.phase}/{self.cohort}/{self.method}/{self.seed}'

    @property
    def dependencies(self):
        if self.method not in OFFLINE:
            return ()
        crossq = self.method.endswith('-crossq-data') or self.method == 'crossq-cgm-cost'
        donor = replace(self, study='short', method='sac-crossq' if crossq else 'sac')
        if self.method == 'iql-model':
            return donor, replace(donor, method='iql')
        return (donor,)

    @property
    def packable(self):
        # Short donors need the entire replay. Replication needs the best full checkpoint.
        c = config(self)
        return (self.method not in OFFLINE and self.study != 'checkpoint'
                and not (self.study == 'short' and self.method == 'sac' and self.phase == 'dev')
                and c.algorithm in BASELINES and not c.variant)


@dataclass(frozen=True)
class Endpoint(Fit):
    rule: str
    bank_sha256: str

    @property
    def fit(self):
        phase = 'dev' if self.phase == 'dev' else 'confirm'
        study, method = self.study, self.method
        if study == 'hard-stress':
            study = 'long'
        if study in ('attenuation', 'cost-rerank') and method != 'crossq-cgm-cost':
            study = 'short'
            if method.startswith('crossq-'):
                method = 'sac-crossq'
        return Fit(study, phase, self.cohort, method, self.seed)

    @property
    def tracked(self):
        return self.phase in ('dev', 'confirm') and self.study not in ('attenuation', 'cost-rerank')


@lru_cache(None)
def schedule():
    with (HERE / 'schedule.csv').open(newline='') as stream:
        return tuple(Endpoint(**dict(r, seed=int(r['seed']))) for r in csv.DictReader(stream))


def ordered_fits(endpoints):
    order = {}

    def add(fit):
        if fit not in order:
            for parent in fit.dependencies:
                add(parent)
            order[fit] = None

    for endpoint in endpoints:
        add(endpoint.fit)
    return list(order)


def patients(cohort):
    if cohort not in COHORTS:
        raise ValueError('Unknown cohort')
    return tuple(f'{cohort}#{i:03}' for i in range(1, 11))


def config(fit):
    """Resolve the frozen training config or the source config of a logged-data fit."""
    if fit.method in OFFLINE:
        return config(fit.dependencies[0])
    names = patients(fit.cohort)
    if fit.study in ('II', 'III'):
        row = settings(fit.study)[fit.cohort, fit.method]
        cfg = dict(row.get('training_config', row.get('training')))
        recipe = row.get('recipe', row.get('resolved_method'))
        if recipe == {'kind': 'ppo', 'residual': True}:
            recipe = {'kind': 'residual'}
        cfg.update(variant=recipe or None)
        start = {'II': (71001, 72001), 'III': (12300001, 12400001)}[fit.study][fit.phase == 'confirm']
        cfg.update(eval_seeds=(start, start + 1))
    else:
        p = protocol(fit.study)
        cfg = dict(p['training'])
        cfg['training_scenarios'] = cfg.pop('scenarios')
        cfg.pop('screening_seeds')
        cfg.pop('confirmation_seeds')
        val = p['validation']
        cfg.update(algorithm=fit.method, eval_seeds=val['seeds'], eval_scenarios=val['scenarios'],
                   eval_burnin_minutes=val['burnin_minutes'], eval_score_minutes=val['score_minutes'],
                   eval_interval_transitions=val['interval_transitions'])
        override = p.get('method_variants', {}).get(fit.method)
        if override:
            cfg.update(override['overrides'], algorithm=override['algorithm'])
    cfg.update(patients=names, eval_patients=names, test_patients=names, seed=fit.seed,
               holdout_by_protocol_seed=True)
    for key in ('training_scenarios', 'eval_scenarios', 'eval_seeds'):
        cfg[key] = tuple(cfg[key])
    train = TrainConfig(**cfg)
    train.validate()
    return train


def evaluation_recipe(endpoint):
    """Return the split, scenario list, protocol seeds, burn-in and scored minutes."""
    if endpoint.tracked:
        c = config(endpoint.fit)
        return 'validation', c.eval_scenarios, c.eval_seeds, c.eval_burnin_minutes, c.eval_score_minutes
    if endpoint.study in ('attenuation', 'cost-rerank'):
        p = protocol(endpoint.study)
        phase = p['development' if endpoint.phase == 'dev' else 'confirmation']
        val = p['evaluation']
        seeds, split = phase['protocol_seeds'], phase['split']
    elif endpoint.study == 'III':
        val = protocol('II')[endpoint.phase]
        start = 12500001 if endpoint.phase == 'test' else 12600001
        seeds, split = range(start, start + 4), 'test'
    else:
        val = protocol(endpoint.study)['test' if endpoint.study == 'hard-stress' else endpoint.phase]
        seeds, split = val['seeds'], 'test'
    return split, tuple(val['scenarios']), tuple(seeds), val['burnin_minutes'], val['score_minutes']


def bank_for(endpoint):
    split, scenarios, seeds, _, _ = evaluation_recipe(endpoint)
    bank = make_evaluation_bank(split, patients(endpoint.cohort), scenarios, seeds)
    if bank['sha256'] != endpoint.bank_sha256:
        raise ValueError(f'Scenario bank differs from the registered bank for {endpoint.key}')
    return bank


def plan(endpoints):
    return dict(fits=[dict(**asdict(fit), dependencies=[job.key for job in fit.dependencies],
                           packable=fit.packable, source_training=asdict(config(fit)))
                      for fit in ordered_fits(endpoints)],
                scores=[dict(**asdict(row), source=row.fit.key, evaluation=evaluation_recipe(row))
                        for row in endpoints])
