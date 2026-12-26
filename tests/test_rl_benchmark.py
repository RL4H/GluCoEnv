"""Manuscript parity and non-scored protocol checks. No ranked simulator calls."""
from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from glucoenv.learning.batched_train import preflight
from glucoenv.learning.costs import attenuation_fraction, public_cost
from glucoenv.learning.train import _make_agent
from research.benchmark.__main__ import examples
from research.benchmark.design import (
    BASELINES, COHORTS, DATA, OFFLINE, Fit, bank_for, config, evaluation_recipe, ordered_fits,
    plan, protocol, read, schedule, settings,
)
from research.benchmark.logged import model_rows
from research.benchmark.results import compare, report, safety_failures
from research.benchmark.runner import Run, groups
from research.benchmark.search import audit, ranking


def test_schedule_exact_archive_coverage():
    expected = Counter()
    for table in ('I-seeds', 'I-followup', 'II-seeds', 'III-seeds'):
        with (DATA / f'{table}.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                study = r.get('study', table.split('-')[0])
                phase = r['phase']
                if 'split' in r:
                    phase = {('development', 'validation'): 'dev', ('confirmation', 'validation'): 'confirm',
                             ('confirmation', 'test'): 'stress' if study == 'hard-stress' else 'test'}[
                                 r['phase'], r['split']]
                key = (study, phase, r['cohort'], r.get('algorithm', r.get('method')), int(r['seed']),
                       r.get('checkpoint_rule', 'final'), r['bank_sha256'])
                expected[key] += 1
    actual = Counter((e.study, e.phase, e.cohort, e.method, e.seed, e.rule, e.bank_sha256) for e in schedule())
    assert actual == expected and len(actual) == len(schedule()) == 1219
    fits = ordered_fits(schedule())
    assert Counter(f.study for f in fits) == dict(short=68, long=84, checkpoint=20,
                                                **{'cost-rerank': 2, 'online-cost': 2}, II=302, III=242)
    assert sum(config(f).total_transitions for f in fits if f.method not in OFFLINE
               and f.study not in ('II', 'III')) == 910950400
    assert len(plan(schedule())['fits']) == 720
    for fit in fits:
        assert all(fits.index(parent) < fits.index(fit) for parent in fit.dependencies)
        cfg = config(fit)
        assert cfg.device == 'cuda' and cfg.holdout_by_protocol_seed
        assert (cfg.solver, cfg.substeps, cfg.dtype, cfg.n_envs, cfg.horizon) == ('rk4-fused', 32, 'float32', 160, 128)
        assert len(cfg.patients) == 10 and cfg.patients == cfg.eval_patients == cfg.test_patients
        assert cfg.training_scenarios == ('easy', 'moderate')
        assert cfg.total_transitions == (819200 if fit.study in ('short', 'cost-rerank') else 8192000)


def test_protocol_recipe_hashes_and_isolation():
    # Recreate only the hashable scenario descriptions, with no environment rollout.
    hashes = {}
    for e in schedule():
        split, scenarios, seeds, burn, score = evaluation_recipe(e)
        key = e.cohort, split, scenarios, seeds
        if key not in hashes:
            hashes[key] = bank_for(e)['sha256']
        assert e.bank_sha256 == hashes[key]
        cfg = config(e.fit)
        assert cfg.seed not in seeds
        if e.phase in ('test', 'stress'):
            assert not set(cfg.eval_seeds).intersection(seeds)
            assert split == 'test' and burn == 1440 and len(seeds) == 4
            assert score == (10080 if e.phase == 'stress' else 2880)
        if e.phase == 'stress':
            assert scenarios == ('hard',)
            assert e.fit in {s.fit for s in schedule() if s.phase == 'test'}
    with pytest.raises(ValueError, match='registered bank'):
        bank_for(replace(schedule()[0], bank_sha256='changed'))


@pytest.mark.parametrize('study,n', [('II', 108), ('III', 32)])
def test_every_agent_and_optimizer(study, n):
    assert len(settings(study)) == n
    for (c, method), row in settings(study).items():
        cfg = config(Fit(study, 'dev', c, method, 1))
        agent = _make_agent(replace(cfg, device='cpu'), (12, 2))
        actual = json.loads(json.dumps(agent.config))
        expected = dict(row.get('agent_config', row.get('agent')))
        expected.pop('device', None)
        actual.pop('device', None)
        assert actual == expected, (c, method)
        for label, groups_ in row.get('optimizer_groups', row.get('optimizer')).items():
            opt = getattr(agent, label)
            assert len(groups_) == len(opt.param_groups)
            for want, group in zip(groups_, opt.param_groups):
                assert want == json.loads(json.dumps({k: group[k] for k in want})), (c, method, label)
    for cohort in COHORTS:
        lock = read(DATA / f'{study}-selection.json')['cohorts'][cohort]
        for phase in ('confirm', 'test', 'stress'):
            assert {e.method for e in schedule() if (e.study, e.cohort, e.phase) ==
                    (study, cohort, phase)} == set(lock['recipes'])


def test_reconstruct_search_without_test_data():
    result = audit()
    assert result['adult']['selected'] == ['ppo-c-15', 'crossq-base-100']
    assert result['adolescent']['selected'] == ['ppo-refine-01', 'spo-3']
    with pytest.raises(ValueError, match='development'):
        ranking([{'phase': 'test'}], [], [1, 2])


def test_dependencies_and_grouping():
    fit = Fit('short', 'dev', 'adult', 'iql-model', 17001)
    assert [f.method for f in fit.dependencies] == ['sac', 'iql']
    assert not fit.dependencies[0].packable
    assert replace(fit, method='fql-crossq-data').dependencies[0].method == 'sac-crossq'
    assert not replace(fit, study='checkpoint', method='ppo-feedforward').packable
    fits = ordered_fits(schedule())
    batches = list(groups(fits, 5))
    flat = [f for batch in batches for f in batch]
    assert Counter(flat) == Counter(fits)
    for i, f in enumerate(flat):
        assert all(parent in flat[:i] for parent in f.dependencies)
    assert any(len(b) == 5 and b[0].method == 'ppo-c-15' for b in batches)
    for b in batches:
        assert len({x.seed for x in b}) == len(b)
        if len(b) > 1:
            assert all(x.packable for x in b)
    with pytest.raises(ValueError, match='variants'):
        preflight([config(Fit('II', 'dev', 'adolescent', 'lag-010', 61001))])
    with pytest.raises(ValueError, match='variant'):
        replace(config(fit), variant={'kind': 'lag'}).validate()


def test_projection_cost_and_masked_successors():
    gate = protocol('attenuation')
    obs = torch.zeros((3, 12, 2))
    readings = torch.tensor([60., 95., 130.])
    obs[:, :, 0] = ((readings - 39) * (2 / 561) - 1)[:, None]
    fraction = attenuation_fraction(obs, gate['variants']['crossq-trend50'], gate['gate'])
    torch.testing.assert_close(fraction[:, 0], torch.tensor([.5, .25, 0.]))
    terminal = torch.tensor([False, False, True])[:, None]
    cost = public_cost(obs, terminal, protocol('cost-rerank')['cost'])
    torch.testing.assert_close(cost[:, 0], torch.tensor([1., 0., 1.]))
    assert model_rows(80, 'cpu').tolist() == [0, 21, 42, 63]


def test_decision_requires_matched_pairs_and_exact_margins():
    from research.benchmark.results import METRICS
    row = dict.fromkeys(METRICS, 0.)
    row.update(tir_pct=40., tir_minutes=400, reward=100., tbr70_minutes=1, tbr54_minutes=0,
               tar180_minutes=100, tar250_minutes=0, low40_count=0, low54_count=0,
               high600_count=0, resets_count=0, scored_minutes=1000, seed=1, cohort='adult',
               bank_sha256='bank', phase='test', burnin_minutes=0, score_minutes=1000)
    controls = {k: [dict(row, seed=seed) for seed in (1, 2)] for k in BASELINES}
    candidate = [dict(row, seed=1, tir_pct=43., reward=101.),
                 dict(row, seed=2, tir_pct=39., reward=101.)]
    assert compare(candidate, controls, confirm=False)['tir_pct']['passed']
    assert not compare(candidate, controls, confirm=True)['tir_pct']['passed']
    assert compare(candidate, controls, confirm=True)['reward']['passed']
    assert safety_failures([dict(row, tar180_minutes=110)], [row]) == []
    assert set(safety_failures([dict(row, tar180_minutes=111, low40_count=1)], [row])) == {
        'tar180_pct', 'low40_per_100_days'}
    controls['td3'][0]['bank_sha256'] = 'other'
    with pytest.raises(ValueError, match='bank'):
        compare(candidate, controls, confirm=True)


def test_fixture_identity_and_missing_source(tmp_path):
    r = Run(tmp_path, probe='cpu')
    with pytest.raises(ValueError, match='identity'):
        Run(tmp_path)
    assert len(examples()) == 72
    for e in examples():
        assert r.cfg(e.fit).seed != e.seed and not set(r.recipe(e)[2]).intersection(evaluation_recipe(e)[2])
    with pytest.raises(FileNotFoundError):
        r.evaluate([next(e for e in examples() if e.phase == 'test')])
    assert not (tmp_path / 'scores').exists()


def test_short_train_evaluate_report_and_tampering(tmp_path):
    r = Run(tmp_path, probe='cpu')
    rows = [e for e in examples() if e.study == 'III' and e.method == 'ppo-c-15' and e.seed == 12200001]
    assert len(rows) == 3
    r.train(rows)
    r.evaluate(rows)
    r.train(rows)
    r.evaluate(rows)
    report(r, rows, tmp_path / 'summary')
    assert len(read(tmp_path / 'summary/decisions.json')) == len(rows)
    assert all(d['status'].startswith('incomplete') for d in read(tmp_path / 'summary/decisions.json'))
    record = r.load(rows[0].fit)
    Path(record['validation']).write_text('{}')
    with pytest.raises(ValueError, match='digest'):
        r.metrics(next(e for e in rows if e.tracked))
