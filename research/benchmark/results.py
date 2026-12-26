"""Endpoint, pairing and safety calculations for new runs. Never pool reruns with the paper."""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict
import math
from pathlib import Path
from statistics import mean, stdev

from .design import BASELINES, ordered_fits, patients, schedule
from glucoenv.learning.train import _json

BANDS = dict(tir_pct='tir_70_180', tbr70_pct='tbr_below_70', tbr54_pct='tbr_below_54',
             tar180_pct='tar_above_180', tar250_pct='tar_above_250')
EVENTS = ('low40', 'low54', 'high600', 'resets')
OBJECTIVES = ('tir_pct', 'reward')
SAFETY = ('tbr70_pct', 'tbr54_pct', 'low40_per_100_days', 'resets_per_100_days', 'tar180_pct')
METRICS = (*OBJECTIVES, *SAFETY, 'tar250_pct', 'low54_per_100_days', 'high600_per_100_days',
           'mean_glucose_mg_dl', 'observed_cgm54_pct')
SOURCE = 'interstitial_glucose'


def describe(series):
    n, avg = len(series), mean(series)
    if n < 2:
        return dict(n=n, mean=avg, sd=None, lower95=None, upper95=None)
    from scipy.stats import t
    sd = stdev(series)
    margin = float(t.ppf(.975, n - 1)) * sd / math.sqrt(n)
    return dict(n=n, mean=avg, sd=sd, lower95=avg - margin, upper95=avg + margin)


def exposure_totals(rows):
    keys = ['scored_minutes', *(k[:-4] + '_minutes' for k in BANDS), *(k + '_count' for k in EVENTS)]
    return {k: sum(r[k] for r in rows) for k in keys}


def endpoint(run, e):
    m = run.metrics(e)
    _, scenarios, seeds, burn, duration = run.recipe(e)
    cfg = m['config']
    if (not cfg['deterministic_policy_requested'] or cfg['privileged_information']
            or cfg['privileged_baseline'] or not cfg['normalized_observations']):
        raise ValueError('Nonstandard observations or evaluation action')
    groups = defaultdict(list)
    for record in m['summary']['groups']:
        if record['glucose_source'] == SOURCE:
            groups[record['patient']].append(record)
    people = patients(e.cohort)
    if set(groups) != set(people):
        raise ValueError('Incomplete patient coverage')
    cgm = {r['patient']: r['time_fractions']['tbr_below_54'] for r in m['per_patient']['cgm']}
    individual = []
    header = dict(asdict(e), bank_sha256=m['bank_sha256'], burnin_minutes=burn, score_minutes=duration,
                  seed=run.cfg(e.fit).seed, fixture=bool(run.probe))
    for patient in people:
        cases = groups[patient]
        if sorted(r['scenario'] for r in cases) != sorted(scenarios):
            raise ValueError('Scenario coverage mismatch')
        for r in cases:
            if (r['replicas'] != len(seeds) or r['status'] != 'summarized' or
                    not r['observed_minutes'] == len(seeds) * duration == r['reward_samples'] * 5):
                raise ValueError('Exposure mismatch')
        minutes = len(cases) * duration * len(seeds)
        row = dict(header, patient=patient, scored_minutes=minutes,
                   mean_glucose_mg_dl=mean(r['mean_glucose_mg_dl'] for r in cases),
                   observed_cgm54_pct=100 * cgm[patient],
                   reward=mean(r['observed_undiscounted_reward_sum'] / len(seeds) for r in cases))
        for name, band in BANDS.items():
            count = sum(round(r['time_fractions'][band] * r['observed_minutes']) for r in cases)
            row[name[:-4] + '_minutes'] = count
            row[name] = 100 * count / minutes
        for name in EVENTS:
            count = sum(r['terminal_intervals'] if name == 'resets' else r['excursion_counts'][name]
                        for r in cases)
            row[name + '_count'] = count
            row[name + '_per_100_days'] = 144000 * count / minutes
        individual.append(row)
    values = {key: mean(r[key] for r in individual) for key in METRICS}
    reported = m['equal_patient_weighted'][SOURCE]
    if (not all(math.isfinite(v) for v in values.values()) or
            not math.isclose(values['reward'], reported['mean_scored_undiscounted_return'], abs_tol=1e-9)
            or any(not math.isclose(values[k], 100 * reported['time_fractions'][v], abs_tol=1e-10)
                   for k, v in BANDS.items())):
        raise ValueError('Patient reconstruction disagrees with simulator')
    return dict(header, evaluation_seconds=m['elapsed_wall_seconds'],
                **values, **exposure_totals(individual)), individual


def safety_failures(candidate, control):
    a, b = exposure_totals(candidate), exposure_totals(control)
    if a['scored_minutes'] != b['scored_minutes']:
        raise ValueError('Unequal exposure')
    counts = ('tbr70_minutes', 'tbr54_minutes', 'low40_count', 'resets_count')
    failed = [key for key, name in zip(SAFETY, counts) if a[name] > b[name]]
    if (a['tar180_minutes'] - b['tar180_minutes']) * 100 > a['scored_minutes']:
        failed.append('tar180_pct')
    return failed


def compare(candidate, controls, *, confirm):
    """Select the strongest matched control separately for each efficacy endpoint."""
    a = sorted(candidate, key=lambda r: r['seed'])
    seeds = [r['seed'] for r in a]
    if not a or len(set(seeds)) != len(a) or set(controls) != set(BASELINES):
        raise ValueError('Need unique training pairs and all three controls')
    references = {k: sorted(controls[k], key=lambda r: r['seed']) for k in BASELINES}
    rows = [*a, *(r for group in references.values() for r in group)]
    for key in ('cohort', 'phase', 'bank_sha256', 'score_minutes', 'burnin_minutes', 'scored_minutes'):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f'Unmatched {key}')
    for ref in references.values():
        if [r['seed'] for r in ref] != seeds:
            raise ValueError('Unmatched training seeds')
    outcomes = {}
    for key in OBJECTIVES:
        reference = max(BASELINES, key=lambda k: mean(r[key] for r in references[k]))
        b = references[reference]
        failed = safety_failures(a, b)
        paired = {k: describe([x[k] - y[k] for x, y in zip(a, b)]) for k in METRICS}
        wins = sum(x[key] > y[key] for x, y in zip(a, b))
        base, diff = mean(r[key] for r in b), paired[key]['mean']
        outcomes[key] = dict(reference=reference, reference_mean=base, paired=paired,
                             relative_gain=diff / abs(base) if base else None, positive_pairs=wins,
                             safety_failures=failed,
                             passed=diff > 0 and not failed and (not confirm or wins == len(a)))
    return outcomes


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r['study'], r['phase'], r['cohort'], r['rule']][r['method']].append(r)
    summaries, decisions = [], []
    for (study, phase, cohort, rule), table in groups.items():
        for method, records in table.items():
            head = dict(study=study, phase=phase, cohort=cohort, rule=rule, method=method,
                        fixture=records[0]['fixture'], n=len(records))
            result = dict(head)
            for metric in METRICS:
                stats = describe([r[metric] for r in records])
                result.update({f'{metric}_{k}': v for k, v in stats.items() if k != 'n'})
            summaries.append(result)
            if method in BASELINES:
                continue
            refs = table
            if study == 'online-cost':
                refs = groups.get(('long', phase, cohort, rule), {})
            expected = {e.seed for e in schedule() if (e.study, e.phase, e.cohort, e.rule, e.method)
                        == (study, phase, cohort, rule, method)}
            seeds = {r['seed'] for r in records}
            controls = {k: [r for r in refs.get(k, []) if r['seed'] in seeds] for k in BASELINES}
            decision = dict(head, seeds=sorted(seeds))
            if len(records) != len(expected) or any(len(b) != len(records) for b in controls.values()):
                decision['status'] = 'incomplete paired seeds or controls'
            else:
                outcomes = compare(records, controls, confirm=phase in ('test', 'stress'))
                decision.update(endpoints=outcomes, status='tracking' if phase == 'confirm' else 'complete')
                if study in ('II', 'III'):
                    gains = [x['relative_gain'] for x in outcomes.values()]
                    decision['score'] = min(gains) if None not in gains else None
                    decision['both_passed'] = all(x['passed'] for x in outcomes.values())
            decisions.append(decision)
    return summaries, decisions


def write_csv(path, records):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(run, endpoints, target):
    """Require every requested endpoint. Missing scores cannot become a smaller sample."""
    target = Path(target)
    rows, people, costs = [], [], {}
    for e in endpoints:
        row, individuals = endpoint(run, e)
        rows.append(row)
        people.extend(individuals)
    for job in ordered_fits(endpoints):
        fit = run.load(job)
        costs[job.key] = dict(fit=job.key, elapsed_seconds=fit['elapsed_seconds'],
                              group_result=fit['result'], batch_row=fit['row'],
                              checkpoint_sha256=fit['checkpoint']['sha256'])
    summaries, decisions = summarize(rows)
    target.mkdir(parents=True, exist_ok=False)
    for name, records in (('endpoints', rows), ('patients', people), ('summary', summaries),
                          ('costs', list(costs.values()))):
        write_csv(target / f'{name}.csv', records)
    _json(target / 'decisions.json', decisions)
