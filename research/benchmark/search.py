"""Reconstruct Study II proposals and promotions from the two- and five-seed screens.

This audit deliberately has no path to confirmation scores in the ranking functions.
The rerun scheduler uses the resulting published settings even if fresh rankings differ.
"""
from __future__ import annotations

import csv
from itertools import zip_longest
import math

from .design import BASELINES, COHORTS, DATA, HERE, read, settings
from .results import BANDS, EVENTS, METRICS, compare

GRID = dict(clip=[.1, .2, .3], epochs=[3, 5, 10], entropy_coef=[0., .0001, .001, .01],
            gamma=[.98, .99, .995, .999], gae_lambda=[.90, .95, .97, .99])
BASE = dict(lr=.0003, clip=.2, epochs=5, entropy_coef=.001, gamma=.99, gae_lambda=.95)
SEEDS = tuple(range(61001, 61006))


def bounded(rate):
    return min(max(.3 * BASE['lr'], rate), 3 * BASE['lr'])


def initial():
    from scipy.stats import qmc
    for point in qmc.Sobol(6, scramble=True, seed=63019).random_base2(4)[:12]:
        yield dict(lr=float(BASE['lr'] * .3 * 10**point[0]),
                   **{k: values[int(x * len(values))] for (k, values), x in zip(GRID.items(), point[1:])})


def refine(first, second):
    for factor in (.8, 1.25):
        yield dict(first, lr=bounded(first['lr'] * factor))
    for key in ('gamma', 'gae_lambda'):
        values = GRID[key]
        i = values.index(first[key])
        j = values.index(second[key] if first[key] != second[key] else BASE[key])
        yield dict(first, **{key: values[i + (1 if j >= i else -1)]})


def local(anchor):
    for key in ('clip', 'entropy_coef', 'epochs', 'lr', 'gae_lambda', 'gamma'):
        if key == 'lr':
            levels = [bounded(anchor[key] * factor) for factor in (.8, 1.25)]
        else:
            values = GRID[key]
            distances = {v: abs(values.index(v) - values.index(anchor[key])) for v in values}
            levels = sorted((v for v in values if v != anchor[key]), key=distances.get)
            if key in ('gamma', 'gae_lambda'):
                levels = [v for v in levels if distances[v] == 1]
        for level in levels:
            yield dict(anchor, **{key: level})


def single(anchors):
    for batch in zip_longest(*(local(x) for x in anchors)):
        yield from (x for x in batch if x is not None)


def joint(anchors):
    from scipy.stats import qmc
    lo, hi = .60, 1.67
    for i, point in enumerate(qmc.Sobol(6, scramble=True, seed=63411).random_base2(8)):
        x = anchors[i % len(anchors)].copy()
        x['lr'] = bounded(x['lr'] * math.exp(math.log(lo) + point[0] * math.log(hi / lo)))
        for key, u in zip(GRID, point[1:]):
            if u >= .5:
                levels = sorted({a[key] for a in anchors} - {x[key]})
                levels = levels or [v for v in GRID[key] if v != x[key]]
                x[key] = levels[int((u - .5) * 2 * len(levels))]
        yield x


def ranking(rows, names, seeds):
    """Rank complete paired development sets by both gates, relative gain and worst TIR."""
    if any(r['phase'] != 'dev' for r in rows):
        raise ValueError('Only development endpoints may enter the screen')
    samples = {name: [r for r in rows if r['method'] == name and r['seed'] in seeds]
               for name in (*BASELINES, *names)}
    for name, sample in samples.items():
        if sorted(r['seed'] for r in sample) != list(seeds):
            raise ValueError(f'Incomplete development pairs for {name}')
    refs = {k: samples[k] for k in BASELINES}
    results = []
    for name in names:
        outcomes = compare(samples[name], refs, confirm=False)
        passed = all(v['passed'] for v in outcomes.values())
        score = min(v['relative_gain'] for v in outcomes.values())
        worst = min(r['tir_pct'] for r in samples[name])
        results.append((not passed, -score, -worst, name))
    return [entry[-1] for entry in sorted(results)]


def proposals(rows):
    """Generate exactly the admitted 12 + 4 + 12 + 16 nonbaseline PPO settings."""
    recipes = {}

    def add(label, options, count):
        i = 0
        for option in options:
            if option == BASE or option in recipes.values():
                continue
            i += 1
            recipes[f'ppo-{label}-{i:02}'] = option
            if i == count:
                return
        raise ValueError(f'Insufficient distinct {label} proposals')

    def leaders(n):
        return [recipes[k] for k in ranking(rows, recipes, SEEDS[:2])[:n]]

    add('sobol', initial(), 12)
    add('refine', refine(*leaders(2)), 4)
    add('b', single([*leaders(2), BASE]), 12)
    add('c', joint([*leaders(3), BASE]), 16)
    return recipes


def audit():
    """Read development rows only, check every proposal, cost target and locked entrant."""
    counts = {'seed', 'score_minutes', 'burnin_minutes', 'scored_minutes',
              *(k[:-4] + '_minutes' for k in BANDS), *(k + '_count' for k in EVENTS)}
    with (DATA / 'II-seeds.csv').open(newline='') as stream:
        rows = []
        for record in csv.DictReader(stream):
            if record['phase'] != 'dev':
                continue
            for key in record:
                if key in METRICS:
                    record[key] = float(record[key])
                elif key in counts:
                    record[key] = int(record[key])
            rows.append(record)
    calibration = read(HERE / 'cost-budgets.json')
    n = sum(r['transitions'] for r in calibration['runs'])
    rates = [sum(r[k] for r in calibration['runs']) / n for k in calibration['labels']]
    if rates != calibration['rates'] or n != 2 * 80 * 20480:
        raise ValueError('Adolescent calibration history mismatch')
    outcomes = {}
    for cohort in COHORTS:
        dev = [r for r in rows if r['cohort'] == cohort]
        table = {key: v for (c, key), v in settings('II').items() if c == cohort}
        recipes = proposals(dev)
        for method, expected in {**recipes, 'ppo-feedforward': BASE}.items():
            if any(table[method]['training_config'][k] != value for k, value in expected.items()):
                raise ValueError(f'Unexpected proposal {cohort} {method}')
        two = ranking(dev, recipes, SEEDS[:2])[:2]
        tuned = ranking(dev, two, SEEDS)[0]
        variants = {k for k, v in table.items() if v['recipe']}
        for method in variants:
            row = table[method]
            if row['algorithm'] == 'ppo-feedforward':
                if any(row['training_config'][k] != x for k, x in recipes[tuned].items()):
                    raise ValueError('Challenger does not inherit the selected PPO settings')
                if row['recipe']['kind'] in ('lag', 'cspo') and row['recipe']['budgets'] != rates:
                    raise ValueError('Constraint budget mismatch')
        order = ranking(dev, sorted(set(table) - set(BASELINES)), SEEDS[:2])
        challenger = next(k for k in order if k in variants)
        extended = sorted(set(two + order[:2] + [tuned, challenger]))
        if set(extended) != {r['method'] for r in dev if r['seed'] > SEEDS[1]} - set(BASELINES):
            raise ValueError('Unexpected five-seed extensions')
        final = ranking(dev, extended, SEEDS)
        selected = [next(k for k in final if k in family) for family in (recipes, variants)]
        lock = read(DATA / 'II-selection.json')['cohorts'][cohort]
        if selected != [lock['tuned'], lock['challenger']]:
            raise ValueError('Selection differs from the historical lock')
        outcomes[cohort] = dict(ppo_settings=1 + len(recipes), extended=extended, selected=selected)
    return outcomes
