"""Run with python -m research.benchmark from the repository root."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .design import COHORTS, PHASES, STUDIES, ordered_fits, plan, schedule
from .paper import reproduce
from .results import report
from .runner import Run


def parser():
    cli = argparse.ArgumentParser(description='GluCoEnv manuscript benchmark and tuning study')
    commands = cli.add_subparsers(dest='command', required=True)
    paper = commands.add_parser('paper', help='check archived measurements and regenerate all tables and plots')
    paper.add_argument('--output', type=Path, required=True)
    paper.add_argument('--pdf', action='store_true', help='also typeset three times with XeLaTeX')
    smoke = commands.add_parser('probe', help='exercise all method families on small, disjoint fixtures')
    smoke.add_argument('--output', type=Path, required=True)
    smoke.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    for name, help_text in (
        ('plan', 'list the frozen fit and scoring design'),
        ('preflight', 'check pending groups against live GPU memory'),
        ('train', 'run the requested source fits and their dependencies'),
        ('evaluate', 'score the specified immutable models'),
        ('summarize', 'check and summarize all requested new scores'),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument('--study', choices=STUDIES)
        p.add_argument('--phase', choices=PHASES)
        p.add_argument('--cohort', choices=COHORTS)
        p.add_argument('--method', help='exact identifier from schedule.csv')
        p.add_argument('--seed', type=int, help='training seed')
        p.add_argument('--output', type=Path, required=name != 'plan',
                       help='run directory, or optional JSON filename for plan')
        if name == 'summarize':
            p.add_argument('--target', type=Path, required=True, help='new report directory')
        if name == 'train':
            p.add_argument('--resume', action='store_true', help='continue a paused online attempt')
    for p in (smoke, commands.choices['train'], commands.choices['preflight']):
        p.add_argument('--width', type=int, default=1, help='maximum compatible independent fits per group')
        p.add_argument('--cuda-graphs', action='store_true', help='graphs for groups of two or more')
    return cli


def examples():
    """Minimize duplicate work while exercising the whole path including transfers."""
    selected = {}
    for row in schedule():
        if row.study in ('II', 'III'):
            if row.phase != 'dev' or row.method not in (
                    'ppo-c-15', 'spo-1', 'lag-010', 'cspo-010', 'crossq-wn-50',
                    'skip-ppo', 'wide-ppo', 'spo-parent', 'ppo-refine-01'):
                continue
        if row.study == 'checkpoint' and row.method != 'ppo-feedforward':
            continue
        if row.study == 'hard-stress':
            continue
        if row.study in ('short', 'long') and row.phase != 'dev':
            continue
        if row.study == 'short' and row.method in ('iql', 'fql', 'iql-model', 'sac-crossq', 'sac'):
            if row.cohort != 'adult':
                continue
        key = (row.study, row.method, row.rule, row.phase)
        if row.study in ('short', 'long'):
            key = row.method
        selected.setdefault(key, row)
    # A paired reference, Tuned PPO, two different held-out fixtures and a second
    # matched seed exercise batched exports, summary statistics and decision rules.
    extra = [r for r in schedule() if r.study == 'III' and r.phase != 'dev'
             and r.cohort == 'adult' and r.seed <= 12200002 and r.method != 'spo-parent']
    return [*selected.values(), *extra]


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == 'paper':
        reproduce(args.output, pdf=args.pdf)
        return
    if args.command == 'probe':
        run = Run(args.output, probe=args.device, graphs=args.cuda_graphs)
        selected = examples()
        run.train(selected, width=args.width)
        run.evaluate(selected)
        report(run, selected, args.output / 'probe-report')
        print(f'Probe completed for {len(selected)} fixtures on {args.device}')
        return
    selected = [row for row in schedule() if all(getattr(args, name) in (None, getattr(row, name))
                for name in ('study', 'phase', 'cohort', 'method', 'seed'))]
    if not selected:
        cli.error('No manuscript records match this filter')
    fits = ordered_fits(selected)
    print(f'{len(fits)} source fits and {len(selected)} score records')
    if args.command == 'plan':
        print('Fits by study', dict(Counter(f.study for f in fits)))
        if args.output:
            with args.output.open('x') as stream:
                json.dump(plan(selected), stream, indent=2, allow_nan=False)
        return
    run = Run(args.output, graphs=getattr(args, 'cuda_graphs', False))
    if args.command in ('train', 'preflight'):
        run.train(selected, width=args.width, resume=getattr(args, 'resume', False),
                  dry=args.command == 'preflight')
    elif args.command == 'evaluate':
        run.evaluate(selected)
    elif args.command == 'summarize':
        report(run, selected, args.target)


if __name__ == '__main__':
    main()
