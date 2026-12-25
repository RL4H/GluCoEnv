"""Evaluate a verified policy on a frozen validation/test bank, without training."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from .evaluation import evaluate_policy, make_evaluation_bank, verify_bank
from .policy import export_policy, load_policy


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    cli.add_argument('--export-policy', type=Path)
    cli.add_argument('--bank', type=Path)
    cli.add_argument('--patients', help='Comma-separated held-out patients')
    cli.add_argument('--scenarios', default=None)
    cli.add_argument('--seeds', default=None)
    cli.add_argument('--split', choices=('validation', 'test'), default='test')
    cli.add_argument('--minutes', type=int, default=1440)
    cli.add_argument('--burnin-minutes', type=int, default=0)
    cli.add_argument('--device', default='cpu')
    cli.add_argument('--threads', type=int, default=1)
    cli.add_argument('--wall-cap-seconds', type=float, default=3600.)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if args.export_policy:
        if args.output or args.bank or args.patients:
            raise ValueError('Export is separate from evaluating a bank')
        print(json.dumps(export_policy(args.checkpoint, args.export_policy)))
        return 0
    if not args.output or args.threads < 1 or not math.isfinite(args.wall_cap_seconds) or args.wall_cap_seconds <= 0:
        raise ValueError('Evaluation requires a new output path, positive threads and a wall cap')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
    torch.set_num_threads(args.threads)
    began = time.perf_counter()
    policy = load_policy(args.checkpoint, args.device)
    training = tuple(policy.config.get('patients', ()))
    validation = tuple(policy.config.get('eval_patients', ()))
    if args.bank:
        if any(value is not None for value in (args.patients, args.scenarios, args.seeds)):
            raise ValueError('A frozen bank cannot be overridden with new recipes')
        bank = json.loads(args.bank.read_text())
        if bank['split'] != args.split:
            raise ValueError('Bank split differs from the requested evaluation split')
    else:
        if not args.patients:
            raise ValueError('Declare held-out patients or supply a frozen bank')
        bank = make_evaluation_bank(args.split, args.patients.split(','),
                                    (args.scenarios or 'moderate').split(','),
                                    [int(value) for value in (args.seeds or '20000').split(',')])
    seed_holdout = policy.config.get('holdout_by_protocol_seed', False)
    forbidden = validation if args.split == 'test' and not seed_holdout else ()
    forbidden_seeds = tuple(policy.config.get('eval_seeds', ())) if args.split == 'test' else ()
    if seed_holdout:
        if set(bank['patient_order']) != set(training):
            raise ValueError('A protocol-seed holdout must use the checkpoint cohort')
        training = ()
        forbidden_seeds += (policy.config['seed'],)
        forbidden_seeds += tuple(policy.config.get('batch_training_seeds', ()))
        if args.split == 'test':
            forbidden_seeds += tuple(policy.config.get('batch_validation_seeds', ()))
    verify_bank(bank, training_patients=training, forbidden_patients=forbidden,
                forbidden_protocol_seeds=forbidden_seeds)
    options = dict(device=args.device, solver=policy.config.get('solver', 'rk4'),
                   substeps=policy.config.get('substeps', 32), dtype=policy.config.get('dtype', 'float32'),
                   compile=policy.config.get('compile', False))
    result = evaluate_policy(policy, bank, args.output, env_options=options,
                             burnin_minutes=args.burnin_minutes, score_minutes=args.minutes,
                             policy_module=policy.module, policy_id=policy.metadata['checkpoint_sha256'],
                             policy_metadata=policy.metadata, max_insulin=policy.config['max_insulin'],
                             training_patients=training, forbidden_patients=forbidden,
                             forbidden_protocol_seeds=forbidden_seeds,
                             deadline=began + args.wall_cap_seconds)
    print(json.dumps(dict(status=result['status'], bank_sha256=result['bank_sha256'],
                          trace_sha256=result['trace_sha256'], output=str(args.output))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
