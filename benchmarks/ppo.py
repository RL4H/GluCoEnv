"""Reproducible end-to-end vectorized PPO timing, without learning-quality claims.

Timing includes rollout collection, device normalization/GAE and real optimizer
updates. Evaluation/logging are explicit workload switches. CUDA wall times are
synchronized; phase timings measure host submission and include synchronization
only where the algorithm itself requires it (e.g. KL early stopping).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return value


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device', default='cpu')
    cli.add_argument('--patient', default='adolescent#001')
    cli.add_argument('--n-env', '--n-envs', dest='n_env', type=positive, default=2)
    cli.add_argument('--n-step', type=positive, default=32)
    cli.add_argument('--updates', type=positive, default=3)
    cli.add_argument('--warmup-updates', type=nonnegative, default=1)
    cli.add_argument('--repetitions', type=positive, default=3)
    cli.add_argument('--batch-size', type=positive, default=1024)
    cli.add_argument('--pi-epochs', type=positive, default=5)
    cli.add_argument('--vf-epochs', type=positive, default=5)
    cli.add_argument('--solver', choices=('dopri5', 'rk4'), default='dopri5')
    cli.add_argument('--substeps', type=positive, default=32)
    cli.add_argument('--dtype', choices=('float32', 'float64'), default='float32', help='patient solver precision; policy/rollout buffers use float32')
    cli.add_argument('--compile', action='store_true')
    cli.add_argument('--eval-interval', type=nonnegative, default=0, help='zero excludes evaluation from this workload')
    cli.add_argument('--eval-timesteps', type=positive, default=288)
    cli.add_argument('--log-interval', type=nonnegative, default=0, help='zero excludes CSV serialization from this workload')
    cli.add_argument('--seed', type=nonnegative, default=0)
    cli.add_argument('--threads', type=positive, default=1)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return cli


def run_worker(args):
    import numpy as np
    import torch
    from glucoenv import T1DEnv
    from glucoenv.agent.ppo.ppo import PPO
    from glucoenv.utils.utils import Yaml2Args
    import yaml
    from benchmarks.throughput import metadata

    if args.compile and not args.warmup_updates:
        raise ValueError('Compiled steady-state timing requires at least one untimed warmup update')
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback is performed')
    source_root = Path(__file__).resolve().parents[1]
    with (source_root / 'glucoenv/agent/ppo/config.yaml').open() as stream:
        base = yaml.safe_load(stream)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    samples = []
    for repetition in range(args.repetitions):
        torch.manual_seed(args.seed + repetition)
        np.random.seed(args.seed + repetition)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='glucoenv-ppo-') as experiment:
            options = dict(env=[args.patient], n_env=args.n_env, obs_type='past_history',
                           scenario='moderate', device=str(device), solver=args.solver,
                           substeps=args.substeps, dtype=getattr(torch, args.dtype), compile=args.compile,
                           seed=args.seed + repetition)
            env = T1DEnv.make(env_type='train', **options)
            eval_env = T1DEnv.make(env_type='eval', **options)
            config = dict(base, n_step=args.n_step, batch_size=args.batch_size,
                          n_pi_epochs=args.pi_epochs, n_vf_epochs=args.vf_epochs,
                          eval_interval=args.eval_interval, eval_timesteps=args.eval_timesteps,
                          log_interval=args.log_interval, reset_interval=0, verbose=False,
                          experiment_dir=experiment)
            trainer = PPO(Yaml2Args(config), env, eval_env, str(device))
            synchronize()
            initialization_seconds = time.perf_counter() - started
            per_update = args.n_env * args.n_step
            began = time.perf_counter()
            if args.warmup_updates:
                trainer.learn(per_update * args.warmup_updates)
            synchronize()
            warmup_seconds = time.perf_counter() - began
            start_count = trainer.interactions
            start_timings = len(trainer.update_timings)
            allocated_before = None
            if device.type == 'cuda':
                allocated_before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            synchronize()
            began = time.perf_counter()
            trainer.learn(per_update * args.updates)
            synchronize()
            seconds = time.perf_counter() - began
            transitions = trainer.interactions - start_count
            if transitions != per_update * args.updates:
                raise RuntimeError('Measured PPO did not collect the requested transition count')
            if not all(torch.isfinite(parameter).all().item() for parameter in trainer.policy.parameters()):
                raise RuntimeError('Nonfinite trained policy')
            if not torch.isfinite(trainer._last_obs).all().item():
                raise RuntimeError('Nonfinite rollout observations')
            logged_metrics = trainer.training_logs.detach().cpu().tolist()
            if not args.eval_interval:
                logged_metrics[6] = None
            if not np.isfinite([value for value in logged_metrics if value is not None]).all():
                raise RuntimeError('Nonfinite PPO optimization metrics')
            peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
            samples.append(dict(
                repetition=repetition, seed=args.seed + repetition,
                initialization_seconds=initialization_seconds, warmup_seconds=warmup_seconds,
                seconds=seconds, transitions=transitions, transitions_per_second=transitions / seconds,
                updates=args.updates, update_timings=trainer.update_timings[start_timings:],
                last_training_metrics=logged_metrics,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                cuda_allocated_before_measurement_bytes=allocated_before,
                peak_cuda_allocated_bytes=peak,
                peak_cuda_increment_bytes=peak - allocated_before if peak is not None else None,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
            ))
            del trainer, env, eval_env
    cuda = {}
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        cuda = dict(name=properties.name, total_memory_bytes=properties.total_memory,
                    capability=[properties.major, properties.minor], runtime=torch.version.cuda)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != 'worker'}
    return dict(
        schema_version=1, status='passed', config=config,
        workload='real PPO rollout + GAE + actor/value optimizer updates',
        correctness_scope='Finite trained policy, rollout observations and optimization metrics; exact collected transition count. Does not establish policy convergence or learning equivalence.',
        phase_timing_kind='host wall/submission seconds; CUDA kernels are synchronized only around each full timed repetition',
        repetition_state='Fresh model/environments per repetition; measured training continues after warmup.',
        evaluation_included=bool(args.eval_interval), logging_included=bool(args.log_interval),
        policy_dtype='float32', patient_dtype=args.dtype, cuda=cuda, samples=samples,
        metadata=metadata(SimpleNamespace(**vars(args), backend='glucoenv'), source_root),
        summary=dict(median_seconds=statistics.median(sample['seconds'] for sample in samples),
                     median_transitions_per_second=statistics.median(sample['transitions_per_second'] for sample in samples),
                     min_seconds=min(sample['seconds'] for sample in samples),
                     max_seconds=max(sample['seconds'] for sample in samples)),
        notes=['The legacy clipped-Gaussian policy is retained; this benchmark is not evidence of optimal PPO learning behavior.',
               'Adaptive KL early stopping and finite-loss checks intentionally synchronize once per minibatch.',
               'Zero evaluation/log intervals describe a different workload from evaluation-inclusive training; compare only like-for-like configurations.'],
    )


def main(argv=None):
    args = parser().parse_args(argv)
    from benchmarks.throughput import write_result
    if not args.worker:
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        environment.setdefault('XDG_CACHE_HOME', '/tmp/glucoenv-benchmark-cache')
        environment.setdefault('MPLCONFIGDIR', '/tmp/glucoenv-benchmark-cache/matplotlib')
        environment.setdefault('MPLBACKEND', 'Agg')
        command = [sys.executable, '-m', 'benchmarks.ppo', *(argv if argv is not None else sys.argv[1:]), '--worker']
        return subprocess.run(command, env=environment).returncode
    try:
        result = run_worker(args)
    except Exception as error:
        result = dict(schema_version=1, status='failed', error_type=type(error).__name__, error=str(error))
        write_result(args.output, result)
        print(json.dumps(result), file=sys.stderr)
        return 1
    write_result(args.output, result)
    print(json.dumps(dict(status='passed', output=str(args.output), **result['summary'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
