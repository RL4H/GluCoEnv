"""Simglucose multicore patient baseline with a per-minute vector-environment RPC.

Each spawned worker owns a fixed patient partition. Every one-minute outer step
sends one command to each worker and receives all 13 patient state variables.
This deliberately measures online interaction overhead, rather than amortizing
one IPC over a whole trajectory. Run through --reference-python to isolate the
native Simglucose dependency environment from PyTorch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import platform
import resource
import signal
import statistics
import subprocess
import sys
import time


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return number


def positive_float(value):
    number = float(value)
    if number <= 0 or not __import__('math').isfinite(number):
        raise argparse.ArgumentTypeError('must be finite and positive')
    return number


def partition_indices(n_envs, workers):
    """Contiguous, balanced partitions; no missing, duplicated or idle indices."""
    if n_envs < 1 or workers < 1 or workers > n_envs:
        raise ValueError('require 1 <= workers <= n_envs')
    quotient, remainder = divmod(n_envs, workers)
    partitions, begin = [], 0
    for worker in range(workers):
        end = begin + quotient + (worker < remainder)
        partitions.append(list(range(begin, end)))
        begin = end
    return partitions


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reference-python', default='/workspace/.venvs/simglucose/bin/python')
    cli.add_argument('--workers', type=positive, default=1)
    cli.add_argument('--n-envs', type=positive, default=8)
    cli.add_argument('--steps', type=positive, default=100)
    cli.add_argument('--warmup', type=nonnegative, default=5)
    cli.add_argument('--repetitions', type=positive, default=3)
    cli.add_argument('--threads', type=positive, default=1, help='BLAS/OpenMP threads per worker')
    cli.add_argument('--seed', type=nonnegative, default=0)
    cli.add_argument('--patient', default='adolescent#001')
    cli.add_argument('--patients', nargs='+', help='optional subject names cycled across global environment indices')
    cli.add_argument('--timeout', type=positive_float, default=300., help='seconds allowed for each RPC batch, including initialization')
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return cli


def _usage():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_scale = 1 if sys.platform == 'darwin' else 1024
    current_rss = None
    if sys.platform.startswith('linux'):
        try:
            current_rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, IndexError):
            pass
    return dict(pid=os.getpid(), process_cpu_seconds=time.process_time(),
                lifetime_peak_rss_bytes=usage.ru_maxrss * rss_scale, current_rss_bytes=current_rss)


def _native_worker(connection, indices, names, seed):
    """Only this worker imports the independent reference simulator."""
    try:
        import numpy as np
        from simglucose.patient.t1dpatient import T1DPatient, Action
        patients = [T1DPatient.withName(names[index], random_init_bg=False, seed=seed + index)
                    for index in indices]
        actions = [Action(CHO=0., insulin=float(p._params.u2ss * p._params.BW / 6000)) for p in patients]
        integrator = patients[0]._odesolver._integrator
        connection.send(dict(kind='ready', indices=indices, initial_states=np.stack([p.state.copy() for p in patients]),
                             solver='scipy.integrate.ode dopri5', rtol=float(integrator.rtol), atol=float(integrator.atol),
                             usage=_usage()))
        step = 0
        while True:
            command, requested_step = connection.recv()
            if command == 'stop':
                return
            if command == 'stats':
                usage = _usage()
                usage.update(patient_minutes=[float(p.t) for p in patients],
                             solvers_successful=all(p._odesolver.successful() for p in patients))
                connection.send(dict(kind='stats', step=step, usage=usage))
                continue
            if command != 'step' or requested_step != step + 1:
                raise RuntimeError(f'Invalid worker protocol step: {command}, {requested_step}, current={step}')
            for patient, action in zip(patients, actions):
                patient.step(action)
            step += 1
            connection.send(dict(kind='step', step=step, indices=indices,
                                 states=np.stack([p.state.copy() for p in patients])))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:
        try:
            connection.send(dict(kind='error', error_type=type(error).__name__, error=str(error)))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class PatientPool:
    def __init__(self, names, workers, seed=0, timeout=300.):
        self.names, self.timeout, self.step_index = names, timeout, 0
        self.partitions = partition_indices(len(names), workers)
        self.processes, self.connections = [], []
        self.responses = []
        context = mp.get_context('spawn')
        try:
            for worker, indices in enumerate(self.partitions):
                parent, child = context.Pipe(duplex=True)
                process = context.Process(target=_native_worker, args=(child, indices, names, seed),
                                          name=f'simglucose-{worker}')
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            self.ready = self._receive('ready')
            for partition, ready in zip(self.partitions, self.ready):
                if ready['indices'] != partition:
                    raise RuntimeError('Worker initialization returned an incorrect patient partition')
        except BaseException:
            self.close()
            raise

    def _receive(self, expected):
        deadline = time.monotonic() + self.timeout
        remaining = set(self.connections)
        results = {}
        while remaining:
            available = wait(remaining, timeout=max(0., deadline - time.monotonic()))
            if not available:
                raise TimeoutError(f'Simglucose worker {expected} RPC exceeded {self.timeout}s')
            for connection in available:
                try:
                    message = connection.recv()
                except EOFError as error:
                    raise RuntimeError('Simglucose worker exited before returning its response') from error
                if message.get('kind') == 'error':
                    raise RuntimeError(f"Worker {message.get('error_type')}: {message.get('error')}")
                if message.get('kind') != expected:
                    raise RuntimeError(f'Expected worker response {expected}, got {message.get("kind")}')
                results[connection] = message
                remaining.remove(connection)
        return [results[connection] for connection in self.connections]

    def advance(self):
        self.step_index += 1
        for connection in self.connections:
            connection.send(('step', self.step_index))
        self.responses = self._receive('step')
        for partition, response in zip(self.partitions, self.responses):
            if response['step'] != self.step_index or response['indices'] != partition:
                raise RuntimeError('Lost, duplicated or misassigned patient transition')

    def stats(self):
        for connection in self.connections:
            connection.send(('stats', self.step_index))
        responses = self._receive('stats')
        if any(response['step'] != self.step_index for response in responses):
            raise RuntimeError('Worker transition counts differ')
        for response in responses:
            usage = response['usage']
            if not usage['solvers_successful'] or any(abs(value - self.step_index) > 1e-9 for value in usage['patient_minutes']):
                raise RuntimeError('Native solver failed or did not advance every patient by one minute per step')
        return [response['usage'] for response in responses]

    def states(self):
        import numpy as np
        values = np.empty((len(self.names), 13), dtype=np.float64)
        for response in self.responses:
            values[response['indices']] = response['states']
        return values

    def close(self):
        for connection in self.connections:
            try:
                connection.send(('stop', self.step_index))
            except (EOFError, BrokenPipeError, OSError):
                pass
        for connection in self.connections:
            connection.close()
        for process in self.processes:
            process.join(timeout=2.)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.)
            if process.is_alive():
                process.kill()
                process.join(timeout=2.)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def run_worker(args):
    import numpy as np
    import simglucose
    names = args.patients or [args.patient]
    names = [names[index % len(names)] for index in range(args.n_envs)]
    partition_indices(args.n_envs, args.workers)
    started = time.perf_counter()
    with PatientPool(names, args.workers, seed=args.seed, timeout=args.timeout) as pool:
        init_seconds = time.perf_counter() - started
        started = time.perf_counter()
        pool.advance()
        cold_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(args.warmup):
            pool.advance()
        warmup_seconds = time.perf_counter() - started
        samples = []
        for repetition in range(args.repetitions):
            before = pool.stats()
            parent_cpu_started = time.process_time()
            started = time.perf_counter()
            for _ in range(args.steps):
                pool.advance()
            seconds = time.perf_counter() - started
            parent_cpu_seconds = time.process_time() - parent_cpu_started
            after = pool.stats()
            parent_usage = _usage()
            state = pool.states()
            if state.shape != (args.n_envs, 13) or not np.isfinite(state).all():
                raise RuntimeError('Nonfinite or missing native patient states')
            workers_cpu = [last['process_cpu_seconds'] - first['process_cpu_seconds']
                           for first, last in zip(before, after)]
            transitions = args.n_envs * args.steps
            current_rss = [parent_usage['current_rss_bytes']] + [usage['current_rss_bytes'] for usage in after]
            samples.append(dict(
                repetition=repetition, seconds=seconds, transitions=transitions,
                transitions_per_second=transitions / seconds,
                simulated_patient_minutes_per_second=transitions / seconds,
                parent_process_cpu_seconds=parent_cpu_seconds,
                worker_process_cpu_seconds=workers_cpu,
                total_process_cpu_seconds=parent_cpu_seconds + sum(workers_cpu),
                parent_usage=parent_usage, workers_usage=after,
                sum_process_lifetime_peak_rss_bytes=parent_usage['lifetime_peak_rss_bytes'] + sum(item['lifetime_peak_rss_bytes'] for item in after),
                snapshot_total_rss_bytes=sum(current_rss) if all(value is not None for value in current_rss) else None,
                worker_steps_completed=pool.step_index,
            ))
        final_states = pool.states().tolist()
        expected_steps = 1 + args.warmup + args.steps * args.repetitions
        if pool.step_index != expected_steps:
            raise RuntimeError('Unexpected total native transition count')
        solver = {key: pool.ready[0][key] for key in ('solver', 'rtol', 'atol')}
    versions = {name: importlib.metadata.version(name) for name in ('simglucose', 'numpy', 'scipy')}
    reference_root = Path(simglucose.__file__).resolve().parent
    digest = hashlib.sha256()
    for source in sorted(reference_root.rglob('*')):
        if source.suffix in ('.py', '.csv'):
            digest.update(str(source.relative_to(reference_root)).encode())
            digest.update(source.read_bytes())
    return dict(
        schema_version=1, status='passed', backend='simglucose-pool', mode='patient',
        config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != 'worker'},
        effective_dtype='float64', device='cpu', minutes_per_transition=1,
        init_seconds=init_seconds, cold_first_step_seconds=cold_seconds, warmup_seconds=warmup_seconds,
        expected_worker_steps=expected_steps, expected_total_patient_transitions=expected_steps * args.n_envs,
        patient_names=names, partitions=partition_indices(args.n_envs, args.workers),
        final_states=final_states, samples=samples,
        summary=dict(median_seconds=statistics.median(item['seconds'] for item in samples),
                     median_transitions_per_second=statistics.median(item['transitions_per_second'] for item in samples),
                     min_seconds=min(item['seconds'] for item in samples), max_seconds=max(item['seconds'] for item in samples)),
        metadata=dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                      logical_cpu_count=os.cpu_count(), versions=versions,
                      benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      reference_source_and_parameter_sha256=digest.hexdigest(), **solver),
        notes=[
            'Fasting patients with native u2ss*BW/6000 U/min basal; no sensor, pump, reward, policy, meals or resets.',
            'Exactly one RPC to each worker per outer one-minute step, returning every patient state (13 float64 variables).',
            'Each worker owns a fixed balanced cohort partition. Seed uses global environment index, independent of partition.',
            'Measured repetitions continue the same trajectories after cold/warmup steps; initialization is excluded.',
            'Total CPU seconds sum parent process CPU plus every native worker CPU; worker statistics are sampled just outside wall timing.',
            'RSS snapshots sum live parent/worker RSS at repetition end. Sum of process lifetime peak RSS is an upper bound, not a simultaneous aggregate peak; shared pages can be counted repeatedly.',
            'A finite-state throughput check does not establish physiological parity; use the separate reference validation gates.',
            'Native Simglucose solver tolerances differ from GluCoEnv; compare validated configurations and resource allocations.',
        ],
    )


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(argv=None):
    args = parser().parse_args(argv)
    if not args.worker:
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        command = [args.reference_python, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]), '--worker']
        try:
            return subprocess.run(command, env=environment).returncode
        except OSError as error:
            write_result(args.output, dict(schema_version=1, status='failed', error_type=type(error).__name__, error=str(error)))
            print(str(error), file=sys.stderr)
            return 1
    # Raise on termination so the pool's context manager cleans up its children.
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_worker(args)
    except BaseException as error:
        result = dict(schema_version=1, status='failed', error_type=type(error).__name__, error=str(error))
        write_result(args.output, result)
        print(json.dumps(result), file=sys.stderr)
        return 1
    write_result(args.output, result)
    print(json.dumps(dict(status='passed', workers=args.workers, output=str(args.output), **result['summary'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
