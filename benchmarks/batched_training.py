"""Compare policy batch widths on the same unranked PPO, SAC or TD3 fits and budgets.

Each candidate processes *every* input row. Timing includes initialization,
validation, checkpoints and actor export. The reference runs one fit at
a time. Run in an isolated slot and compare with actual concurrent workers
separately if that is the production baseline.
"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time

import torch

from glucoenv.learning.batched_train import run_batched_training
from glucoenv.learning.policy import export_policy
from glucoenv.learning.provenance import canonical_hash, source_identity
from glucoenv.learning.train import TrainConfig, run_training, _json


def benchmark(rows, output, widths, *, graphs=False, native_rng=False, repeats=1):
    if not rows or not widths or repeats < 1 or any(w < 1 or w > len(rows) for w in widths):
        raise ValueError('Provide nonempty rows and widths within the number of policies')
    first = rows[0]
    device = torch.device(first.device)
    for row in rows:
        row.validate()
        if (row.algorithm not in ('ppo-feedforward', 'sac', 'td3') or row.algorithm != first.algorithm
                or row.device != first.device or row.total_transitions is None):
            raise ValueError('Benchmark one supported algorithm and interaction budget type on one device')
    if graphs and (device.type != 'cuda' or first.solver != 'rk4-fused'):
        raise ValueError('CUDA graphs require rk4-fused on CUDA')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(first.threads)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = source_identity()
    specs = [asdict(c) for c in rows]
    _json(output / 'probe.json', dict(configs=specs, native_rng=native_rng, source=source, torch_version=str(torch.__version__),
                                      device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'))
    candidates = [('reference', 1, False)]
    for width in sorted(set(widths)):
        candidates.append((f'packed-{width}', width, False))
        if graphs:
            candidates.append((f'graphs-{width}', width, True))
    records = []
    for trial in range(repeats):
        for label, width, capture in candidates:
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                # Release this process's idle blocks between independent trials.
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            record = dict(candidate=label, repeat=trial, width=width, completed=0)
            try:
                for offset in range(0, len(rows), width):
                    folder = output / f'trial-{trial:02d}' / label / f'group-{offset:03d}'
                    group = rows[offset:offset + width]
                    if label == 'reference':
                        result = run_training(group[0], folder)
                        if result['status'] == 'completed':
                            export_policy(result['checkpoint']['path'], folder / 'policy.pt')
                    else:
                        result = run_batched_training(group, folder, cuda_graphs=capture, native_rng=native_rng)
                    if result['status'] != 'completed':
                        raise RuntimeError(f'Group {offset} stopped before its training target')
                    record['completed'] += len(group)
            except (ValueError, RuntimeError, FloatingPointError, TimeoutError, MemoryError) as exc:
                record['failure'] = repr(exc)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                record.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            record['seconds'] = time.perf_counter() - start
            if 'failure' not in record:
                record.update(fits_per_hour=3600 * len(rows) / record['seconds'],
                              transitions_per_second=sum(c.total_transitions for c in rows) / record['seconds'])
            records.append(record)
            with (output / 'timings.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
    ranking = []
    for label, _, _ in candidates:
        times = [r['seconds'] for r in records if r['candidate'] == label and 'failure' not in r]
        if len(times) == repeats:
            ranking.append(dict(candidate=label, fits_per_hour=3600 * repeats * len(rows) / sum(times)))
    result = dict(config_sha256=canonical_hash(specs), scope='timing only, scientific qualification separate',
                  ranking=sorted(ranking, key=lambda r: -r['fits_per_hour']), records=records)
    _json(output / 'summary.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--widths', required=True, type=int, nargs='+')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--cuda-graphs', action='store_true')
    parser.add_argument('--native-rng', action='store_true')
    args = parser.parse_args(argv)
    rows = [TrainConfig(**row) for row in json.loads(args.configs.read_text())]
    result = benchmark(rows, args.output, args.widths, graphs=args.cuda_graphs, native_rng=args.native_rng,
                       repeats=args.repeats)
    print(json.dumps(result, allow_nan=False))
    return int(any('failure' in record for record in result['records']))


if __name__ == '__main__':
    raise SystemExit(main())
