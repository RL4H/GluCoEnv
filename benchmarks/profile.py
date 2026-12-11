"""Bounded Torch profiler capture for simulator CPU/CUDA bottleneck analysis.

Example: python -m benchmarks.profile --n-envs 32 --steps 3 --output-dir results/profiles/cpu
Profiler timings include instrumentation overhead and are not throughput results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from benchmarks import throughput


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--n-envs", type=throughput.positive_int, default=32)
    cli.add_argument("--mode", choices=("patient", "env"), default="env")
    cli.add_argument("--patient", default="adolescent#001")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--solver", choices=("dopri5", "rk4"), default="dopri5")
    cli.add_argument("--substeps", type=throughput.positive_int, default=32)
    cli.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--warmup", type=throughput.nonnegative_int, default=2,
                     help="untimed steps after a separately timed cold first step")
    cli.add_argument("--steps", type=throughput.positive_int, default=3,
                     help="profile only a few active steps; eager RK4 emits many events")
    cli.add_argument("--threads", type=throughput.positive_int, default=1)
    cli.add_argument("--seed", type=throughput.nonnegative_int, default=0)
    cli.add_argument("--output-dir", type=Path, required=True,
                     help="new output directory; existing paths are never overwritten")
    cli.set_defaults(backend="glucoenv")
    return cli


def capture(args):
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing profiler output: {output}")
    # Set thread-library defaults before the backend imports numpy or torch.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    cache = Path(os.environ.get("XDG_CACHE_HOME", "/tmp/glucoenv-profile-cache"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    source_root = Path(__file__).resolve().parents[1]
    started = time.perf_counter()
    (advance, finite, synchronize, reset_memory, memory, minutes_per_step,
     notes, cuda, inference) = throughput._torch_backend(args, source_root)
    init_seconds = time.perf_counter() - started
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.device(args.device).type == "cuda":
        # _torch_backend already rejects an unavailable CUDA device explicitly.
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with inference():
        synchronize()
        started = time.perf_counter()
        advance()
        synchronize()
        cold_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(args.warmup):
            advance()
        synchronize()
        warmup_seconds = time.perf_counter() - started
        if not finite():
            raise RuntimeError("nonfinite physiological state before profiler capture")
        # Creation after backend validation avoids leaving a success-looking run
        # directory for a rejected CUDA request. mkdir also handles races safely.
        output.mkdir(parents=True, exist_ok=False)
        reset_memory()
        synchronize()
        started = time.perf_counter()
        with torch.profiler.profile(activities=activities, record_shapes=True,
                                    profile_memory=True, with_stack=False) as prof:
            for _ in range(args.steps):
                with torch.profiler.record_function("glucoenv_step"):
                    advance()
                prof.step()
            synchronize()
        capture_seconds = time.perf_counter() - started
        if not finite():
            raise RuntimeError("nonfinite physiological state during profiler capture")
    events = prof.events()
    region_count = sum(event.name == "glucoenv_step" for event in events)
    if region_count != args.steps:
        raise RuntimeError(f"captured {region_count} simulator steps; expected {args.steps}")
    operators = prof.key_averages()
    if not any(event.key.startswith("aten::") for event in operators):
        raise RuntimeError("profiler did not capture Torch operators")
    trace = output / "trace.json"
    prof.export_chrome_trace(str(trace))
    # Read back the exported JSON and selected regions before declaring success.
    with trace.open() as stream:
        trace_events = json.load(stream)["traceEvents"]
    trace_regions = sum(event.get("name") == "glucoenv_step" and event.get("ph") == "X"
                        for event in trace_events)
    if trace_regions != args.steps:
        raise RuntimeError("exported Chrome trace is missing simulator step regions")
    table = ["CPU operators (sorted by self CPU time)",
             operators.table(sort_by="self_cpu_time_total", row_limit=50)]
    if cuda:
        table.extend(["CUDA operators (sorted by self CUDA time)",
                      operators.table(sort_by="self_cuda_time_total", row_limit=50)])
    (output / "operators.txt").write_text("\n\n".join(table) + "\n")
    columns = ("operator", "count", "self_cpu_time_us", "cpu_time_us", "self_cuda_time_us",
               "cuda_time_us", "self_cpu_memory_bytes", "self_cuda_memory_bytes")
    with (output / "operators.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for event in sorted(operators, key=lambda item: item.self_cpu_time_total, reverse=True):
            writer.writerow(dict(zip(columns, (
                event.key, event.count, event.self_cpu_time_total, event.cpu_time_total,
                event.self_cuda_time_total, event.cuda_time_total, event.self_cpu_memory_usage,
                event.self_cuda_memory_usage,
            ))))
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    result = {
        "schema_version": 1, "status": "passed", "config": config,
        "metadata": throughput.metadata(args, source_root), "cuda": cuda,
        "activities": [activity.name for activity in activities],
        "init_seconds": init_seconds, "cold_first_step_seconds": cold_seconds,
        "warmup_seconds": warmup_seconds, "profiled_wall_seconds": capture_seconds,
        "profiled_steps": args.steps, "profiled_transitions": args.steps * args.n_envs,
        "minutes_per_transition": minutes_per_step,
        "profiler_event_count": len(events), "operator_count": len(operators),
        "trace_event_count": len(trace_events), "trace_step_regions": trace_regions,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "trace_bytes": trace.stat().st_size, "trace_path": str(trace),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                  (1 if sys.platform == "darwin" else 1024),
        **memory(),
        "notes": notes + [
            "Cold first step (including optional compilation) and warmup are outside the capture.",
            "Profiler timings include instrumentation overhead; use throughput.py for speed comparisons.",
            "CPU/CUDA synchronization occurs at capture boundaries; operator tables separate host and device time.",
            "RSS is the process-lifetime peak including imports, initialization and profiler buffers.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = capture(args)
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error)}),
              file=sys.stderr)
        return 1
    print(json.dumps({"status": "passed", "output_dir": str(args.output_dir),
                      "profiled_steps": result["profiled_steps"],
                      "profiler_event_count": result["profiler_event_count"],
                      "activities": result["activities"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
