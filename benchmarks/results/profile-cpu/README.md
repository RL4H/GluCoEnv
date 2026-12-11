# CPU profiler diagnostic

Captured with:

```sh
python -m benchmarks.profile --n-envs 32 --device cpu --solver dopri5 --steps 3 --output-dir results/profiles/cpu-dopri5-n32
```

This is a Torch profiler diagnostic of the full GluCoEnv environment (float32, one CPU thread), after one cold first step and two additional warmup steps. It captures 3 outer steps across 32 environments (96 transitions). The trace was parsed successfully and contains exactly 3 `glucoenv_step` regions, 195650 profiler events and 81 aggregated operators. Only CPU activity was captured.

The full 129 MB Chrome trace is intentionally untracked at `results/profiles/cpu-dopri5-n32/trace.json`; its size and SHA256 are recorded in `metadata.json`. Operator tables and metadata are retained here as compact evidence. All profiler timings include instrumentation overhead and must not be used as throughput measurements.

In this capture the largest operator groups by self CPU time were multiplication, dtype/device copies and addition. The adaptive solver also issued 1485 `aten::item` calls over the 3 steps. This motivates measuring fixed-step/compiled CUDA traces and host synchronization next; these CPU data do not establish CUDA speedups. The enclosing `glucoenv_step` self time includes Python/control overhead and profiler overhead.
