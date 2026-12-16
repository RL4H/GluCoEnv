# Reproducible simulation experiments

These tools separate **patient dynamics accuracy**, **simulation throughput**,
and **PPO training throughput**. A fast physiological model is useful only after
the selected solver, precision and timestep pass a reference comparison.

## Independent Simglucose reference

Use Python 3.10 and a separate virtual environment so Simglucose's historical Gym
dependencies cannot change GluCoEnv's runtime. For example, with `uv` installed:

```bash
uv venv --python 3.10 /tmp/glucoenv-reference
uv pip install --python /tmp/glucoenv-reference/bin/python -r benchmarks/requirements-reference.lock
```

The lock records the tested complete reference dependency set. The smaller
`requirements-reference.txt` records its direct requirements. Simglucose 0.2.11
is required; comparisons with older versions can change scientific behavior.
Install GluCoEnv's development environment separately, and run from the checkout:

```bash
python -m benchmarks.reference \
  --reference-python /tmp/glucoenv-reference/bin/python \
  --subjects all --protocol all --minutes 1440 \
  --solver dopri5 --dtype float64 --device cpu \
  --output results/reference/dopri5.json --save-trajectories
```

The reference worker uses Simglucose's own patient class, parameter CSV and SciPy
Dopri5, with explicit reference tolerances `--reference-rtol 1e-10` and
`--reference-atol 1e-12`. GluCoEnv uses its own CSV and configured tolerances
(default `rtol=atol=1e-8`). All numerical parameters and every
prescribed input are checked for equality before trajectory errors are accepted.
Outputs contain all 13 states at initialization and every simulated minute.
`--subjects adolescent#001,adult#001,child#001` selects a shorter smoke cohort.

Protocols:

| Protocol | Announced carbohydrate | Insulin |
| --- | --- | --- |
| basal | none | each patient's `u2ss*BW/6000` U/min |
| meal | 45g at minute30,70g at360,80g at720 | same basal |
| challenge | meal protocol plus10g at35 and20g at1080 | basal plus0.02U/min at minutes60–79; half basal at800–819 |

Both simulators consume announced meals at5g/min. These are deterministic
engineering stress protocols. They do not model a clinical treatment plan.
No CGM noise, pump quantization, policy, reward or automatic episode reset is
present in this comparison. Sensor noise equivalence requires a separate
distributional experiment; identical seed integers across different random
number generators do not make noisy trajectories equal.

The default provisional gates are maximum BG error≤0.5mg/dL and maximum
normalized full-state error≤0.002. State normalization divides absolute error
by `max(1, abs(reference state))`, so nearzero states cannot hide absolute
error. JSON includes per-state maxima/RMSE and per-patient results. Nonfinite
states or either exceeded threshold produce status`failed` and exit1.
These tolerances are engineering gates, not clinical validation.

The unmodified native SciPy solver defaults (`rtol=1e-6`, `atol=1e-12`) are
retained by throughput measurements. They were insufficient for a strict
full-state accuracy reference around meal discontinuities: a localized
adult#007 intestinal-state discrepancy fell from0.00697 normalized error to
below1e-6 after tightening the independent reference. The earlier failed
comparison is retained as a reference-convergence diagnosis. The accuracy
thresholds were not relaxed. Tighten the reference again to establish its
convergence independently before interpreting small numerical differences.

Repeat the same reference test for every reported dtype/device/solver. Run RK4
with `--substeps 1`, `--substeps 2`, `--substeps 4` and `--substeps 8` to measure timestep
convergence. Do not relax thresholds because a faster configuration fails.
`--compile` tests the compiled path. Compile startup is included in reference
trajectory timing; reference timing is not a steady-state speed measurement.

The historical GluCoEnv code mixes carbohydrate grams with stomach milligrams
in`Dbar`. Simglucose0.2.11 converts food grams to milligrams; the corrected
implementation matches that equation. An archived historical checkout can be
tested with `--backend legacy --legacy-root /path/to/archive`; its numerical
failure must remain visible rather than treated as an acceptable faster model.

## Throughput

```bash
python -m benchmarks.throughput \
  --backend glucoenv --mode patient --n-envs 32 \
  --steps 100 --warmup 10 --repetitions 5 \
  --solver dopri5 --dtype float64 --device cpu --threads 1 \
  --output results/throughput/glucoenv-n32.json

python -m benchmarks.throughput \
  --backend simglucose --reference-python /tmp/glucoenv-reference/bin/python \
  --mode patient --n-envs 32 --steps 100 --warmup 10 --repetitions 5 \
  --dtype float64 --device cpu --threads 1 \
  --output results/throughput/simglucose-n32.json
```

`--backend legacy --legacy-root /path/to/archive` measures the historical
GluCoEnv implementation in an isolated subprocess. Preserve the original
checkout's commit identity with `--legacy-ref SHA`. Do not switch a working
checkout or overwrite user edits to create an archive.

The primary profile compares one-minute patient steps with identical no-meal
basal input. This avoids conflating the historical meal-equation correction
with solver speed. `--mode env` additionally measures the full5-minute
environment pipeline with GuardianRT/Insulet, no meals and fixed0.01U/min
action. Its different sensor RNG, reward and termination implementations mean
it is a throughput profile, not a trajectory equivalence test.

Each run records backend imports plus initialization separately, a cold first
step (including compilation when enabled), additional warmup and repeated
timed intervals. Repetitions continue the physiology without resetting it.
CUDA timings synchronize before and after
each interval. Peak CUDA allocator statistics, versions, device properties,
source hash, seed, dtype and thread count accompany the samples. Transitions/s
means `environments * steps / seconds`; simulation minutes/s additionally
accounts for the selected profile's1-minute or5-minute step duration.
Simglucose always uses float64 and native solver tolerances, which are recorded
separately from requested options.

The native baseline currently runs a sequential cohort on one host process.
It does **not** establish superiority over an optimized multicore Simglucose
pool. The separate `benchmarks.pool` command measures a process pool with
balanced patient partitions, worker startup outside steady-state timing and
a per-minute RPC that returns all 13 states:

```bash
python -m benchmarks.pool \
  --reference-python /tmp/glucoenv-reference/bin/python \
  --workers 4 --n-envs 32 --steps 100 --warmup 10 --repetitions 5 \
  --threads 1 --output results/throughput/simglucose-pool-n32-w4.json
```

Report total CPU resources and end-to-end scheduling overhead alongside this
online interaction profile. It differs from an offline whole-trajectory pool
that can amortize communication over many minutes. Match precision and accuracy when quoting
speed ratios, and report single-environment latency as well as batched
throughput. Short runs on a shared CPU host are preliminary.

See `python -m benchmarks.ppo --help` for actual policy rollout/update timing;
simulation microbenchmarks alone do not establish lower training wall time.
The experiment runner in`experiments/` prepares GPU matrices with accuracy
gates before timing jobs. No GPU result should be inferred from CPU numbers.

## Reuse expensive independent trajectories

Pass `--reference-cache results/reference-cache` to accuracy jobs that share
subjects, protocols, duration and reference tolerances. The cache key includes
those inputs, the seed, installed Simglucose/NumPy/SciPy and Python versions,
platform, native patient code and parameter table hashes, and the benchmark
worker source hash. GluCoEnv solver, dtype and device deliberately do not enter
the key because they change only the independently compared trajectory.

An exact hit requires a matching JSON manifest, SHA256 trajectory digest and
decodable NPZ arrays with the requested shape. Loading disables pickle. Input
parameters and prescribed schedules are still checked before accuracy metrics.
Writes use temporary files and atomic replacement. Invalid entries are
explicitly reported and regenerated; JSON records `hit`, `origin`,
`fingerprint` and `invalid_cache_reason`. Cached native elapsed times describe
the original reference computation and must not be treated as a fresh timing
measurement. Caching is opt-in; a changed scientific implementation invalidates
the key rather than reusing unrelated evidence.
