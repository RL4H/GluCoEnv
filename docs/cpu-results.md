# Preliminary CPU results

Batched adaptive GluCoEnv improves throughput as the patient batch grows. In this exploratory CPU run it is slower than native Simglucose for one patient, and faster for batches of eight and 32. These results cover patient dynamics under basal insulin, with no meals. They do not measure the complete environment, PPO, GPU execution, or multiprocess Simglucose.

The retained evidence is in [`benchmarks/results/cpu`](../benchmarks/results/cpu/). The table reports recorded median simulated patient-minutes per wall second. Ratios divide the batched median by the corresponding baseline median.

| Parallel patients | Batched GluCoEnv | Legacy GluCoEnv | Native Simglucose, sequential | Batched / legacy | Batched / native |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 222.9 | 54.8 | 874.2 | 4.06× | 0.255× |
| 8 | 2,126.8 | 273.2 | 892.6 | 7.79× | 2.38× |
| 32 | 8,990.9 | 508.9 | 917.5 | 17.67× | 9.80× |

![Preliminary CPU patient throughput, showing medians and observed min–max ranges](../benchmarks/results/cpu/summary/cpu-scaling.png)

Download the standalone [PDF figure](../benchmarks/results/cpu/summary/cpu-scaling.pdf), [throughput CSV](../benchmarks/results/cpu/summary/throughput.csv), [matched speedup CSV](../benchmarks/results/cpu/summary/matched-speedups.csv), or [complete JSON summary](../benchmarks/results/cpu/summary/summary.json).

## Workload and interpretation

Every backend simulates replicas of `adolescent#001`, one simulated minute per transition, with zero carbohydrate input and basal insulin `u2ss * BW / 6000` U/min. The benchmark excludes sensors, pumps, rewards, policy inference, logging, and automatic episode resets. Each isolated worker performs a separately timed cold first step, ten additional untimed warmup steps, then five timed chunks of 100 cohort steps. The trajectory continues between chunks; patients are not reset to make each repetition identical. Initialization, cold first step, and warmup timings remain in the raw JSONs and are excluded from the table.

All retained results report both requested and effective `float64` state precision and use adaptive integration without compilation. Legacy and batched GluCoEnv use Torchdiffeq Dopri5; native Simglucose uses SciPy Dopri5. The speed ratios match the workload and precision, not identical solver tolerances or implementations. The no-meal timing protocol also avoids treating the legacy meal-unit bug as scientifically equivalent behavior.

Torch and numerical-library thread counts were limited to one. Native Simglucose advances patients sequentially in one process; it is not an all-core baseline. The batched rerun reports an AMD EPYC 9V74 host, affinity CPUs 0–4, and five logical CPUs visible to the container. This was a shared cloud host, not dedicated benchmark hardware. The older baseline records captured the same Linux platform and visible CPU count but did not capture the CPU model or affinity.

The error bars are the observed minimum and maximum throughput among the five chunks. They are **not confidence intervals**. The continuing trajectory changes adaptive-solver work, and shared-host scheduling can add variation. For example, the batched 32-patient chunks range from 2,587 to 10,882 patient-minutes/s around a median of 8,991. The three backend runs were not interleaved, and the baseline runs preceded the final batched rerun. Treat the ratios as exploratory evidence; establish uncertainty with independent, randomized or interleaved reruns on fixed hardware before making a publication claim.

## Source identity

The optimized 1/8/32-patient measurements were rerun sequentially with production source held fixed for that timing matrix, and all have simulator Python-source SHA256:

```text
f03b7902f9653df06f22f694837f82e3594bd2b8a3c03d018c73fde3c7903a7d
```

The exact measured production Python files are retained in [`optimized-source.tar.gz`](../benchmarks/results/cpu/optimized-source.tar.gz), with per-file checksums, archive checksum, base commit, and tracked simulator-diff checksum in [`source-provenance.json`](../benchmarks/results/cpu/source-provenance.json). The base Git commit alone does not identify the measured optimized code: it was a dirty development checkout. The hash is calculated over sorted relative `.py` paths and file contents below the simulator package, using the benchmark's hashing convention.

The true legacy baseline is the unmodified simulator from commit `ceee3ae96e647979af8bee80c7f3a8df0b9a88b2`, source hash `4525d900c614b5915be2e03f25cddc2675e93ce2699e126bfce9f8045dc6b99e`. All three legacy files report effective float64. The 32-patient record additionally verifies its Python-source hash against that Git ref; the 1/8-patient hashes match that verified witness exactly. Native Simglucose is version `0.2.11`, package-source hash `77a9b3a300c9fb7708427a1809f678b6574a2f23c5aa1dae2c24e7d08e7bf6bc`. Torch is `2.2.0+cpu`, Torchdiffeq `0.2.3`, NumPy `1.26.3`, and Python `3.10.12`.

## Numerical validation

Numerical validation is assessed separately from throughput. The independent reference harness compares all 13 physiological states and glucose trajectories, with identical patient parameters, prescribed carbohydrate and insulin inputs, and explicit tolerances. It excludes sensor noise, pump quantization, controller policies, and automatic resets. Its engineering acceptance limits are maximum glucose error ≤0.5 mg/dL and maximum normalized state error ≤0.002, where normalization is `abs(error) / max(1, abs(reference state))`. These are not clinical-validation limits.

The [full adaptive float64 gate](../benchmarks/results/cpu/reference/reference-tight-full-dopri5.json) passes all 30 subjects for 1,440 minutes under each of three prescribed-input protocols. Its patient-source checksum matches the patient module in the archived timed source. The independent Simglucose reference uses `rtol=1e-10`, `atol=1e-12`; GluCoEnv uses `rtol=atol=1e-8`.

| Protocol | Maximum glucose error, mg/dL | Maximum normalized state error | Outcome |
| --- | ---: | ---: | --- |
| Basal | 2.23e-11 | 8.77e-12 | Pass |
| Meal | 7.95e-5 | 5.30e-7 | Pass |
| Challenge, including insulin perturbations | 9.44e-5 | 6.58e-7 | Pass |

The [independent reference-convergence diagnostic](../benchmarks/results/cpu/reference/reference-native-convergence.json) compares native tolerances `1e-10/1e-12` against `1e-12/1e-14` for `adult#007`, 400 challenge minutes. Their difference is 7.13e-8 mg/dL glucose and 7.56e-10 normalized state error. The underlying two diagnosis records are retained alongside it. This is a targeted convergence diagnosis, not an additional full-cohort convergence study.

[RK4 with 32 substeps per simulated minute, float64](../benchmarks/results/cpu/reference/reference-tight-full-rk4-32.json) also passes all 30 subjects, 1,440 minutes, and all three protocols. Its worst glucose error is 1.15e-5 mg/dL and worst normalized state error is 0.000235871. This qualifies that fixed-step configuration for these deterministic protocols; the throughput table and figure remain exclusively adaptive measurements. The preceding 64-minute challenge screens for [16 substeps](../benchmarks/results/cpu/reference/screen-rk4-16.json), which fail at 0.0160 normalized state error, and [32 substeps](../benchmarks/results/cpu/reference/screen-rk4-32.json), which pass, are retained as convergence context.

[Adaptive float32 on CPU](../benchmarks/results/cpu/reference/reference-tight-full-dopri5-float32.json) passes the same full 30-subject, three-protocol, 24-hour gate. Its worst glucose error is 0.01564 mg/dL and worst normalized state error is 0.00163719. The latter is relatively close to the 0.002 acceptance limit, so this CPU result must not substitute for an independent float32 GPU gate. The throughput table still uses effective float64 for all backends.

[RK4-32 float32 on CPU without compensated accumulation](../benchmarks/results/cpu/reference/reference-tight-full-rk4-32-float32.json) **fails** the full challenge protocol. Basal and meal pass, but challenge reaches 0.0169309 normalized state error, above 0.002. Maximum glucose error is only 0.11733 mg/dL, which passes the glucose limit and would hide this failure if glucose were the only checked state. The largest normalized discrepancy is the insulin-action state of `adult#003` at minute 805. Passing float64 RK4-32 therefore does not qualify the float32 variant.

The [compensated RK4-32 float32 implementation](../benchmarks/results/cpu/reference/reference-compensated-full-rk4-32-float32.json) **passes** all 30 subjects, all three protocols, and 1,440 minutes. Persistent compensated accumulation retains small RK4 increments across minute calls instead of repeatedly losing them to float32 rounding. The worst glucose error is 0.000606121 mg/dL and worst normalized state error is 0.000235886. The combined result is explicitly assembled from completed [basal](../benchmarks/results/cpu/reference/reference-compensated-basal.json), [meal](../benchmarks/results/cpu/reference/reference-compensated-meal.json), and [challenge](../benchmarks/results/cpu/reference/reference-compensated-challenge-final.json) runs with matching configurations and patient-source checksums; the original uncompensated failure remains available.

This numerical fix followed the throughput matrix. Its patient-source SHA256 is `161286fcb26ceebbae92a22f93298f82b556ee0d5c5023a453a2cb762e0e6645`; the exact qualification source and checksums are retained in [a separate archive](../benchmarks/results/cpu/reference/compensated-source.tar.gz) and [provenance record](../benchmarks/results/cpu/reference/compensated-source-provenance.json). The earlier timed-source archive, nine measurements, table, and figure are preserved. They measure adaptive integration before this change and make no claim about compensated RK4 throughput.

A separate [final-source 32-patient adaptive sanity run](../benchmarks/results/cpu/final-compensated-source-dopri5-n32.json) passes with the same workload settings and a source checksum matching the new qualification archive. This single exploratory point is additional execution evidence; it does not replace the matched timing matrix, establish a performance change, or measure RK4.

| CPU configuration | Full 30-subject, three-protocol, 24-hour gate |
| --- | --- |
| Adaptive Dopri5, float64 | Pass |
| Adaptive Dopri5, float32 | Pass, with modest normalized-state margin |
| RK4, 32 substeps, float64 | Pass |
| RK4, 32 substeps, float32, without compensated accumulation | Fail on challenge normalized-state error |
| RK4, 32 substeps, float32, with persistent compensated accumulation | Pass |

The following failed checks are also retained, with their original statuses:

- [Original native-default full adaptive comparison](../benchmarks/results/cpu/reference/reference-full-dopri5.json): basal and meal pass, challenge fails the normalized-state gate at 0.00697 despite small glucose error. Tightening and independently checking the native reference resolves this discrepancy; the failed output remains available for audit.
- [Legacy meal comparison](../benchmarks/results/cpu/reference/reference-legacy-meal.json): three subjects, 120 minutes, maximum glucose error 134.57 mg/dL. The original gastric-emptying calculation mixed grams with milligrams. The optimized implementation corrects that unit error; legacy meal trajectories are not a scientific target for the optimized simulator.
- [RK4 with eight substeps, full day](../benchmarks/results/cpu/reference/reference-full-rk4-8.json): basal passes, meal and challenge fail, with normalized state error 0.108 even though maximum glucose error is below 0.001 mg/dL. Small glucose error alone is insufficient. This RK4 configuration is not qualified by these results and is not used in the throughput table.

Checksums and outcomes for the retained reference JSONs are listed in [the reference index](../benchmarks/results/cpu/reference/index.json). These results qualify the stated CPU precision/solver combinations for their tested deterministic patient workflows. They do not establish GPU, compiled-mode, full-environment, clinical, or PPO-learning equivalence.

## Reproduce the summary

From the repository root, using the prepared virtual environment:

```bash
MPLCONFIGDIR=/workspace/.cache/matplotlib \
XDG_CACHE_HOME=/workspace/.cache \
/workspace/.venvs/glucoenv/bin/python -m benchmarks.summarize \
  --input-glob 'benchmarks/results/cpu/robust-*-patient-*-float64.json' \
  --output-dir benchmarks/results/cpu/summary
```

This reads the retained nine measurements and regenerates CSV, JSON, PNG, and PDF outputs. It does not rerun simulations or retime them. Before computing ratios it rejects failed results, incorrect effective precision, non-patient/non-CPU modes, mismatched workload settings, missing/duplicate backends, and unverified legacy source identity. It checks that recorded medians agree with recorded sample throughputs. Different optimized source hashes across batch sizes produce an explicit preliminary-scaling warning.

To collect a new optimized point, choose a new output path and hold the production source fixed for the complete matrix:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/workspace/.venvs/glucoenv/bin/python -m benchmarks.throughput \
  --backend glucoenv --mode patient --patient 'adolescent#001' \
  --n-envs 32 --steps 100 --warmup 10 --repetitions 5 \
  --solver dopri5 --dtype float64 --device cpu --threads 1 --seed 0 \
  --output results/new-study/glucoenv-patient-n32-float64.json
```

The retained baseline files were not regenerated for this summary. Their original samples, metadata, and statuses are preserved byte-for-byte. Full environment, learning-curve, heterogeneous-cohort, GPU, and native multiprocessing results require separately labeled studies; see [the experiment plan](performance.md).
