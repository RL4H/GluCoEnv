# Native Simglucose process-pool CPU checks

All six runs passed finite-state, native solver success, and actual simulated-minute/count checks. Four regression tests also passed, including bitwise-identical heterogeneous patient states with one versus two workers and failed-worker cleanup.

The main profile uses 32 fasting patients, native basal insulin, 100 one-minute steps per repetition, three repetitions, one cold step plus three warmup steps, and one BLAS/OpenMP thread per worker. Every minute sends one Pipe RPC per worker and receives all 13 states. Initialization and warmup are excluded from timed throughput. No sensor, controller, reward, meals, or policy is included.

| Workers | Median transitions/s | Median wall seconds | Median coordinator + worker CPU seconds | End-of-repetition live RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 848.2 | 3.773 | 3.635 | 167.2 |
| 2 | 1074.0 | 2.980 | 4.532 | 285.0 |
| 4 | 1000.1 | 3.200 | 4.613 | 520.7 |

These are short shared-host observations, not dedicated-core scaling estimates. Extra workers consume more CPU and memory and did not scale linearly here. The 8-patient, 10-step, two-repetition files are execution smoke checks only. Repeat longer randomized/paired runs on the target hardware before making performance or cost claims.

CPU accounting includes the coordinator and every patient worker; multiprocessing infrastructure helper processes are not separately attributed. Live RSS is a snapshot, not a sampled simultaneous peak; shared pages can be counted repeatedly. The sum of process lifetime RSS maxima is reported separately as an upper bound, not as an aggregate instantaneous peak.

This is one explicit online Pipe/pickle implementation, not the best possible parallelization of Simglucose. A shared-memory implementation or a minimal glucose-only payload could have a different cost. Preserve sequential native results and GPU-resident GluCoEnv measurements as separate workload/resource profiles. Full state return is deliberate and recorded in the JSON.

All JSON files include configuration, software versions, source hashes, per-repetition wall/CPU/memory data, actual final states, and native solver tolerances. Physiological correctness uses the separate reference-validation suite; finite-state throughput alone is insufficient.

Example:

```bash
python -m benchmarks.pool --workers 4 --n-envs 32 --steps 100 \
  --warmup 3 --repetitions 3 --threads 1 --output results/pool.json
```
