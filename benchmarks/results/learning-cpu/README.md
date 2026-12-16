# CPU learning-pipeline validation, 11 December 2026

Production pipeline SHA256:
`45cb8a757d4a7914a2bb053e131392b573891ad778312dbda426e2177257f640`.
These are CPU software checks, not convergence, treatment-quality or GPU-speed
results. Concurrent processes invalidate throughput comparisons between these
runs. No paid GPU was used.

The complete locked regression collection passed **246 tests**, with **10
CUDA-dependent skips**, including real CPU compilation and independent native
multiprocessing. See [unit.xml](unit.xml). A fresh age-stratified three-subject,
400-minute RK4-32 float32 comparison passed all basal/meal/challenge protocols
against native Simglucose; see [the numerical result](native-rk4-float32.json).
The thresholds remain 0.5 mg/dL maximum glucose error and 0.002 normalized maximum
error over all thirteen states.

Longer real runs used two environments, hidden width 64, mixed easy/moderate
training scenarios, seed 7 and exactly 1,024 individual transitions. Each
environment accumulated 2,560 simulated minutes (42.7 hours). Initial and final
validation each scored 24 hours on a separate child, followed by a standalone
24-hour test on a held-out adult. All banks completed and all networks remained
finite with changed actor/critic weights. TD3 experienced a physiological
termination during training.

| Algorithm/encoder | Rollout or critic updates | Actor updates | Longer run and all evaluations |
| --- | ---: | ---: | --- |
| PPO windowed LSTM | 32 | 32 | Completed |
| PPO feedforward | 32 | 32 | Completed |
| SAC | 60 | 60 | Completed |
| TD3 | 60 | 30 | Completed |

[The complete summary](extended-summary.json) also retains four concurrently
loaded ten-second wall-budget checks: both PPO variants and SAC completed; TD3
correctly returned **incomplete** when final evaluation reached its deadline,
with a recoverable checkpoint and failure artifact. A separate isolated TD3
engineering run at seed 8 completed within its ten-second cap. The censored run
is retained and is not silently replaced. These engineering seeds are excluded
from five-seed confirmation. A validation-wrapper reporting-key mistake was
corrected after the longer runs completed; the correction record is included.

[extended-cpu-validation.tar.gz](extended-cpu-validation.tar.gz) retains all 236
regular files: full checkpoints/manifests/charge records, events, fixed banks,
minute traces, successful and incomplete evaluations, standalone tests, commands,
driver, dependency freeze, native inputs/trajectories and JUnit. The archive and
every member passed integrity verification. Verify without extracting:

```sh
python -m experiments.archive_run verify \
  benchmarks/results/learning-cpu/extended-cpu-validation.tar.gz
```

See [pipeline commands](../../../docs/learning-pipelines.md) and
[source-bound admission/budget accounting](../../../docs/learning-executor.md).
The [CPU-proof archive](learning-cpu-validation-final-001.tar.gz) records bitwise
full/pause/resume comparison for all four variants. The
[study-integration archive](learning-study-cpu-integration-final-001.tar.gz)
retains real two-job executor admission and continuation. Both include verified
SHA256 sidecars; [the compact record](../../../docs/results/learning-cpu-proof-summary.json)
describes their contents and scope.
