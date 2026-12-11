# Numerical validation in CI

The CI configuration combines frozen native Simglucose regressions with a live independent reference comparison. It protects the 13 physiological state variables, not just glucose. The published CPU qualification already passes the four tested combinations of adaptive/RK4-32 and float32/float64; see [the retained CPU evidence](cpu-results.md). A passing CI run demonstrates the stated numerical scope, rather than complete stochastic-environment or clinical equivalence.

## Checks and cost

| Trigger / layer | Work performed | What a failure detects |
| --- | --- | --- |
| Pull request and `main` push: CPU unit job | Existing patient, sensor, reset, batch isolation, seed, PPO, benchmark-accounting and failure-path tests; immutable native fixtures below | Implementation regressions and unintended input/protocol/fixture changes |
| Pull request and `main` push: four CPU reference jobs | Three subjects (`adolescent#001`, `adult#003`, `child#007`), 400 minutes, basal/meal/challenge; adaptive/RK4-32 × float32/float64 | Live independent state-trajectory disagreement, including early stiff gastric dynamics and insulin perturbations |
| Weekly and manual `full`: four CPU reference jobs | All 30 subjects, 1,440 minutes, all three protocols, same four configurations | Full-day/all-subject drift that a short representative run cannot establish |
| Weekly or manual CPU compiler option | Real `torch.compile` regression in the CPU unit job | Compiled-versus-eager RHS behavior; this is not a full compiled-trajectory qualification |
| Explicit manual CUDA workflow | An already registered `glucoenv-cuda` self-hosted runner; GPU tests and live native comparison, with representative/full scope and optional compiled RHS | GPU-specific arithmetic, reset, device and optional compiler failures |

The weekly CPU cron runs on Monday mornings in Sydney (Sunday 19:17 UTC). Full matrices are kept off ordinary pull requests. Reference matrix jobs use `fail-fast: false`, retain failed comparisons, and have bounded timeouts. There are no timing/speedup pass thresholds on shared hosted runners.

The CUDA workflow has no pull-request, push or schedule trigger, provisions no machine, and defaults its explicit runner-use confirmation to false. It requires an existing trusted Linux x86_64 runner with the `glucoenv-cuda` label and a compatible NVIDIA driver. Only dispatch it for trusted code. CUDA availability must succeed before tests run, so a CPU-only machine cannot produce a successful GPU qualification through skipped tests. Registering a GPU runner, dispatching the workflow, or purchasing compute was not performed here.

The CUDA regression suite runs once, while its four live-reference combinations run serially. Each uses a unique run/attempt/configuration output directory; uploads require successful creation of that run's identity record. A failed checkout/setup cannot relabel previous self-hosted workspace results as new evidence.

Workflows: [CPU numerical validation](../.github/workflows/numerical-validation.yml) and [manual CUDA qualification](../.github/workflows/numerical-cuda-manual.yml).

## Frozen expectations

The committed fixtures were generated once using **native Simglucose 0.2.11**, in an interpreter separate from GluCoEnv. CI never invokes their generators or updates expected values.

- [Native RHS fixture](../tests/fixtures/native-rhs.json): all 30 subjects, four fixed physiological cases, all 13 derivatives. Cases cover basal dynamics, fed gastric emptying with explicit gram/milligram units, renal elimination and negative-state derivative guards. [The tests](../tests/test_ci_rhs.py) exercise float32 and float64 with fixed precision-aware derivative tolerances.
- [Short trajectory fixture](../tests/fixtures/numerical-reference.json): three subjects, 120-minute meal and challenge protocols, with seven full-state checkpoints and complete frozen carbohydrate/insulin inputs. [The tests](../tests/test_ci_golden.py) exercise all four solver/precision configurations. The generator independently specifies the protocol; the simulation tests consume frozen inputs. A separate digest check also detects drift in the current live protocol helper.
- [Late roundoff fixture](../tests/fixtures/roundoff-reference.json): `adult#003`, 900 challenge minutes, checkpoints at 0/30/60/795/800/805/820/900, tested specifically with compensated float32 RK4-32. It reaches the insulin perturbation at minute 800 and catches the historical loss of small float32 updates. The preserved uncompensated trajectory fails at minute 805 with normalized state error `0.0169309 > 0.002`; a 400-minute pull-request comparison alone would miss this regression.

Fixtures record state axes and units, frozen inputs, ordered subjects, native Python/NumPy/SciPy versions, patient-code and parameter-table SHA256 values, seed and solver tolerances. Tests pin fixture bytes and native/input-data identities, and keep acceptance limits in reviewed test code rather than replaceable fixture metadata. GluCoEnv's source hash does not invalidate or regenerate expected data; comparing changed GluCoEnv code against unchanged independent expectations is the point of these tests.

The canonical patient-table SHA256 is `662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50`. Native patient-model source SHA256 is `7ad1302fbf064805e2294bbcffd482e55448e37e48b63e629a1ed7f11c701547`.

## Live independent comparisons and artifacts

The live jobs execute [the reference CLI](../benchmarks/reference.py) in two isolated environments. Native Simglucose uses SciPy Dopri5 with `rtol=1e-10`, `atol=1e-12`; GluCoEnv uses its selected solver, `rtol=atol=1e-8`, and 32 RK4 substeps when applicable. Patient parameters and minute-by-minute carbohydrate/insulin inputs must match exactly before comparing outputs.

The fixed engineering gates are:

- Maximum glucose error ≤ **0.5 mg/dL**.
- Maximum error over **all 13 states, all selected subjects and every simulated minute**, normalized as `abs(actual - reference) / max(1, abs(reference))`, ≤ **0.002**.
- Every compared state must be finite.

These gates have no workflow input for loosening them. They are engineering regression limits, not clinical validation. A nonzero CLI outcome fails its job; there is no `continue-on-error` on numerical checks.

Each reference job starts with a fresh job-local scientific cache. Native trajectories are generated live; there is no restored cross-run golden/scientific cache. The cache machinery checks source/request fingerprints and NPZ SHA256 values, and safely reuses a reference only when its identity matches. Package download caching is separate from scientific expectations.

Artifacts are uploaded even after a failed check and retained for 14 days: JSON outcomes and per-state/per-subject metrics, compressed actual/native trajectories and inputs, native-cache provenance, JUnit pass/fail/skip outcomes where relevant, and a validation identity record. The identity record includes Git SHA, Python/package/native versions, native patient-source/table hashes, local patient CSV/lock/fixture hashes and CUDA hardware when present. Passed, failed and skipped outcomes remain distinguishable. Initialization failures without result files remain failed jobs, not successful zero-test runs.

## Reproduce locally

The supported CI installation is Linux x86_64 with CPython **3.10.12**, PyTorch **2.2.0**, and separate main/reference virtual environments. [The setup helper](../.github/scripts/setup-numerical.sh) installs official CPU wheels (`+cpu`) for hosted CPU checks, pins the Git spline dependency to a full commit, and uses [the main runtime lock](../.github/requirements-runtime.lock) and [the native reference lock](../benchmarks/requirements-reference.lock). Build tools and workflow actions are pinned too. Package/TLS verification remains enabled. This pins the tested software versions; it does not promise bit-identical floating-point results across architectures.

From the prepared Cloud checkout, this is the fresh-environment installation used for local verification:

```bash
PATH=/workspace/.venvs/glucoenv/bin:$PATH \
GLUCOENV_CI_ENV_ROOT=/workspace/.ci-repro \
bash .github/scripts/setup-numerical.sh cpu
```

For another machine, put Python 3.10.12 on `PATH` and choose a writable environment prefix outside the checkout. Then run the same unit and representative reference commands as CI:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
GLUCOENV_REFERENCE_PYTHON=/workspace/.ci-repro/reference/bin/python \
/workspace/.ci-repro/main/bin/python -m pytest -q

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/workspace/.ci-repro/main/bin/python -m benchmarks.reference \
  --reference-python /workspace/.ci-repro/reference/bin/python \
  --subjects 'adolescent#001,adult#003,child#007' --protocol all --minutes 400 \
  --solver rk4 --substeps 32 --dtype float32 --device cpu --threads 1 --seed 0 \
  --rtol 1e-8 --atol 1e-8 --reference-rtol 1e-10 --reference-atol 1e-12 \
  --bg-max-tolerance 0.5 --state-relative-tolerance 0.002 \
  --reference-cache results/ci-local/native-cache --save-trajectories \
  --output results/ci-local/reference.json
```

Repeat the reference command with each solver (`dopri5`, `rk4`) and dtype (`float32`, `float64`); use `--subjects all --minutes 1440` for full coverage. `GLUCOENV_TEST_COMPILE=1` enables the existing real compiler regressions explicitly. The unit workflow sets `GLUCOENV_REFERENCE_PYTHON` to its freshly installed reference interpreter, so native multiprocessing tests execute on hosted runners rather than silently skipping because a Cloud-specific path is absent.

## Review rules and remaining gaps

The same CPU job now discovers the research learner regressions under
`tests/test_learning_*.py`: bounded PPO likelihood/GAE, SAC/TD3 targets and
optimizers, replay wrapping, complete held-out evaluation, actor exports,
full-state continuation, wall-cap carry-over, checkpoint retention, SIGTERM
recovery and study-budget accounting. Actual simulator training tests compare
resumed and uninterrupted checkpoints, including optimizer, replay, physiology
and RNG state. Changes under `experiments/` also trigger the workflow. These
checks detect implementation regressions; they do not assert learned-policy
convergence. Reproduction commands are described in
[the learning pipeline guide](learning-pipelines.md) and
[study admission](rl-study-readiness.md).

Expected values, native pins, patient data, units, solver settings and acceptance thresholds are scientific changes. Generate candidate fixtures to new temporary paths, inspect their independent provenance, compare parameter/protocol changes, and run the full live matrix before deliberately replacing reviewed fixtures and their pinned test digests. The offline generators are [trajectory checkpoints](../.github/scripts/update_numerical_fixture.py) and [native RHS](../.github/scripts/update_rhs_fixture.py); both refuse accidental overwrites. Do not regenerate expected results from GluCoEnv or automatically accept changed outputs to make CI pass.

Repository administrators should require the CPU unit and four reference checks and scientific-owner review for the fixtures, generators, thresholds, patient data and workflow files. Branch protection/required reviews are GitHub repository settings; these files do not create or verify those settings. Protecting only a checksum in the same editable pull request cannot replace independent review.

The deterministic native checks exclude CGM noise, pumps, rewards/controllers and automatic episode resets. Existing tests verify GluCoEnv seed replay, batch invariance, state-isolated resets, terminal observations and sensor cadence/noise implementation, but do not prove native Simglucose stochastic CGM-distribution equivalence. Pump quantization/saturation and the complete closed-loop environment have no independent native parity gate here. GluCoEnv's vectorized automatic reset contract intentionally differs from a native single-patient episode lifecycle. PPO tests exercise training behavior, not reproducible learning curves or clinical outcomes. CPU passes and skipped CUDA tests do not establish GPU or compiled full-trajectory equivalence.

Local verification used newly installed main/reference environments from the committed setup instructions. Both `pip check` runs passed. With `GLUCOENV_TEST_COMPILE=1` and `GLUCOENV_REFERENCE_PYTHON=/workspace/.ci-repro/reference/bin/python`, the final whole test collection completed with **141 passed and 8 CUDA-dependent skips** in 71.46 seconds, including real CPU compilation and native multiprocessing tests using the fresh locked reference environment. All **12 representative live comparisons** passed: four solver/precision configurations × three protocols × three subjects × 400 minutes. Local configurations reused the verified native cache after its first independent native generation; hosted workflow jobs start with fresh job-local caches.

Both workflow files pass Actionlint 1.7.7, YAML parsing, and shell syntax checks. These checks ran on the Cloud Linux machine, not a remote GitHub-hosted Ubuntu runner. No remote GitHub Actions run or manual GPU job is claimed until those jobs actually execute after review.

After adding the research PPO/SAC/TD3 pipelines, the complete locked CPU suite
passed **246 tests with 10 CUDA-dependent skips** in 121.79 seconds, with real CPU
compilation and native multiprocessing enabled. A fresh representative RK4-32
float32 native comparison passed basal, meal and challenge protocols for three
age-stratified subjects over 400 minutes. The separate source-bound CPU proof
also runs all four algorithm/architecture identifiers through full, paused and
resumed training. Retained evidence and its scope are linked from
[the learning study readiness record](rl-study-readiness.md).
