# Reproducing the GluCoEnv benchmarking and tuning study

Run commands from the repository root in this branch. The [paper](../../report/benchmark-tuning/main.tex) reports three studies of simulated insulin delivery. This code is for research in simulation only. It must never control a medical device.

## Choose the calculation

| Goal | Command | Inputs and outputs |
| --- | --- | --- |
| Inspect the exact design | `python -m research.benchmark plan --output design.json` | Writes all training parameters, source dependencies, evaluation recipes and original bank digests. No rollout. |
| Rebuild the saved findings | `python -m research.benchmark paper --output results/paper` | Uses the included measurements. Checks the search, tables, plots and comparison statistics on CPU. |
| Build the PDF too | `python -m research.benchmark paper --output results/typeset --pdf` | Adds three XeLaTeX passes and writes `results/typeset/main.pdf`. |
| Check the implementation | `python -m research.benchmark probe --device cpu --width 2 --output results/probe-cpu` | Runs 44 small fits covering all 14 approaches, donor transfers, frozen-policy checks and grouped training. Writes 72 fixture endpoints. |
| Repeat on a free GPU | `python -m research.benchmark probe --device cuda --width 2 --cuda-graphs --output results/probe-cuda` | Uses fused RK4 and tests graph execution for eligible groups. |
| Train new policies | Follow [New runs](#new-runs). | Uses the frozen configuration roster. Each full fit is a separate scientific replicate. |

The first three commands and the probes can run without any of the original campaign directories. Each build needs a **new output directory**. Use a new filename for each plan. The paper command starts without generated tables, figures, configurations or check files and compares their regenerated contents against the references. It also reconstructs the 44 nonbaseline PPO proposals in each cohort and the selection decisions from development scores. See the [data and paper guide](../../report/benchmark-tuning/README.md) for the input inventory.

## Installation

Use a checkout of this branch, including `research/` and `report/`. The experiment commands run from source. Create a Python 3.10 environment and select the CPU or CUDA 11.8 PyTorch 2.2.0 build following the [installation guide](../../README.md#installation). From the checkout run

~~~bash
python -m pip install -e '.[benchmark,dev]'
python -m research.benchmark --help
python -m pytest -q -rs
~~~

The tested environment used Python 3.10.12, PyTorch 2.2.0+cu118, Triton 2.2.0, NumPy 1.26.3, pandas 2.2.1, SciPy 1.15.3, Matplotlib 3.8.3 and pytest 8.3.5. The simulator dependency versions are in [pyproject.toml](../../pyproject.toml). Linux, a compatible NVIDIA driver, a C compiler and Python development headers are needed for CUDA. For a paper-only environment without PyTorch see [BUILD.md](../../report/benchmark-tuning/BUILD.md). The reference PDF uses TeX Live 2026 with TeX Gyre Termes, Heros and Termes Math. Different fonts can change pagination. Library or font changes may also change generated figure bytes. Investigate any difference before accepting the new output.

## What is frozen

[schedule.csv](schedule.csv) has one line per reported score, with identifiers and a SHA-256 digest of the scenario bank. No outcome columns enter the training scheduler. [design.py](design.py) resolves each line to one source fit, expands dependencies and deduplicates shared work. Separate studies reuse names but have different seeds. The numbers below count each policy or cost fit once. A validation, test or stress score is an endpoint, even if it reuses an earlier fit.

| Study argument | New fits | Scores | Purpose |
| --- | ---: | ---: | --- |
| `short` | 68 | 92 | Study I, 819,200 decisions per online fit, including the sources for fixed-data methods |
| `long` | 84 | 124 | Study I, 8,192,000 decisions, two development seeds and five fresh seeds for finalists |
| `checkpoint` | 20 | 40 | Separate adult replication. Final and earliest maximum-validation-TIR checkpoints from the same training histories, including initialization. |
| `hard-stress` | 0 | 40 | Reuse the long fresh fits for seven scored hard-scenario days |
| `attenuation` | 0 | 47 | Uniform and trend-dependent reductions of the short frozen CrossQ policy and comparison controls |
| `cost-rerank` | 2 | 10 | Adolescent frozen CrossQ and a learned cost critic, compared with the same short controls |
| `online-cost` | 2 | 2 | Adolescent CrossQ with a public-sensor cost during long training |
| `II` | 302 | 402 | 252 development fits, 50 fresh fits and 100 separate evaluations |
| `III` | 242 | 462 | 132 development fits, 110 fresh fits and 220 separate evaluations |
| **Total** | **720** | **1,219** | **702 online fits and 18 fixed-data or cost fits** |

The three studies accounted for 910,950,400, 2,473,984,000 and 1,982,464,000 online decisions. A new full execution is expensive. Historical GPU time includes shared workers, which affects the cost of each fit. The included implementation preserves the experiment definitions. It does not claim to recreate the original mixed-worker allocation, historical deadlines or exact floating-point trajectories. The original model weights, full rollouts and every historical worker are outside this branch. Results are reproducible from the included extracts without those materials.

### Methods and locations

| Paper entry | IDs or settings | Implementation under [glucoenv/learning](../../glucoenv/learning/) |
| --- | --- | --- |
| PPO | `ppo-feedforward`, `ppo-delayed-credit`, tuned settings, wide and residual encoders | `ppo.py`, `train.py` |
| SAC | `sac`, `sac-width174`, `sac-utd16` | `offpolicy.py`, `replay.py` |
| TD3 | `td3` | `offpolicy.py`, `replay.py` |
| CrossQ adaptation | `sac-crossq`, full and half actor rates, optional critic weight projection | `candidates.py`, `variants.py` |
| Truncated quantile critics | `sac-tqc` | `tqc.py` |
| SimBa adaptation | `sac-simba` | `candidates.py` |
| Windowed LSTM-PPO | `ppo-windowed-lstm` | `ppo.py` |
| Predictive PPO | `ppo-predictive-lstm` | `ppo.py`, masked successor data in `train.py` |
| Implicit Q-learning | `iql`, `iql-crossq-data` | `offline.py` |
| Flow Q-learning | `fql`, `fql-crossq-data` | `offline.py` |
| IQL with model-based lookahead | `iql-model` | `offline.py` |
| Simple policy optimization | `spo-1`, `spo-2`, `spo-3`, `spo-parent`, `spo-refine` | `variants.py` |
| PPO-Lagrangian | `lag-001`, `lag-010`, `lag-100` | `variants.py` |
| Constraint-sensitive policy optimization | `cspo-010` | `variants.py` |

The [logged-data runner](logged.py) verifies the matching source, seed and complete unwrapped replay. It exposes five chronological prefixes of 163,840 rows. The update target at size N is floor(max(0, N − 10,000) / 32). The model uses the IQL actor and value at the same prefix, with one quarter of the IQL update allowance, three models and rotating audit rows. The cost follow-up uses the separate [cost specification](cost-rerank-protocol.json) and its full CrossQ replay. Frozen adaptations are in `costs.py` and the online cost agent is in `candidates.py`.

### Search and replication

| PPO setting | Identifier | Learning rate | Clip | Epochs | Discount | GAE decay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, both cohorts | `ppo-feedforward` | 0.0003 | 0.2 | 5 | 0.99 | 0.95 |
| Adult Tuned PPO | `ppo-c-15` | 0.0002372824171268572 | 0.1 | 10 | 0.995 | 0.95 |
| Adolescent search setting | `ppo-refine-01` | 0.0002211466152677713 | 0.2 | 10 | 0.995 | 0.90 |

GAE means generalized advantage estimation. All three settings use entropy weight 0.001, a minibatch of 1,024 examples and separate two-layer networks with 64 units per hidden layer. The [four configuration records](../../report/benchmark-tuning/settings/) include both optimizers and ten replication training seeds. Baseline PPO remains the adolescent reference. The adolescent search result was exploratory.

[search.py](search.py) reconstructs the Study II Sobol sequence, local refinements, single changes and joint changes in that order. Each stage uses the preceding development rankings. It checks the two PPO promotions and the challengers extended from two to five seeds, then verifies the final nominees against the selection lock. The [constraint calibration](cost-budgets.json) records the two final 80-rollout windows used to derive the adolescent targets. The [paper checks](../../report/benchmark-tuning/analysis/crosscheck.py) also regenerate the Study III Sobol settings and clipping-by-epoch comparisons.

A training rerun uses these **previously locked settings**. It deliberately keeps the same entrants even if a rerun changes the ordering of development scores. The code cannot silently promote a method using fresh test performance. Study III is the manuscript subset of a larger study. Only the reported methods, controls and sensitivity experiments are included. No previous research branch needs to be checked out or merged.

## New runs

The following example trains one fresh adult Tuned PPO policy. It reuses that policy for both evaluation windows. Use a free, qualified CUDA device, a dedicated output root and a single writer. All paths in the training receipts are absolute, so keep the output root in place for continuation.

~~~bash
run=results/adult-example
python -m research.benchmark preflight --study III --cohort adult --method ppo-c-15 --seed 12200001 --output "$run"
python -m research.benchmark train --study III --cohort adult --method ppo-c-15 --seed 12200001 --output "$run"
python -m research.benchmark evaluate --study III --cohort adult --method ppo-c-15 --seed 12200001 --output "$run"
python -m research.benchmark summarize --study III --cohort adult --method ppo-c-15 --seed 12200001 --output "$run" --target results/adult-example-summary
~~~

One pair cannot establish a replicated gain. Partial selections produce descriptive estimates and an incomplete-comparison status when required controls or seeds are missing. Use the complete roster for the full set of matched comparisons.

~~~bash
run=results/manuscript-rerun
python -m research.benchmark preflight --output "$run"
python -m research.benchmark train --output "$run"
python -m research.benchmark evaluate --output "$run"
python -m research.benchmark summarize --output "$run" --target results/manuscript-summary
~~~

Use `--study`, `--cohort`, `--phase`, `--method` and `--seed` to select a subset. Filters select **endpoints**. Training includes the source fits needed for the requested rows. For example, selecting `--study hard-stress` trains missing long-study sources. Selecting `--study checkpoint` has only test endpoints, since tracking was used internally to choose checkpoints. Use identical filters across stages. Phase `dev` denotes development, `confirm` denotes fresh-fit tracking, and `test` and `stress` denote independent evaluations. Inspect the plan first.

### Execution, interruption and storage

- Each full policy uses 160 environments, equally weighted across ten subjects and two training scenarios. A PPO rollout contains 128 steps per environment. The task uses GuardianRT histories, continuous infusion, float32 fused RK4 with 32 substeps and the original reward and resets. No full training command falls back to CPU.
- The reference path uses one policy at a time. On a qualified workload use the same `--width N` and optional `--cuda-graphs` flags for preflight and training. Eligible feedforward PPO, SAC and TD3 seeds of one method, phase and cohort run together with independent states, native random draw order, optimizers and actor exports. Extra learners, short development SAC donors, checkpoint comparisons and leftover singletons stay on the reference path. Width never changes the budget or the 160 environments per policy.
- Run probes on disjoint seeds before choosing hardware or changing execution mode. Use [the batched benchmark](../../benchmarks/batched_training.py) and the [tests](../../tests/) to check updates, isolation, terminal masks, resume and export. Confirm the full-size schedule in preflight, compare representative learning trajectories and end-to-end rates on separate qualification streams, and use only a scientifically equivalent configuration. The short fixtures do not establish long-run parity. Appendix G documents why a historically faster implementation was excluded.
- Preflight estimates per-group memory. The runner checks current GPU, host and disk availability again before each launch. The disk check covers temporary snapshot headroom. Plan separate storage for all retained checkpoints, preemption attempts, events and traces. A million-row replay alone is about 201 MB before serialization. If a group cannot fit, split it before it starts or use a larger device.
- Rerunning training skips verified completed records. For a paused online attempt, inspect `checkpoint.json` and repeat the original train command with `--resume`, the same grouping and the same output root. A new attempt retains the parent's time charge and checkpoint lineage. Never shrink replay or budgets to continue. Logged-data snapshots are prefix evidence. Interrupted offline fits and failed evaluations require a fresh output location. Keep the original attempts for accounting.
- The output design lock binds the input files, learner and simulator code and probe mode. Changes require a separate output root. Keep the repository unchanged during training. Do not mix probe data, new-run measurements or original extractions.

### Evaluation and analysis

The [protocol appendix](../../report/benchmark-tuning/sections/protocol.tex) lists the seed ranges. Each standard tracking bank has two moderate and two hard draws per subject over one day. A fresh test has four daily schedules per scenario (easy, moderate and hard), one day of burn-in and two scored days. Stress has four hard schedules, one burn-in day and seven scored days. Study I follow-ups have separate banks as specified in the JSON protocols here. The roster checks the exact scenario-bank digests. The same simulated subjects appear in training and evaluation. This measures generalization to new draws within each cohort.

[results.py](results.py) verifies every patient's exposure, computes equal-patient means and compares the same training seeds and evaluation bank. It chooses the strongest of baseline PPO, SAC and TD3 separately for time in range (TIR) and cumulative reward. Safety allows no increase in time below 70 or 54, low-40 excursions or resets, and at most one additional percentage point above 180. Confirmation requires gains on every pair. Study I evaluates the endpoints separately. Studies II and III require both. Stress is reported separately. The 95% intervals use Student's t across paired training seeds without a multiplicity correction.

| File under a new run or summary | Meaning |
| --- | --- |
| `design-lock.json`, `fits/…/receipt.json` | Code and input hashes, resolved source checkpoint, policy, tracking metrics and result digest |
| `training/<group>/attempt-*/` | Original attempts, configs, events, evaluations, checkpoints and per-policy exports |
| `scores/…/source.json`, `evaluation/metrics.json` | Fixed source and separate evaluation evidence, with compressed traces |
| `endpoints.csv`, `patients.csv`, `summary.csv` | Absolute seed, subject and method results for the requested selection |
| `decisions.json` | Matched contrasts, intervals, pair wins, safety failures and missing comparisons |
| `costs.csv` | Unique source fits including donor and prior dependencies, checkpoint digests and elapsed seconds. Count each shared group result only once for elapsed group time. |

The archived paper and new-run summaries are separate products. The paper command verifies historical numbers. Repeating the fits provides new evidence with its own numerical variability, learning curves, cost and failure records.
