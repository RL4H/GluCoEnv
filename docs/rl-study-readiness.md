# Learning study readiness and retained data

The simulator and short PPO timing commands are implemented. A complete learning-quality study is **not executable yet**. `benchmarks.ppo` runs genuine rollouts and optimizer updates, but it does not produce validated learning curves, complete checkpoints, fixed evaluation banks, physiological trace metrics or SAC/TD3 trials. Its finite-update checks must not be presented as evidence of policy convergence or treatment quality.

The [Isaac Gym study protocol](isaac-gym-study.md) maps the supplied paper to the proposed report figures. This document supplies a machine-checkable design and identifies the implementation still required. No GPU learning result is generated or inferred here.

## Implemented foundation and admission gates

| Component | Current evidence | Requirement before a learning-quality claim |
| --- | --- | --- |
| Simulator correctness and CPU execution | Numerical reference gates, component tests and genuine PPO update tests exist. | Repeat qualified numerical tests on the target GPU/precision/solver and chosen heterogeneous batch sizes. |
| Policy collection | Windowed LSTM PPO, device-resident normalization and rollout collection are implemented. | Correct bounded-action likelihood, likelihood/gradient tests, independent optimizer counters, full learner/evaluation loop and real GPU execution. |
| Action likelihood | Historical Gaussian samples are clipped to `[-1,1]`, then evaluated with an ordinary Gaussian density. | Implement an explicit transformed distribution, such as `tanh(Normal)`, with its stable exact log-Jacobian. Check log density against a trusted transformed-distribution implementation, finite edge gradients, stored/recomputed likelihood equality and action bounds. Treat this as an algorithm change, separately labeled from simulator speed. |
| Evaluation metrics | `experiments/learning_metrics.py` summarizes actual recorded JSONL intervals; threshold/reset/time weighting tests pass. | Add the collector, frozen banks, complete fixed exposure checks, separate plasma/interstitial/CGM and insulin traces, per-episode returns, all failure statuses, and equal patient weighting. |
| Checkpoints and resume | Existing `ActorCritic.save` only saves model objects and is not a complete resume contract. | Atomic policy/value, optimizers, normalizer, RNG, configuration, counters and supported simulator continuation state. Test reload evaluation and interrupted/resumed behavior. |
| Architecture comparison | Current LSTM encoder is implemented. | Implement a feedforward encoder with identical history information. Count parameters and optimizer work; do not call two PPO architectures different algorithm families. |
| Other algorithm families | SAC and TD3 are design entries only. | Implement or integrate tested GPU-resident replay collectors/learners, terminal/truncation behavior, target networks and update accounting. Qualify a maintained library/adapter using transfer profiles and scientific tests before adopting it. |
| Research endpoints | Proposed outcomes and budgets are specified below. | Register the quality threshold, safety-metric constraints and sustained-crossing rule before confirmatory runs. A null threshold means time/cost-to-quality remains undefined. |

The current encoder consumes 12 five-minute CGM/insulin samples: a **one-hour window**. Its LSTM hidden/cell states are initialized again for each decision. This is not persistent recurrent PPO, and the rollout horizon is not its BPTT sequence length. A four- or six-hour observation-history ablation needs an environment observation API and shape tests first; changing only `args.feature_history` does not extend the hardcoded sensor-history buffer. Persistent recurrent PPO would additionally need sequence minibatches, hidden-state storage/masking and boundary tests.

The canonical implemented-encoder design identifier is `ppo-windowed-lstm`. True episode-recurrent PPO is recorded separately as an unimplemented future variant and generates no trials. It is not an alias for the current windowed encoder.

## Immutable design manifests

```sh
python experiments/learning_plan.py --profile minimal \
  --output /tmp/learning-minimal.json
python experiments/learning_plan.py --verify /tmp/learning-minimal.json
```

The generator refuses to overwrite a file, records source identity and seals the canonical payload with SHA256. Verification detects a modified design. These are `manifest_type=learning-study-design`, `executable=false`, `readiness=blocked` documents; they intentionally have no training command and are incompatible with the throughput matrix runner. A source change or scientific amendment requires a newly generated manifest and retained previous version. A hash establishes content identity, not that missing code is implemented.

Profiles for the default windowed-LSTM PPO design are:

| Profile | Composition | Trials | Summed hard wall caps |
| --- | --- | ---: | ---: |
| Engineering pilot | Two `N` settings × two engineering seeds × interaction/wall debug views, each capped at 15 minutes | 8 | 2 hours |
| Minimal confirmation | `N=36,144,288` × five seeds × both budget views | 30 | 60 hours at two hours per trial |
| Full system/learning contrast | Five fixed-batch `N` settings × five seeds × both budgets, plus three fixed-24-hour controls × five seeds × both budgets | 80 | 160 hours at two hours per trial |
| Report core within the US$100 project design | Minimal windowed-LSTM PPO 30, one `N=144,H=256` windowed-LSTM rescue 10, `N=144` feedforward PPO 10, SAC 10 and TD3 10; every setting has five seeds and both budgets | 70 | 140 hours at two hours per trial |

These counts describe this generator exactly. They are not interchangeable with an alternative allocation that replaces some PPO trials with different algorithms. `--algorithms ppo-windowed-lstm ppo-feedforward sac td3` adds explicit blocked architecture/family trials; it does not implement them. `--include-rescue` and `--include-exploratory` likewise add trials and caps. Always read the resulting count and its exact job list before budgeting.

The `report-core` preset selects those exact 70 blocked trials **before sealing**, declares all four algorithm/architecture identifiers, and rejects generic algorithm/rescue/exploratory overrides. Selection cannot depend on trial outcomes or silently drop failed seeds after sealing. Feedforward PPO and SAC/TD3 remain missing implementations; their design entries are not runnable learners. True episode-recurrent PPO is not substituted for the windowed-LSTM encoder.

```sh
python experiments/learning_plan.py --profile report-core \
  --output /tmp/learning-report-core-100.json
python experiments/learning_plan.py --verify /tmp/learning-report-core-100.json
```

Its advisory **total project budget is US$100**: US$5 engineering pilot, US$70 core trial compute, US$5 second-GPU confirmation and US$20 reserve. At a verified compute quote no higher than US$0.50/hour, the 140 summed trial-hour caps cost at most US$70 in trial compute. This is an allocation ceiling, not a current market quote, completion estimate or rental authorization. All billed setup/idle time, storage, transfer, billing rounding and both machines must still fit the project total; a reserve is not automatic permission to spend it. A higher quote, readiness failure or insufficient pilot learning rate requires stopping or sealing a newly reduced design before exceeding allocations. Never remove mandatory seeds or hide censored runs to make a report appear complete.

The report core has 35 fixed-interaction trials at 4,718,592 interactions each (165,150,720 planned interactions) plus 35 fixed-wall trials with two-hour caps. Timing the intended learner on the rented GPU determines whether the interaction trials finish under their caps; the current CPU/timing evidence cannot promise convergence or every report figure under US$100.

A supplied `--hourly-rate` produces only `summed hard caps × quoted rate`. For example, US$0.50/hour gives US$30 and US$80 maximum trial-compute allocations for the minimal/full defaults, before additional setup, storage, transfer and billing minima. This is neither a current provider quote nor a runtime/convergence forecast. Estimated runtime is deliberately `null`. Use measured end-to-end training rates for each intended `N,H,algorithm`, plus evaluation/checkpoint/setup times, to form a later forecast. Patient-core FPS is unsuitable for that calculation, and SAC/TD3 need their own rates.

Only an initial bounded engineering rental is warranted before the missing learner gates are resolved. A four-hour first allocation can be capped for setup, CUDA correctness, profiling and the existing short timing pilot; it does not purchase or complete the blocked learning study. End the rental if prerequisites fail and shut the provider instance down separately. The design's future two-hour debug-trial allowance is not a promise that setup or validation will fit the remaining two hours.

## Population, experience and temporal context

Training uses subjects `001–006` from each of adolescent, adult and child groups: 18 unique patients. Validation uses `007` from each age group; final tests use `008–010`: nine held-out subjects. Every training `N` is a multiple of 18, so subject representation is exactly balanced. An `N=16` study cannot contain that cohort and must be a separately named single-subject/subcohort experiment.

The primary pairs are `(N,H)=(18,1024),(36,512),(72,256),(144,128),(288,64)`, holding fresh experience per PPO update at `B=N×H=18,432`. Minibatch size 1,024, actor/value epochs, learning-rate schedule, observation information, physical action mapping, reward and task parameters remain fixed. The exact interaction target is `18,432×256=4,718,592` per seed, avoiding different final-rollout overshoots. Actor KL stopping can reduce actual policy updates; record real counts rather than treating epoch arithmetic as measured optimizer work.

At five minutes per decision, these horizons cover 85.3, 42.7, 21.3, 10.7 and 5.3 hours. The optional `N=576,H=32` and `N=1152,H=16` probes reduce the rollout to 2.7/1.3 hours; they are explicit temporal-credit experiments. Short rollouts can still bootstrap, so do not declare them invalid without evaluating value/advantage error and outcomes. Long insulin/glucose delays motivate the contrast, not a claim that a robotics horizon transfers unchanged.

`--include-rescue` doubles each selected horizon and fresh batch to 36,864; its 128-update target remains the same total interactions. It changes optimization frequency and collected batch, so label the changed algorithm workload. The fixed-24-hour control uses `H=288` at `N=36,144,576`. Its batches differ and its exact interaction target is **5,308,416**, a common full-rollout multiple. Comparisons to primary runs must use common interaction checkpoints or explicitly acknowledge the different final budget; never call their final checkpoints equal-sample comparisons.

The wall-budget view records actual inclusive elapsed time, including initialization, compilation, collection, optimization, evaluation, serialization and checkpoints. The interaction-budget view is successful only when its exact interaction target is reached; hitting its safety wall cap first is an incomplete/censored trial. Five training seeds `0–4` are reserved for confirmation. Engineering seeds `100,101` do not replace them or enter confirmation error bars.

Off-policy candidates do not have PPO's `N×H` fresh rollout batch. Their provisional contract uses replay capacity in individual transitions, 10,000 initial random transitions, minibatch 256 and one gradient update per 32 new individual transitions (eight replay examples sampled per new transition). Carry fractional update credit across vector steps with an integer accumulator; one update per vector step would change the update-to-data ratio with `N`. Record critic/actor updates separately, TD3 delay, target update cadence, replay age/occupancy, sampled examples and GPU transfer cost. These settings require validation/tuning on the validation split; they are not already established efficient defaults.

## Evaluation and data contracts

The manifest freezes training scenarios `easy/moderate`; validation uses `moderate/hard`, and final tests include `easy/moderate/hard` on held-out patients. Validation may guide declared hyperparameter selection; final test scores cannot. Evaluate SBB, basal and random-action sanity controls on identical banks. Declare that SBB uses patient-specific clinical parameters and meal announcements not present in the primary RL observation; it is a privileged treatment-strategy reference, not an equal-information algorithm baseline. Final-budget checkpoints are primary; validation-selected checkpoints are a separately labeled secondary result.

The design calls for validation at initialization and every 16 primary updates (294,912 interactions), plus the final checkpoint; the wall-budget view also records scheduled checks against actual elapsed wall time. Validation uses three held-out patients, two scenario strata and three frozen meal/CGM seeds, with 24-hour burn-in followed by 48 scored hours. Final tests use nine patients, three scenarios and ten independent frozen seeds, with 24-hour burn-in and seven scored days. Evaluation overhead and checkpoint-selected test-bank multiplication can be material; measure it before booking the full study. A full test bank at every optimizer update is unnecessary.

Every replica receives the same fixed elapsed simulated exposure. Preserve catastrophic terminal/reset records, count time-to-first-terminal with censoring, and continue counting post-reset exposure; omitting failed patients produces survival bias. Repeated daily meal schedules, burn-in handling and reset semantics must be retained with the manifest. These are simulated biochemical outcomes, not clinically adjudicated severe hypoglycemia or clinical efficacy.

Record instantaneous one-minute **plasma glucose** `states[:,3]/VG` (physiological state4, Gp/VG) and **subcutaneous/interstitial glucose** `states[:,12]/VG` (state13, Gsc/VG) separately from native-cadence sensor CGM. `patient.observation()` returns the latter interstitial quantity. The public `info['BG']` is a five-minute interval mean of that interstitial observation with GuardianRT; it is not instantaneous plasma glucose. The historical native-reference BG label follows the native Gsub observation convention, while its all-13-state checks also compare plasma state4. This quantity clarification does not change those numerical qualifications.

The recorder specification uses `plasma_glucose`, `interstitial_glucose` and `cgm` source tags, plus requested/applied insulin, meals, reward, episode IDs and terminal/truncation flags. The compatibility tag `blood_glucose` is accepted **only for actual plasma input**; it must not relabel `patient.observation()` or `info['BG']`. `sample_interval_mean_bg` explicitly identifies the interval-mean interstitial legacy output. The metric utility keeps all source tags separate and records their quantity definitions; a truthful collector is still required. Computing threshold metrics from an interval mean answers a different question from instantaneous plasma, interstitial or sensor metrics.

A JSONL interval for the metric utility has:

```json
{"evaluation_id":"checkpoint-001-bankA","patient":"adult#008","scenario":"hard","replica_id":"seed20000","episode_id":"0","elapsed_minutes":0,"duration_minutes":1,"glucose_mg_dl":110,"glucose_source":"plasma_glucose","scored":false,"terminated":false}
```

The example defines a schema, not measured data. Durations must describe actual covered intervals; clocks begin at zero, remain contiguous across resets and cannot restart with patient time-of-day. A new episode follows a recorded terminal interval and has a unique ID. `scored=false` preserves burn-in exposure without adding it to scored outcomes. Supply `reward` only at its actual decision cadence; never repeat a five-minute reward across minute rows. Input gaps, nonfinite glucose, duplicate/overlapping intervals and empty/no-scored traces fail.

```sh
python experiments/learning_metrics.py --trace real-evaluation.jsonl \
  --output /tmp/evaluation-summary.json
```

The output retains input SHA256, duration-weighted TIR `[70,180]`, TBR `<70/<54`, TAR `>180/>250`, mean glucose, biochemical proxy excursions/episodes, terminal counts, first-terminal censoring, actual reward samples and observed patient-days. It does **not** certify bank completion, create learning curves, infer missing rewards, count clinical severe events or estimate confidence from correlated time samples. A full evaluator still needs per-episode returns, insulin totals/variability, complete-bank/horizon checks and learned-policy/checkpoint identity.

Retain per-update interactions, applied `N,H,B`, actor/critic optimizer counts, real rollout/normalization/optimizer/evaluation/I/O times, actual wall-clock position, KL/entropy/gradients and checkpoint IDs. Store interval numerators/denominators and raw typed traces rather than percentages alone. Keep source/configuration/bank/checkpoint hashes joinable. GPU event, synchronized wall and host submission timings are different measurements and need different labels.

Curves must show both quality versus interactions and quality versus inclusive wall time. Aggregate patient/scenario strata with equal prespecified patient weights inside each independent training seed, then report the five seed curves and mean/sample standard deviation. Bootstrap at seed/run level for confidence intervals; do not treat thousands of glucose samples as independent training runs. Show incomplete/censored seeds and the number contributing to each curve segment. A time/cost-to-quality plot remains blocked until its threshold and sustained crossing rule are registered.
