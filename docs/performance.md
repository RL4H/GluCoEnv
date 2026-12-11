# Performance and validation study

The study separates numerical fidelity, simulator throughput, and useful RL training. A faster simulator is useful only when the target patient dynamics and learning task remain valid. CPU measurements do not establish GPU speedups. The scripts retain failed tests and capacity limits as evidence.

## What is implemented

- `benchmarks.reference` compares deterministic, identical one-minute insulin/meal inputs, patient parameters, initial conditions, blood glucose and all 13 states against native Simglucose 0.2.11 in an isolated Python environment. It excludes stochastic sensor noise when establishing dynamics parity.
- `benchmarks.throughput` measures patient-core transitions separately from complete sensor-interval environment transitions. It supports optimized GluCoEnv, an archived original GluCoEnv package, and sequential native Simglucose. Initialization, cold first step, warmup and repeated steady-state timings are separate.
- `benchmarks.ppo` measures real policy rollout and optimizer updates. Its timing CLI explicitly disables evaluation by default; the normal trainer's evaluation policy is separate. These short timing runs do not measure policy convergence.
- `benchmarks.pool` measures native Simglucose with spawned workers, fixed patient partitions and an RPC for every simulated minute. It includes online IPC overhead and reports parent/worker resource use. The pilot/full plans include this separate host-resource baseline.
- `experiments/make_plan.py` generates explicit job lists, and `run_matrix.py` runs them with argument arrays rather than shell interpolation. Each performance job depends on the matching solver/precision/device correctness result. Each run retains its plan, every status, logs, result JSON, Git revision/diff and a source archive with SHA256. The runner never overwrites an output directory.

No GPU run is implied by the presence of these scripts. Read each result's hardware, effective precision and status before using it.

The actual CPU runner completed all 14 development-smoke jobs in 49.97 seconds on 11 December 2026: both three-subject/120-minute dynamics gates, eight GluCoEnv timing jobs, two native Simglucose timing jobs and two real PPO jobs passed. The retained [result bundle](results/cpu-pipeline-smoke-2026-12-11.json) contains every result and status. Other CPU validation/compilation work ran concurrently; these timing numbers demonstrate that the pipeline runs, not a controlled speedup experiment. In particular, this smoke result does not qualify RK4 with eight substeps for all 30 subjects over a full day; that requires its separate full gate.

A later [final integration check](results/cpu-final-integration-2026-12-11.json) passed the updated 32-substep RK4 gate with explicitly tightened native tolerances, repeated the identical request with verified cache hits for all three protocols, and ran its dependent batch-16 patient timing job. This checks the final command schema and cache/gate orchestration; it does not substitute for GPU execution or a controlled performance measurement.

## Reproduce the CPU development study

Use the development environment and the separate native reference interpreter prepared according to `benchmarks/requirements-reference.txt`. From the repository root:

```sh
source /workspace/.glucoenv-onboarding/activate.sh
python experiments/make_plan.py --profile cpu-smoke --output /tmp/glucoenv-cpu-plan.json
python experiments/run_matrix.py --plan /tmp/glucoenv-cpu-plan.json \
  --reference-python /workspace/.venvs/simglucose/bin/python \
  --output results/cpu-smoke-001 --dry-run
python experiments/run_matrix.py --plan /tmp/glucoenv-cpu-plan.json \
  --reference-python /workspace/.venvs/simglucose/bin/python \
  --output results/cpu-smoke-001
```

The small plan covers adolescent/adult/child representative subjects, three protocols over 120 minutes, two batch sizes, both simulator layers, Simglucose and short PPO updates. It is a development check, not a substitute for all-subject full-day validation. A failed parity gate blocks that configuration's performance jobs. Failed convergence probes remain visible even if a finer-step method succeeds.

To benchmark the original code, export baseline commit `ceee3ae96e647979af8bee80c7f3a8df0b9a88b2` to a new external directory using `git archive`; this preserves the shared checkout and does not require a worktree. Pass that directory as `make_plan.py --legacy-root /path/to/baseline`. The historical public environment normally uses float32 and has a meal-digestion unit discrepancy versus current Simglucose. The patient-only harness can explicitly select effective float64 for a matched-precision comparison; inspect each result's `effective_dtype` rather than inferring precision from its age. Compare its no-meal patient timing to optimized float32 separately from matched float64 Simglucose comparisons; never attribute changed physiology to optimization. The CPU smoke plan uses optimized float64 only, so its optional legacy float32 measurements have no matched-precision speedup counterpart; use the pilot/full plan's float32 jobs or an explicit matching run before calculating an original-code speedup.

## Accuracy gates and convergence

Run all 30 parameterized subjects for at least 1,440 simulated minutes under `basal`, `meal` and `challenge` protocols. Include meal onset/offset, meal queues, bolus changes, and high/low glucose portions in the traces. The reference CLI checks parameter/schedule identity, finite values, BG maximum absolute error and normalized maximum full-state error. Its initial engineering thresholds are BG error <=0.5 mg/dL and state error <=0.002 using `abs(error)/max(1, abs(reference))`. These are provisional numerical thresholds, not clinical equivalence margins. State-wise units and the denominator must be retained with the results.

Evaluate fixed RK4 with 2, 4, 8, 16, 32 and 64 substeps per minute against the same native reference. Plot maximum/RMSE BG and each state's error against the step size. Refine the native reference tolerances or use an independent high-accuracy integration before attributing a plateau to GluCoEnv. A small BG error alone does not establish all-state correctness. Select the coarsest configuration that passes every predefined gate; do not relax gates after seeing speed. Float32, float64, CUDA and compiled RHS each need independent checks. Adaptive integration across a batched tensor shares an error norm, so validate the same patient both alone and in heterogeneous batches and include the largest intended batch in the GPU study.

The expanded CPU validation found that eight substeps could pass the small representative smoke and still fail the full 30-subject/day state gate. Plain float32 RK4 with 32 substeps also failed the full challenge state gate (normalized error `0.01693`) despite BG error below its separate threshold. Persistent Kahan compensation for float32 RK4 increments resolved that accumulation error; the old failure is retained rather than replaced. The generated timing plans use 32 RK4 substeps.

All four CPU profiles now pass all 30 subjects, all three protocols and 1,440 minutes against the tightened native reference: adaptive Dopri5 float64 (maximum BG error `9.44e-5 mg/dL`, normalized state error `6.58e-7`), adaptive float32 (`0.01564 mg/dL`, `0.001637`), RK4-32 float64 (`1.15e-5 mg/dL`, `2.36e-4`) and compensated RK4-32 float32 (`6.06e-4 mg/dL`, `2.36e-4`). The final compensated float32 record combines three same-source per-protocol replays with verified native cache hits and records its source hash and derivation explicitly. See the retained [reference evidence index](../benchmarks/results/cpu/reference/index.json). These results qualify the measured CPU configurations under the engineering gates; every GPU and compiled configuration still must pass its own gate. The default production solver remains adaptive Dopri5.

Dynamics parity does not imply the two full environments are identical. CGM random generators and interpolation, risk/reward conventions, pump discretization, terminal/reset behavior and scenario policies require separate component tests and statistical checks. Sensor distributions should be compared using prespecified seeds, marginal/conditional moments and temporal autocorrelation, rather than requiring identical CPU/GPU random streams. The no-meal environment throughput profile holds the action constant and discloses sensor/reward differences; call it an implementation-workload comparison, not equivalent closed-loop treatment.

## GPU machine and software

The first paid experiment needs one NVIDIA CUDA-capable GPU with 24 GB memory, at least 8 host vCPUs, 32 GB RAM and enough local storage for wheels/traces. An L4, A10G or RTX 4090-class machine is a reasonable economical first target. Add an A100 80 GB-class machine only after the initial study; its FP64 capability and memory capacity make it a useful comparison to inference-oriented cards. Record exact GPU SKU, memory, driver, CUDA runtime, CPU model, host allocation, thread count and provider price. No current provider price is assumed.

Use a separate Python 3.10 GPU virtual environment with CUDA-enabled PyTorch/vision/audio builds that match the pinned 2.2.0/0.17.0/2.2.0 project versions; retain NumPy 1.26.3 and the other project pins. Keep the native Simglucose environment separate. Verify `torch.cuda.is_available()`, allocate a CUDA tensor, run the complete CPU test suite and then run `python -m pytest tests/test_cuda.py`. Explicitly run `GLUCOENV_TEST_COMPILE=1 python -m pytest tests/test_cuda.py` to exercise guarded GPU compilation checks; a bare pytest run can skip those checks and does not establish compiled-GPU support. Run all CUDA reference gates before timings. Construct environments on the intended target device; live `.to(...)` migration is not supported for the simulator. Do not use this CPU-only onboarding virtual environment as evidence that a GPU setup has been validated. Testing newer PyTorch, CUDA, compiler backends, Triton/Warp or custom kernels is a distinct ablation that must repeat all accuracy gates.

`bash experiments/setup_gpu.sh` prepares a separate `/workspace/.venvs/glucoenv-cuda` environment using official CUDA 11.8 wheels, the declared project pins, a fixed torchcubicspline commit and pytest. It preserves the CPU environment and creates `activate_glucoenv.sh` inside the GPU virtual environment to select writable compiler/font/package caches. It requires either uv or Python 3.10 and performs no driver installation, system sudo operation or TLS bypass. Its final preflight requires an actual CUDA allocation. The script passed Bash syntax validation only on this CPU host; its package installation and GPU preflight remain unrun. To change paths, set `GLUCOENV_GPU_VENV` and `GLUCOENV_CACHE_ROOT` before execution. Then use `source /workspace/.venvs/glucoenv-cuda/activate_glucoenv.sh` for the GPU tests and experiment commands.

Start with the bounded GPU pilot on the rented machine. Its eight all-subject/full-day reference gates cover CPU/CUDA, both precisions and adaptive/RK4 integration. Its throughput sweep uses CUDA batches 1, 32, 256 and 1,024 with three repetitions, 50 measured steps and ten warmup steps. Its short PPO jobs use two measured updates of 32 rollout steps at batches 32 and 256 on CUDA (batch 32 on CPU). Three native process-pool jobs use 1, 2 and 4 workers at batch 32. The default pilot has 75 jobs; each failed solver/precision gate blocks its dependent jobs. No GPU part has been run on the CPU onboarding machine.

```sh
python experiments/make_plan.py --profile gpu-pilot --output /tmp/glucoenv-gpu-plan.json
python experiments/run_matrix.py --plan /tmp/glucoenv-gpu-plan.json \
  --reference-python /path/to/simglucose/bin/python \
  --output results/gpu-model-run001 --dry-run
python experiments/run_matrix.py --plan /tmp/glucoenv-gpu-plan.json \
  --reference-python /path/to/simglucose/bin/python \
  --output results/gpu-model-run001 --hourly-rate 0.00 --currency USD \
  --timeout 600 --max-wall-seconds 3600
```

Replace `0.00` with the actual quoted hourly rate or omit the price arguments. There is no purchase or billing API in the runner. Its cost estimate is elapsed runner wall time times the supplied rate and excludes setup, billing minimums, storage and transfer. The timeout terminates the benchmark process group, including its workers. A wall-time budget records remaining jobs as `not_run_budget`, returns a failed/incomplete manifest and never implies that stopping the runner shuts down a rented machine. Check provider billing and shutdown separately.

After a successful pilot, estimate the larger budget using its recorded per-job wall times and the actual hourly rate. Jobs at unmeasured batch sizes remain uncertain; do not extrapolate linear GPU scaling as a measured fact. Generate `--profile gpu-full` only after reviewing that estimate. The default full plan has 410 jobs, including three seeds, longer timing blocks and the native worker sweep; it is deliberately not the first rental command. `--include-compile` adds separately gated experimental compiled-RHS runs. Compilation failure is recorded as failure; it never silently substitutes eager execution.

Known-coarse convergence probes are opt-in using `--include-convergence`, which adds separately recorded 2/4/8/16/64-substep checks. They are omitted from the default paid matrix to avoid rerunning known-invalid coarse candidates without an ablation question. A failed probe remains a failed reference result and can fail the overall manifest; the flag does not relax any gate. Use `--rk4-substeps N` only to select another candidate for independently gated experiments.

All generated native-reference requests explicitly use relative tolerance `1e-10` and absolute tolerance `1e-12`. The runner gives reference jobs a shared `reference-cache` directory inside the run output. Cache reuse is keyed by the exact native input request, native package/parameter/model-code probe and worker-code hash; stored trajectory arrays are checksum-verified and loaded without pickle. Cache misses, invalid-cache regeneration and hits remain in the result JSON. This amortizes native trajectories across precision/device/solver checks without treating an unrelated or modified cache as validation evidence.

## Measurement protocol

In the expanded full plan, use batch sizes 1, 16, 64, 256, 1,024, 4,096 and 16,384 on CUDA, stopping at a measured memory limit; CPU uses a shorter matrix. Run one GPU job at a time on an otherwise idle machine. For each solver, precision and batch size, retain initialization, cold-first-step/compilation, warmup and ten repetitions with seeds 0, 1 and 2. Randomize hardware/configuration order in follow-up confirmatory runs to expose thermal or clock drift. The generated plan's fixed order is reproducible but does not remove order effects. RK4 defaults to 32 substeps in generated timing jobs, subject to its matching correctness gate; coarser refinement probes are not silently eligible for performance claims.

CUDA timings must synchronize before and after the timed work. Device-only CUDA-event timings and a profiler trace should supplement wall timings when investigating launch gaps, synchronization or host/device copies. End-to-end wall time remains the primary experiment-cost metric. Report cold-start amortization as a function of total experiment length; do not omit compilation cost when a run is shorter than its break-even point. Retain CUDA allocated/reserved peak bytes and process peak RSS separately. CUDA allocator counters exclude driver/context and some libraries; add `nvidia-smi` process memory observations for whole-device capacity. Sample power or use a supported energy counter only when the machine exposes one, recording interval, idle subtraction and integration method. Otherwise report energy as unmeasured.

An OOM produces `capacity_limit` and larger sizes in the same ordered group become `skipped_after_capacity_limit`; neither is a successful timing. Other failed jobs, invalid JSON, zero-returncode JSON with failed status, timeouts and failed gates produce a failed manifest. An interrupted run remains interrupted. Check that every planned job has a status before analysis. Do not include warmup, OOM or failed gate results in throughput averages. Continuing-state timing repetitions are not independent patient-day trials; use independent process launches and reset trajectories for confirmatory uncertainty estimates.

Report both transitions/s and simulated patient-minutes/s: a core transition is one minute; a GuardianRT environment transition is five minutes. Compute paired speedup only for matched workloads, effective precision, hardware allocation and horizon. Summarize medians and bootstrap 95% intervals over independent run-level samples, retaining raw samples and the bootstrap seed. Distinguish GPU-vs-CPU acceleration from improvements over the original implementation on the same device. Do not pool unlike patient-core, environment and PPO quantities.

The `throughput` command's native Simglucose baseline is sequential on a single thread. The separate `pool` command supplies the host-resource study: 1, 2, 4 and 8 workers with explicit CPU allocation, including one round of Pipe/pickle IPC per simulated minute. It returns all 13 states and includes scheduling/serialization overhead. It is one specific online interface, not a claim that this is the fastest possible Simglucose parallelization. It measures the patient-core workload; no parallel full sensor/environment or shared-memory implementation is implied. Keep total host CPU allocation fixed and report coordinator plus native-worker CPU time and memory rather than comparing one GPU against an unspecified CPU pool. The Python resource-tracker helper is not included in those attributed process totals.

An actual extra [native-pool smoke result](results/cpu-pool-smoke-2026-12-11.json) passed through the matrix runner with two workers, four subjects, ten steps per repetition and two repetitions. Like the main CPU smoke, this is a pipeline check rather than a controlled multicore scaling result.

## RL experiment quality and research cost

The PPO timing matrix varies environment count while measuring real rollout/optimizer work with evaluation explicitly disabled. It is not a learning-efficiency result. For the research report, repeat a fixed-total-environment-interaction study and a fixed-wall-budget study using at least five training seeds, held-out subjects/scenarios and identical evaluation horizons. Log optimizer updates, interactions, reward, TIR/TBR/TAR, severe event rates and completed simulated days. Keep batch size, rollout length, discounting, episode truncation and optimizer schedule explicit when parallelism changes. Report confidence intervals and time/cost to a predefined quality threshold, and show cases where higher throughput reduces sample efficiency.

The legacy `benchmarks.ppo` path retains the historical clipped-Gaussian action sampler. A finite
optimizer update is not proof that clipping gives an exact bounded-action
likelihood. Before a learning-quality claim, compare a correctly transformed
bounded distribution (with its Jacobian correction) as an explicit algorithm
ablation. Do not attribute a different sampler's learning behavior to simulator
speed. The timing study also excludes evaluation only where its manifest says
so; evaluation-inclusive experiment cost needs a separate matched workload.

Add profiler ablations for endpoint-only ODE outputs, tensor state layout, fixed versus adaptive integration, precision, compiled RHS, sensor generation, reset cost and PPO transfers/logging. New libraries should earn adoption through measured numerical fidelity, maintenance cost and end-to-end benefit. The immediate architecture preference is batched contiguous tensors and on-device policy/simulator state; custom kernels, CUDA graphs and multigpu training are follow-up experiments, not established improvements.

## Profiling dispatch and device residency

The reusable profiler excludes cold setup/compilation and warmup before it
captures active simulation steps. Start with one active step: detailed traces
can be hundreds of megabytes, especially for eager fixed-step integration.

```sh
python -m benchmarks.profile --device cuda --solver rk4 --substeps 32 --compile \
  --n-envs 1024 --warmup 3 --steps 1 \
  --output-dir results/profiles/gpu-rk4-1024
```

Choose a new output path for every capture. The command writes a Chrome trace,
CPU/CUDA operator tables and CSV, and configuration/source metadata. It refuses
a CUDA request when no GPU is available. No fallback to CPU is hidden in the
result. Use `--mode patient` to isolate physiology from the full environment.

A validated CPU example (`--device cpu --solver dopri5 --n-envs 32 --steps 3`)
is retained in `benchmarks/results/profile-cpu`; the large raw trace remains
under ignored `results/profiles`. Its 1,485 `aten::item` calls across three
sensor-interval steps show remaining adaptive-solver host decisions, even after
removing scalar patient tuples. Operator counts and source identity are useful
diagnostics; the heavily instrumented wall time is not a throughput result.
Use the throughput CLI for speed claims. New GPU traces should establish whether
launches, synchronization, arithmetic, or memory traffic dominate before choosing
a custom kernel or a replacement ODE library.

## Candidate architecture experiments after the GPU pilot

The current change deliberately preserves the physiological equations and the
PyTorch policy interface while removing measured representation overhead. It is
an initial validated optimization, not a claim of a globally fastest design.
The following alternatives should compete against the same saved trajectories
and end-to-end workloads before introducing another runtime dependency.

| Candidate | Purpose | Acceptance and limits |
| --- | --- | --- |
| Batched Torchdiffeq Dopri5 | Accuracy-oriented compatibility path, implemented | All-subject CPU gates pass. Its shared error norm and adaptive host decisions remain GPU scaling limitations; one difficult patient can dictate the cohort step size. |
| Fixed RK4 and compiled tensor RHS | Predictable device work, implemented as an opt-in path | Qualify the explicit substep count for each precision/device. Report compilation and launch overhead; RHS compilation does not mean the entire simulation or rollout is captured. |
| `torchode` with independent batched adaptivity | Candidate to avoid the hardest-patient lockstep of a cohort-wide adaptive step | Not installed or benchmarked in this change. Verify maintained version/license, reproduce action-held one-minute integration and all reset semantics, and compare both heterogeneous and homogeneous cohorts. |
| Fused full-minute integration, Triton or NVIDIA Warp | Candidate to reduce remaining small-kernel launches | First use a GPU profiler to show launch/temporary-tensor costs dominate. Require every-state convergence, both precision modes, maintenance/toolchain costs and measured end-to-end benefit. No custom kernel is claimed here. |
| CUDA Graphs / larger compiled regions | Candidate to amortize dispatch for fixed-shape rollouts | Preserve RNG streams, sensor-refill cadence, masks and optimizer semantics. Remove capture-incompatible host decisions first; measure cold-start break-even and dynamic episode behavior. |
| Newer PyTorch/compiler releases | Candidate for improved fusion and recurrent-policy kernels | Keep a paired pinned environment and identical workloads; repeat numerical, CUDA, and PPO-update checks instead of upgrading the research baseline silently. |
| One process per GPU with distributed PPO | Candidate for scale beyond one accelerator | Keep each simulator and policy local; define gradient/normalizer synchronization, global batch size and learning-rate changes explicitly. This requires a separate learning-quality study and is not implemented. |

Retain a candidate only if its numerical gates pass and its saved experiment
shows lower wall time or cost at the intended batch/horizon. A faster kernel
with greater setup cost, memory use, sampling bias or worse learning efficiency
may be a regression for actual research workloads.

## Paper and final report provenance

The user has now supplied the actual Isaac Gym paper, arXiv:2108.10470v2 (25 August 2021), as a PDF. Its relevant methodology and results in Sections 2, 4–6 and Appendices A.2–A.4 have been reviewed directly. [The paper-based GPU study](isaac-gym-study.md) records the attachment hashes, exact page/figure mapping, fixed-experience PPO parallelism/horizon contrasts, five-seed learning/statistics requirements, SAC/TD3 extensions, figure-data contracts and staged GPU-hour caps. The current short PPO timing CLI does not implement that complete learning-quality study.

The separate `glucoenv.learning.train` research path implements corrected tanh-Normal PPO, SAC and TD3, retained evaluation and immutable continuation. [CPU evidence](results/learning-cpu-proof-summary.json) verifies actual updates, evaluation, all-family resume and two-job study orchestration. [Study admission](learning-executor.md) requires source-bound CPU proof, separate actual CUDA qualification and the shared US$100 ledger before research execution. This is software validation, not converged-policy or GPU performance evidence.

Earlier network retrieval was denied by the egress proxy, and an additive draft for `arxiv.org` / `export.arxiv.org` was saved without a verified runtime update or publication. Applying that draft is no longer a prerequisite for reviewing the supplied paper. It supplies no GPU measurements or learning evidence.

The requested `symbiont64/latex-template` was inspected at commit `3e4196c2de67a6d373ec9a70546485ef8df99b52`. It uses XeLaTeX or LuaLaTeX and `latexmk`, with TeX Gyre fonts as its documented fallback. `report/` contains a planning outline and a pinned template preparation helper, which successfully staged the original style/brand assets in an external directory. XeLaTeX and latexmk are present, but an actual compilation attempt failed because TeX Gyre Termes is missing; making the font cache writable did not resolve the missing font. Install the template's Termes, Heros and Termes Math fonts before final report compilation. The final empirical report comes after GPU validation and learning-curve experiments; it must derive tables/figures from retained results, separate failed or unrun configurations, cite source versions and explain numerical/model differences. No GPU result or final report is fabricated here.
