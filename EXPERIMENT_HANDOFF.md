# GluCoEnv experiment handoff

The `gpu-transfer` branch is the checkpoint for continuing the study on the
Ubuntu server with an RTX 2080 SUPER (8 GiB), Ryzen 9 5950X and 64 GB of RAM.
It contains the CPU-validated development state at `8ce6d3c` and this handoff.
CUDA qualification, performance measurements and confirmatory training still
need to run. The original RTX 5060 Ti plan and the scientific settings are
preserved. Run the GPU commands below only when starting work on the server.

## Import and continue with Codex

In the directory containing the bundle and its checksum, run:

```bash
sha256sum -c GluCoEnv-gpu-transfer.bundle.sha256
git bundle list-heads GluCoEnv-gpu-transfer.bundle
git clone --branch gpu-transfer ./GluCoEnv-gpu-transfer.bundle GluCoEnv
cd GluCoEnv
git status --short --branch
git log -6 --oneline
```

Open this checkout as the working directory for Codex on the GPU server. The
bundle contains the branch and its complete ancestor history, including the
legacy reference commit. The clone's `origin` is the bundle path. Use the
committed CPU evidence archives in `benchmarks/results/learning-cpu/` to
recover the CPU proof and review the training evidence. Archived results may
contain original absolute file paths for provenance. The CPU proof's artifact
paths are relative and can be verified after extraction. Start qualification
with fresh CUDA training attempts. Exact CPU continuation was validated on CPU,
and CPU policy weights can be exported and evaluated on CUDA if useful.

## Objectives and hypotheses

1. Establish that the batched simulator preserves the native Simglucose patient
   dynamics for matched carbohydrate and insulin input. Require a full-day,
   all-state numerical pass before attributing any performance gains to a solver.
2. Measure throughput, latency, memory and end-to-end training time as the
   number of patient environments increases. Expect vectorization and GPU
   residency to help at larger batches. Startup, compilation, transfers and
   GPU launch overhead may dominate small runs. Report timed single-process and
   explicit CPU worker-pool baselines on the same host.
3. Measure learning versus both individual transitions and inclusive wall time.
   More independent patient, meal and sensor trajectories can diversify PPO
   rollouts and SAC/TD3 replay. Shortening PPO's rollout at fixed total batch
   size may weaken credit assignment for delayed insulin effects. Compare both
   budget views and the predeclared longer-rollout control.
4. Report simulated glucose outcomes alongside return. Keep the systems
   analysis central and put the matched G2P2C/RL4T1D reproduction in an appendix
   if completed. Match patient selection, meals, sensor/pump/action semantics,
   reward, training transitions, episode rules and CGM metric definitions before
   comparing published values. That reproduction needs its own pinned adapter
   and protocol. The current shared PPO, SAC and TD3 task does not implement
   the G2P2C prediction/planning algorithm. [G2P2C source](https://github.com/RL4H/G2P2C) ·
   [RL4T1D source](https://github.com/RL4H/RL4T1D)

## Development checkpoint and evidence

Reviewed the five commits after baseline `ceee3ae96e647979af8bee80c7f3a8df0b9a88b2`.
The pre-handoff range contains 161 changed paths, including new benchmark and
study commands, fixtures, workflows, docs and evidence. The pre-handoff working
copy had no pending tracked edits or non-ignored untracked files. Use
`git diff --name-status ceee3ae..8ce6d3c` for the full inventory. Historical
whitespace in generated CSV/profiler output is preserved with its evidence.

| Commit | Implementation and evidence |
| --- | --- |
| `3c75089` | Batched `(N,13)` patient state and coefficients, endpoint-only integration, Dopri5 and fixed RK4, optional compiled RHS, vectorized scenario/sensor/history/reset paths, physics/unit fixes, device-resident PPO timing and benchmark tooling. |
| `467118b` | Compensated float32 RK4 accumulation across minutes, retained native reference and CPU scaling/pool/profile evidence, and the report outline. |
| `7a24438` | Independent native RHS/trajectory fixtures, strict numerical CI, isolated dependency locks and the manual CUDA workflow. |
| `f98fe0b` | Paper-informed benchmark and learning designs, figure/data contracts, US$100 budget plan and verified result archives. |
| `8ce6d3c` | PPO (windowed LSTM and feedforward), SAC and TD3 research runner, bounded action likelihood, GPU-capable replay, split-safe evaluation, gzip traces, full state checkpoints, resume accounting, actor export, study admission and CPU evidence. |

Completed CPU validation includes **246 passed and 10 CUDA-dependent skips**,
real CPU compilation, native multiprocessing, and all-30-patient deterministic
reference passes for the documented CPU configurations. Four learners completed
1,024 transitions plus full-day validation and held-out evaluation. The CPU
proof also shows exact 64-transition pause/resume equivalence for all learners
and genuine two-job study orchestration. Earlier numerical failures and one
wall-cap-censored CPU TD3 attempt are retained. The numerical gate covers the
13 physiological states under identical prescribed inputs. Full closed-loop
sensor/pump/reward stochastic equivalence to native Simglucose remains open.
[CPU numerical evidence](docs/cpu-results.md) ·
[CPU learner evidence](benchmarks/results/learning-cpu/README.md)

Outstanding work is the CUDA qualification and capacity pilot, fixed systems
and learning runs, predeclared held-out policy/control evaluation, seed-level
analysis and report figures. Tune only on validation if a separate search is
registered within the budget. Time/cost-to-quality requires a prospective
quality and safety threshold (`quality_target` is currently null). Match the
G2P2C/RL4T1D appendix protocol separately before reporting its outcomes. The
report source is an outline. Its template needs XeLaTeX or LuaLaTeX, `latexmk`
and the documented TeX Gyre fonts. [Study design and outputs](docs/isaac-gym-study.md) ·
[Report template](report/README.md)

## Dedicated server and hardware limits

| Item | Transfer assumption and check |
| --- | --- |
| RTX 2080 SUPER | Turing `sm_75`, nominal 8 GiB VRAM. The pinned PyTorch 2.2.0 CUDA 11.8 stack is appropriate for Turing with a compatible driver. Check the actual runtime with a real CUDA allocation, then qualify numerical and learner behavior. |
| RTX 5060 Ti comparison | Blackwell `sm_120`, sold with 8 or 16 GB. The older pinned cu118 wheel predates Blackwell. A 5060 Ti run requires an `sm_120`-capable PyTorch/CUDA build and a separate qualification. Treat hardware/runtime differences explicitly when interpreting speed. |
| Precision and compilation | Keep float32 RK4-32 eager for report-core. Turing has FP16 tensor cores but lacks native BF16/TF32 tensor cores. Consumer FP64 throughput can be much lower than FP32. Qualify the optional Inductor/Triton RHS separately on `sm_75`; eager CUDA support does not establish compiler support. Record deterministic settings, driver and exact Torch build. |
| Memory | The million-entry SAC/TD3 replay tensors total 201 MB (about 192 MiB). Snapshotting adds a temporary replay copy before CPU serialization. The largest planned PPO observation tensor is about 3.4 MiB at 36,864 transitions; it excludes other rollout tensors, activations and cuDNN workspace. The 8 GiB limit must cover simulator, learner, CUDA context, allocator reserve, evaluation and transient peaks. |
| Capacity | Start with the small CUDA qualification, then measure the existing `N=1,32,256,1024` pilot, the `N=288,H=64` PPO case and the `N=144,H=256` larger rollout. Check SAC/TD3 with replay allocation and a representative checkpoint. Full system sweeps reach `N=16,384`. Record OOM or blocked statuses and treat any smaller substitute grid, replay reduction, precision change or altered rollout as a separately documented proposal. |
| CPU, RAM and disk | The 16-core/32-thread 5950X and 64 GB RAM cover the planned host baselines and separate reference environment. Start with the prescribed single-thread settings and explicit native worker counts. Check free disk before running. Full replay checkpoints may exceed 201 MB apiece, and minute-level evaluation traces and profiler captures accumulate across trials. Allow space for both evidence and its compressed export. |

Run one timed workload at a time. Compare GPU allocated/reserved peaks from the
throughput JSON with device/process memory from `nvidia-smi`; sampled device
memory can miss brief peaks. Use the same device index throughout and record
any display or other processes sharing the GPU. Time-to-completion needs actual
training and evaluation measurements. A 4,718,592-transition trial requires at
least 655.36 transitions/s to fit two hours before evaluation and checkpoint
cost. Retain incomplete runs if the server cannot meet the cap.

## Environment and CPU proof

Use Linux x86-64, Git, Bash, CPython 3.10.12 with `venv`, an NVIDIA driver that
supports the selected CUDA wheel, and writable local storage. For a reproducible
baseline, install into two checkout-local environments with the pinned setup
script. This leaves the server's existing CUDA PyTorch environment intact. It
fetches official wheels and a pinned `torchcubicspline` Git dependency.
Main dependencies include PyTorch 2.2.0, Torchdiffeq 0.2.3, NumPy 1.26.3 and
SciPy 1.15.3. The separate reference environment installs native Simglucose
0.2.11 and SciPy 1.15.3. If using the existing CUDA environment, record its
actual Python, Torch, CUDA and dependencies, and qualify that stack explicitly.
The version locks are [.github/requirements-runtime.lock](.github/requirements-runtime.lock)
and [benchmarks/requirements-reference.lock](benchmarks/requirements-reference.lock).

Use Bash from the checkout root. `RUN` is an evidence root. Give each new run a
new name and keep that name for resume. The setup shell command expects the
pinned interpreter to be the `python` on `PATH`.

```bash
export RUN="$PWD/results/rtx2080s-001"
export GLUCOENV_CI_ENV_ROOT="$PWD/.venv/rtx2080s"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export XDG_CACHE_HOME="$PWD/.venv/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$RUN" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
bash .github/scripts/setup-numerical.sh cu118
export GP="$GLUCOENV_CI_ENV_ROOT/main/bin/python"
export REF="$GLUCOENV_CI_ENV_ROOT/reference/bin/python"
"$GP" -m pip check
"$REF" -m pip check
"$GP" -m pip freeze > "$RUN/main-freeze.txt"
"$REF" -m pip freeze > "$RUN/reference-freeze.txt"
nvidia-smi -q > "$RUN/nvidia-smi.txt"
lscpu > "$RUN/lscpu.txt"
df -h . > "$RUN/disk.txt"
```

Recover the committed proof. Expected pipeline source SHA256 is
`45cb8a757d4a7914a2bb053e131392b573891ad778312dbda426e2177257f640`.
This handoff commit changes only documentation, so the source-bound proof
still validates. If source changes in a future iteration, regenerate proof
into a new directory with `"$GP" -m experiments.learning_study --produce-cpu-proof
--output "$RUN/new-cpu-proof"`.

```bash
PROOF_ARCHIVE=benchmarks/results/learning-cpu/learning-cpu-validation-final-001.tar.gz
"$GP" -m experiments.archive_run verify "$PROOF_ARCHIVE"
mkdir "$RUN/cpu-proof"
tar -xzf "$PROOF_ARCHIVE" -C "$RUN/cpu-proof" --strip-components=1 run
export CPU_PROOF="$RUN/cpu-proof/cpu-proof.json"
"$GP" -m experiments.learning_plan --profile report-core --wall-seconds 7200 \
  --solver rk4 --substeps 32 --dtype float32 --hourly-rate 0 \
  --cpu-proof "$CPU_PROOF" --output "$RUN/report-core.json"
"$GP" -m experiments.learning_plan --verify "$RUN/report-core.json"
"$GP" -m experiments.learning_study --dry-run --plan "$RUN/report-core.json" \
  --cpu-proof "$CPU_PROOF" --output "$RUN/report-core" > "$RUN/report-core-commands.json"
```

The planned hourly **rental** rate is zero for the owned machine. Declare
actual incremental costs such as electricity or storage/export where they
apply. Keep the single project ledger for actual core admission. Manifest
verification and dry runs only inspect the planned commands.

## 1. Qualify the target GPU

```bash
"$GP" - <<'PY' | tee "$RUN/cuda-runtime.json"
import json, sys
from experiments.learning_study import cuda_identity
print(json.dumps(cuda_identity(sys.executable, 'cuda'), indent=2))
PY
"$GP" .github/scripts/validation-metadata.py --reference-python "$REF" \
  --output "$RUN/validation-identity.json"
"$GP" -m pytest -q -rs tests/test_cuda.py tests/test_learning_offpolicy.py \
  -k 'test_patient_cpu_cuda_trajectories or test_cuda_autoreset_has_fixed_shape_and_no_nonzero or test_cuda_replay_and_agent_update_remain_on_device' \
  --junitxml="$RUN/cuda-tests.xml"
"$GP" -m benchmarks.reference --reference-python "$REF" \
  --subjects all --protocol all --minutes 1440 --device cuda --threads 1 --seed 0 \
  --solver rk4 --substeps 32 --dtype float32 --rtol 1e-8 --atol 1e-8 \
  --reference-rtol 1e-10 --reference-atol 1e-12 \
  --bg-max-tolerance 0.5 --state-relative-tolerance 0.002 \
  --reference-cache "$RUN/native-cache" --save-trajectories \
  --output "$RUN/reference-rk4-32-float32.json"
```

Expect seven executed CUDA tests (four CPU/CUDA trajectory cases, reset and
two off-policy CUDA cases), a `passed` reference JSON, and one NPZ per protocol
with applied inputs and trajectories. The gate is finite trajectories, max
absolute glucose error ≤0.5 mg/dL and max normalized error ≤0.002 across all
13 states, patients and minutes. Basal, meal and challenge must pass. For an
optional compiler experiment, run
`GLUCOENV_TEST_COMPILE=1 "$GP" -m pytest -q tests/test_cuda.py -k compiled`
and repeat the full reference with `--compile` and a separate output. Qualify
each compiled solver/dtype configuration separately before timing it.

Run training, evaluation and continuation checks on the exact CUDA stack. The
64-transition jobs are short engineering tests at seed 100 and do not enter
confirmatory results. Expect exit code 2 and `incomplete` on deliberate pause,
then exit code 0, optimizer updates and complete evaluation for full and resumed
runs. This block uses `set -e` in a subshell.

```bash
(
  set -e
  for algo in ppo-windowed-lstm ppo-feedforward sac td3; do
    args=(--algorithm "$algo" --device cuda --solver rk4 --substeps 32 --dtype float32
      --patients 'adolescent#001' --n-envs 2 --horizon 8 --total-transitions 64
      --hard-wall-cap-seconds 120 --seed 100 --hidden 8 --epochs 1 --minibatch-size 8
      --replay-capacity 128 --learning-starts 3 --replay-batch-size 4
      --utd-numerator 1 --utd-denominator 2 --threads 1 --eval-patients 'adolescent#007'
      --eval-seeds 10000 --eval-score-minutes 5 --eval-interval-transitions 64)
    "$GP" -m glucoenv.learning.train "${args[@]}" --output "$RUN/qual-$algo-full"
    rc=0
    "$GP" -m glucoenv.learning.train "${args[@]}" --stop-after-transitions 18 \
      --output "$RUN/qual-$algo-paused" || rc=$?
    test "$rc" -eq 2
    "$GP" -m glucoenv.learning.train "${args[@]}" \
      --resume "$RUN/qual-$algo-paused/checkpoint.json" --output "$RUN/qual-$algo-resumed"
  done
)
```

Read the full and resumed checkpoint payloads with
`glucoenv.learning.checkpoint.read_checkpoint` and compare `agent`,
`environment`, `replay` and `rng` recursively. The checkpoint integrity and
experiment targets must pass. Investigate any divergence on the target runtime
and record it before marking continuation qualified. Preserve per-attempt
`result.json`, `events.jsonl`, checkpoint payload, manifest and charge record,
evaluation metrics and traces. Build `$RUN/gpu-proof.json` from those actual
checks, the CUDA JUnit and the reference file using the typed receipt schema.
Set `simulation` to the exact object in `report-core.json`, `cuda` to the
observed `cuda-runtime.json`, and hash every referenced artifact. There is no
automatic GPU proof producer in this checkpoint. [GPU receipt schema and admission](docs/learning-executor.md#cuda-qualification-is-a-separate-manual-evidence-step)

## 2. Measure systems throughput and capacity

Create the legacy source tree from the bundle's ancestor. The pilot includes
CPU and CUDA eager Dopri5/RK4, float32/64, patient core and full environments,
Simglucose sequential and worker pool, and short legacy PPO timing. Its
historical learner sampler and evaluation schedule differ from research PPO.

```bash
mkdir "$RUN/legacy"
git archive ceee3ae96e647979af8bee80c7f3a8df0b9a88b2 | tar -x -C "$RUN/legacy"
"$GP" -m experiments.make_plan --profile gpu-pilot --legacy-root "$RUN/legacy" \
  --output "$RUN/system-pilot.json"
"$GP" -m experiments.run_matrix --dry-run --plan "$RUN/system-pilot.json" \
  --reference-python "$REF" --output "$RUN/system-pilot" > "$RUN/system-pilot-commands.jsonl"
"$GP" -m experiments.run_matrix --plan "$RUN/system-pilot.json" \
  --reference-python "$REF" --output "$RUN/system-pilot" --timeout 600 --max-wall-seconds 3600
```

The pilot wall limits above bound this engineering pass. The matrix logs
skipped and timed-out jobs and saves a manifest and provenance. Each timing
row for optimized GluCoEnv is subject to its solver/dtype numerical gate. These
commands generate 79 pilot jobs and 416 full jobs with the legacy baseline.
Record actual GPU memory
alongside run times with a separate sampling terminal, for example:

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv --loop-ms=500 > "$RUN/gpu-samples.csv"
```

Stop sampling after the workload. If the pilot supports the full system
matrix, generate the original `gpu-full` profile into a new path and run it
with an explicit per-job and campaign wall limit agreed from the pilot. For
example, the following limits the initial full-matrix session to four hours.
Changing which timing jobs can finish that session leaves later jobs explicitly
unrun. The matrix runner uses fresh output directories for later sessions.

```bash
"$GP" -m experiments.make_plan --profile gpu-full --legacy-root "$RUN/legacy" \
  --output "$RUN/system-full.json"
"$GP" -m experiments.run_matrix --plan "$RUN/system-full.json" \
  --reference-python "$REF" --output "$RUN/system-full" --timeout 3600 --max-wall-seconds 14400
"$GP" -m benchmarks.profile --device cuda --mode env --solver rk4 --substeps 32 \
  --dtype float32 --n-envs 256 --warmup 3 --steps 1 --threads 1 --seed 0 \
  --output-dir "$RUN/profile-rk4-256"
```

Retain all timing repetitions, process time/RSS, allocator peaks and cold-start
costs. Keep one-minute patient-core throughput separate from five-minute
GuardianRT environment transitions. The pilot uses seed 0. The full GluCoEnv,
PPO timing and worker-pool sweeps use seeds 0–2; sequential native/legacy timing
uses seed 0. Record GPU/system metadata for every figure.

The matrix's short historical PPO jobs cannot price the research learner. The
following extra calibration uses actual core batch shapes, default optimizer
settings and the full validation horizon. Shortened interaction targets and
seed 101 identify these as engineering runs. This measures the allocation and
checkpoint path with partially filled replay. To measure a full-replay snapshot
peak, retain a memory trace as an admitted off-policy run reaches capacity.

```bash
train_patients=$("$GP" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["population"]["training_patients"]))' "$RUN/report-core.json")
common=(--device cuda --solver rk4 --substeps 32 --dtype float32 --seed 101 --threads 1
  --patients "$train_patients" --training-scenarios easy,moderate
  --eval-patients 'adolescent#007,adult#007,child#007' --eval-scenarios moderate,hard
  --eval-seeds 10000,10001,10002 --eval-burnin-minutes 1440 --eval-score-minutes 2880
  --hard-wall-cap-seconds 1800)
"$GP" -m glucoenv.learning.train "${common[@]}" --algorithm ppo-windowed-lstm \
  --n-envs 288 --horizon 64 --total-transitions 36864 --output "$RUN/calibration-ppo-n288"
"$GP" -m glucoenv.learning.train "${common[@]}" --algorithm ppo-windowed-lstm \
  --n-envs 144 --horizon 256 --total-transitions 73728 --output "$RUN/calibration-ppo-h256"
"$GP" -m glucoenv.learning.train "${common[@]}" --algorithm ppo-feedforward \
  --n-envs 144 --horizon 128 --total-transitions 36864 --output "$RUN/calibration-ppo-ff"
for algo in sac td3; do
  "$GP" -m glucoenv.learning.train "${common[@]}" --algorithm "$algo" \
    --n-envs 144 --total-transitions 36864 --output "$RUN/calibration-$algo"
done
```

For a complete calibration, use `phase_seconds` in `result.json` to forecast
collection, optimization, validation and checkpoint loads separately. Include
initialization and final evaluation in the inclusive wall-time forecast.

## 3. Run the sealed learning design after admission

| Workload | Fixed report-core settings |
| --- | --- |
| PPO windowed LSTM | `(N,H)=(36,512),(144,128),(288,64)` with batch `18,432`. The separate rescue is `(144,256)`, batch `36,864`. Fresh LSTM state per decision window. |
| PPO feedforward | `(N,H)=(144,128)`, batch `18,432`. Same 12-by-2 CGM/insulin history as the LSTM. |
| PPO optimizer | Width 64, Adam LR `3e-4` and epsilon `1e-5`, gamma `.99`, GAE lambda `.95`, ratio clip `.2`, KL target `.03`, entropy coefficient `.001`, value coefficient `.5`, max gradient norm `.5`, five epochs, minibatch 1,024, initial log standard deviation `-.5` bounded to `[-5,2]`. |
| SAC and TD3 | `N=144`, width 64, Adam LR `3e-4`, gamma `.99`, target mix `.005`, replay capacity 1,000,000, 10,000 warm-up transitions, batch 256, one gradient update per 32 fresh individual transitions after warm-up. SAC starts at alpha `.2` with automatic entropy adjustment and target `-1`. TD3 updates actor every two critic updates, target noise `.2`, noise clip `.5`, exploration noise `.1`. |
| Task | Float32 eager RK4 with 32 substeps per minute. Five-minute continuous infusion decisions, curve 8, normalized actions map to `[0,.1]` U/min. Train on virtual subjects `001–006` of each age in easy/moderate scenarios. |
| Budgets and repetition | Seeds 0–4 for each of seven settings, crossed with exact 4,718,592 individual transitions and inclusive 7,200-second wall budgets. Interaction jobs also have the 7,200-second safety cap. Total 70 trials and 140 trial-hours of caps. No hyperparameter sweep is included. |
| Evaluation | Validation on age-wise `007`, moderate/hard, seeds 10000–10002, one burn-in day and two scored days. Initial/final validation and every 294,912 transitions, plus the 300-second schedule for wall jobs. Final test uses age-wise `008–010`, all three scenarios, seeds 20000–20009, one burn-in day plus seven scored days. |
| Checkpoints | Periodic every 1,000 updates or 300 seconds, with latest two full checkpoints and the validation-best dependencies per attempt. Final-budget checkpoint is primary. Validation-best is a separately identified secondary analysis. |

Project ceilings remain US$5 pilot, US$70 core, US$5 optional second GPU and
US$20 reserve. Attach a single ledger across runs. The executor currently
requires a positive `heldout_evaluation_export` reservation even at zero hourly
rental. Base the reserve on actual forecast marginal expense. If that expense
really is zero, the current executor needs an explicit accounting-only change
before report-core admission. A placeholder or invented charge is not evidence.
Select a first well-understood workload from the existing order using
`--max-jobs 1`. After checking the first attempt and budget, use `--resume`
with the same plan, output and project ledger. A paused or incomplete study can
return exit code 2. Inspect `study_state.json` before further execution.

```bash
# Prepare this JSON from the real forecast per docs/learning-executor.md.
export EXPENSES="$RUN/actual-expenses.json"
export LEDGER="$PWD/results/glucoenv-project-budget.json"
export SESSION_START="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
"$GP" -m experiments.learning_study --plan "$RUN/report-core.json" \
  --cpu-proof "$CPU_PROOF" --gpu-proof "$RUN/gpu-proof.json" \
  --project-ledger "$LEDGER" --expenses "$EXPENSES" --hourly-rate 0 \
  --quote-id owned-server-no-rental --billing-started-at "$SESSION_START" \
  --billing-quantum-seconds 1 --output "$RUN/report-core" --max-jobs 1

"$GP" -m experiments.learning_study --resume --plan "$RUN/report-core.json" \
  --cpu-proof "$CPU_PROOF" --gpu-proof "$RUN/gpu-proof.json" \
  --project-ledger "$LEDGER" --output "$RUN/report-core"
```

Use the actual session start if execution started earlier. Keep independent
seeds and raw outcomes. A timed-out trial retains its status and does not
receive a fresh cap under resume. If the pilot warrants changes to the sealed
scientific design, record the proposed change and rationale, rerun affected
gates, and create a new version before confirmatory runs. In particular,
reducing `N` without compensating `H` changes experience per PPO update.
Full resume requires the same scientific configuration, source and visible
CUDA device count. The study chain contains absolute paths. Continue in the
same server-side output roots and retain the original state and ledgers when
copying the run elsewhere for analysis.

## 4. Evaluate and return results

Create one fixed test bank from the sealed plan and reuse it across all selected
checkpoints and the SBB control. The final bank has 270 recipes and records
8 days of exposure per recipe. Measure its time and disk use during the pilot
and set a separate cap based on that measured cost. The example cap below is
an engineering allowance and leaves the evaluation incomplete if the complete
horizon cannot finish. Evaluate complete primary trials only for the fixed
budget comparisons and report capped trials separately as censored.

```bash
"$GP" - <<'PY'
import json, os
from pathlib import Path
from glucoenv.learning.evaluation import make_evaluation_bank
root = Path(os.environ['RUN'])
plan = json.loads((root / 'report-core.json').read_text())
bank = make_evaluation_bank('test', plan['population']['test_patients'],
                            plan['population']['final_test_scenarios'],
                            plan['evaluation']['final_test_protocol_seeds'])
with (root / 'test-bank.json').open('x') as stream:
    json.dump(bank, stream, indent=2)
PY
export TEST_WALL_CAP_SECONDS=7200
"$GP" - <<'PY' > "$RUN/final-checkpoints.tsv"
import json, os
from pathlib import Path
root = Path(os.environ['RUN']) / 'report-core'
for name, record in json.loads((root / 'study_state.json').read_text())['jobs'].items():
    if record['status'] != 'completed':
        continue
    attempt = Path(record['attempts'][-1]['output_dir'])
    result = json.loads((attempt / 'result.json').read_text())
    print(name, result['checkpoint']['path'], sep='\t')
PY
mkdir "$RUN/final-test"
while IFS=$'\t' read -r job checkpoint; do
  "$GP" -m glucoenv.learning.evaluate --device cuda --threads 1 --split test \
    --checkpoint "$checkpoint" --bank "$RUN/test-bank.json" \
    --burnin-minutes 1440 --minutes 10080 --wall-cap-seconds "$TEST_WALL_CAP_SECONDS" \
    --output "$RUN/final-test/$job"
done < "$RUN/final-checkpoints.tsv"

"$GP" - <<'PY'
import json, os, time
from pathlib import Path
from glucoenv.learning.evaluation import evaluate_policy
root = Path(os.environ['RUN'])
bank = json.loads((root / 'test-bank.json').read_text())
evaluate_policy('sbb-perfect', bank, root / 'final-test' / 'sbb-perfect',
                env_options=dict(device='cuda', solver='rk4', substeps=32, dtype='float32', compile=False),
                burnin_minutes=1440, score_minutes=10080, max_insulin=.1,
                deadline=time.perf_counter() + float(os.environ['TEST_WALL_CAP_SECONDS']))
PY
```

SBB receives privileged meal information and patient-specific clinical
parameters. Report this with its results. Evaluate any predefined secondary
validation-best checkpoint with a new identity/output. Each evaluation returns
`bank.json`, `config.json`, `trace.jsonl.gz` and complete-bank `metrics.json`, or
an explicit failure artifact. Report glucose compartments separately, time
in/below/above range, reward return, biochemical excursions, terminations and
exposure. For the G2P2C/RL4T1D appendix, derive LBGI, HBGI and risk index from
CGM using the pinned baseline definitions and include their boundary rules.
Aggregate independent training seeds and report uncertainty and missing runs.
The report points to the figure inputs in the [study protocol](docs/isaac-gym-study.md).

After stopping the work and memory sampler, export the evidence tree to an
archive outside that tree. Include the authoritative ledger as a separate
transfer file or snapshot it into the stopped run tree before packaging.

```bash
"$GP" -m experiments.archive_run pack "$RUN" "${RUN}.tar.gz"
"$GP" -m experiments.archive_run verify "${RUN}.tar.gz"
```

The experiment archives and baseline source in the bundle cover the reviewed
CPU findings. For full historical auditing, the optional supplementary CPU
artifact archive `GluCoEnv-cpu-raw-evidence.tar.gz` contains ignored raw CPU
trajectory/profile data and local validation logs. Recreate Python environments
and dependency caches on the server. Obtain the Isaac Gym paper from
[arXiv:2108.10470v2](https://arxiv.org/abs/2108.10470v2).
