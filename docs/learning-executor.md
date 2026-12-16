# Learning-study admission, evidence and budget ledger

The research trainer is `python -m glucoenv.learning.train`. The host-side study executor is `python -m experiments.learning_study`. Neither rents a GPU, configures SSH, stops a provider instance or observes an authenticated provider invoice. Use the same full source checkout for source-bound validation and execution.

The immutable design and its execution admission are separate. Designs remain `executable=false`: they contain scientific contracts, not embedded executable commands. The executor constructs argument arrays only after checking source identity, validation evidence, numerical configuration, patient/scenario balance and budget. Updating code requires fresh evidence and a newly sealed design; existing designs/results are retained.

## Produce CPU validation evidence

After freezing production Python sources, run:

```sh
python -m experiments.learning_study --produce-cpu-proof \
  --output /workspace/artifacts/learning-cpu-validation-001
```

The new output directory must not exist. This runs the CPU distribution/policy/PPO/off-policy/evaluation/checkpoint/train/study tests and writes their JUnit/log records. It deliberately deselects the two named CUDA replay tests, records them as unrun, and keeps the CPU checkpoint test that forbids probing CUDA RNG. It then runs real fresh-process training for all four algorithms, pauses after 18 of 64 transitions, resumes to the original target in a new attempt, and compares agent/environment/replay/RNG state with uninterrupted training. A proof is written only when these checks pass and the source hash is unchanged. It is a CPU software proof, not five-seed convergence, physiological efficacy or GPU validation.

`cpu-proof.json` is typed `learning-cpu-validation`, binds the shared `learning_pipeline_sha256`, lists the covered algorithms/checks and hashes retained artifacts. Admission rejects changed/missing artifacts, stale code and incomplete algorithm coverage. Do not manufacture a passed JSON object as a substitute for running the producer.

Generate fresh designs with the verified proof attached:

```sh
python experiments/learning_plan.py --profile cpu-debug --algorithms ppo-feedforward sac \
  --cpu-proof /workspace/artifacts/learning-cpu-validation-001/cpu-proof.json \
  --output /tmp/learning-cpu-debug.json
python experiments/learning_plan.py --profile report-core --hourly-rate 0.50 \
  --cpu-proof /workspace/artifacts/learning-cpu-validation-001/cpu-proof.json \
  --output /tmp/learning-report-core.json
```

The research objective is explicitly `discounted-gae-tanh-v1`: discounted GAE, gamma .99/lambda .95, a validated transformed action density and the registered continuous-infusion task with normalized endpoints mapping to 0 and 0.1 U/min at curve 8. This differs from the historical clipped-Gaussian average-return timing benchmark. The new manifest records the settings rather than silently treating the two objectives as identical.

## Local CPU orchestration check

```sh
python -m experiments.learning_study --plan /tmp/learning-cpu-debug.json \
  --cpu-proof /workspace/artifacts/learning-cpu-validation-001/cpu-proof.json \
  --output results/learning-cpu-debug-001
```

CPU admission is restricted to explicit `profile=cpu-debug,research=false` designs: at most two algorithms/jobs, small cohorts, at most 60 seconds per trial, at most 4,096 requested transitions and at most four evaluation control steps without burn-in. The generator normally uses two environments and 16 transitions. A report-core/full learning study cannot accidentally run on this CPU fallback. A local debug session uses a zero-rate meter unless a rate is explicitly supplied; it does not book resources.

Use `--dry-run` to inspect generated commands without launching training or creating a billing session. Actual runs use new `jobs/<job-id>/attempt-0001/` directories, retain separate logs and checkpoint pointers, and validate the canonical study-contract hash in each result. `completed` requires real actor and critic updates, finite changed weights and a complete retained final validation bank. An interaction trial must reach the exact frozen transition target. A wall-budget trial uses an inclusive cap with reserved final-evaluation/checkpoint time; it records used/unused seconds and a specific boundary reason rather than padding with idle time to claim a full duration.

## CUDA qualification is a separate manual evidence step

No CUDA proof is supplied by CPU results. Before a research study, run the CUDA tests (including the explicit guarded compiled path when selected), all-30-subject/full-day/three-protocol numerical reference on the chosen GPU/dtype/solver, and actual CUDA training/evaluation/pause/resume checks for every selected algorithm. Preserve their outputs and hardware/runtime identities. The source and physics settings must match the eventual frozen plan.

There is currently no automatic GPU proof producer. Assemble the following **typed receipt only after inspecting those actual retained results**; placeholders below are schema descriptions, not valid evidence:

```json
{
  "schema_version": 1,
  "proof_type": "learning-gpu-qualification",
  "status": "passed",
  "source_sha256": "current shared learning_pipeline_sha256",
  "patient_source_sha256": "SHA256 of glucoenv/env/patient.py",
  "simulation": {"device":"cuda","solver":"rk4","substeps":32,"dtype":"float32","compile":false},
  "algorithms": ["ppo-windowed-lstm","ppo-feedforward","sac","td3"],
  "checks": {"cuda_tests":"passed","training_device_smoke":"passed"},
  "cuda": {"name":"actual GPU name","total_memory_bytes":0,"capability":[0,0],"cuda_runtime":"actual runtime","torch_version":"actual build","python_version":"actual version"},
  "reference_result": "path/to/actual-CUDA-reference.json",
  "reference_result_sha256": "actual file SHA256",
  "artifacts": [{"path":"path/to/actual-evidence-file","sha256":"actual SHA256"}]
}
```

Retain/hash the CUDA test output and every algorithm's real train/eval/resume evidence in `artifacts`, not only the reference JSON. A compiled plan additionally requires `compiled_execution=passed`. `cuda_identity()` in the executor obtains the exact current hardware/runtime fields by allocating on the selected CUDA device. The admission checker requires this identity, all actual 30 subject names, three passing protocols, a full day, the converged native reference tolerances, unchanged physics source and the fixed 0.5 mg/dL / 0.002 numerical gates. A CPU JSON, relaxed thresholds or a stale/missing artifact cannot qualify CUDA. The receipt is not an independently signed provider attestation; its execution claims require the retained actual evidence and operator review.

## One US$100 project ledger

The budget is US$5 initial engineering, US$70 core trials, US$5 second-GPU comparison and US$20 validation/export/storage/retry reserve. Use **one authoritative `--project-ledger` file across all funded study directories and amended designs**. Its atomic transactions and kernel lock preserve committed quoted costs, external commitments, reservations and all study job records. Creating a new output directory does not reset that ledger's remaining envelope. Do not fork budget files across machines or concurrent jobs.

Before core admission, supply a positive reservation for the pilot-forecast **whole held-out test and export cost**, inside the reserve allocation. The full final bank is 9 subjects × 3 scenarios × 10 seeds, with one burn-in day plus seven scored days per checkpoint. Count every checkpoint planned for testing, along with export/storage/idle costs. An illustrative expense-file shape is:

```json
[
  {"id":"pilot-actual","allocation":"engineering_pilot","status":"committed","amount_usd":"ACTUAL_COST"},
  {"id":"heldout-export-forecast","allocation":"reserve","status":"reserved","purpose":"heldout_evaluation_export","amount_usd":"PILOT_FORECAST"}
]
```

Replace these nonnumeric placeholders with actual recorded amounts/forecasts. The executor rejects them as written. Expense IDs are unique; a committed charge cannot disappear or be edited to zero. A reserved estimate can be settled into an actual commitment or cancelled with a retained audit record. Do not declare a separate expense for the same compute interval already covered by the quoted session meter.

For an already purchased, qualified GPU allocation, the execution form is:

```sh
python -m experiments.learning_study --plan /tmp/learning-report-core.json \
  --cpu-proof /path/to/cpu-proof.json --gpu-proof /path/to/gpu-proof.json \
  --project-ledger /workspace/artifacts/glucoenv-project-budget.json \
  --expenses /path/to/actual-expenses-and-reservations.json \
  --hourly-rate ACTUAL_USD_RATE --quote-id ACTUAL_OFFER_ID \
  --billing-started-at ACTUAL_ALLOCATION_START_WITH_TIMEZONE \
  --output results/learning-report-core-001
```

The code does not purchase that allocation. The supplied quote must meet the admitted ceiling and its billing quantum must be recorded (`--billing-quantum-seconds`). It reserves the next attempt's worst-case remaining wall cost plus cleanup allowance before launch, and refuses new work if either the US$70 core envelope, any allocation or the total US$100 envelope would be exceeded. Calendar time in an open allocated session continues accruing estimated quoted charges across process restarts and idle gaps. Declared storage/network/rounding costs remain part of the same ledger. Actual provider invoices and unknown charges are not remotely observed; set provider spending controls and maintain the charge inputs.

The default 70-trial cap is not a completion promise: at a measured training rate below 655.36 transitions/s the interaction target cannot finish within two hours even with zero other overhead. Register a reduced new design before confirmation if calibration threatens the total budget; retain five seeds for reported contrasts and never silently discard failed/capped seeds. Profile names/settings that cannot balance all patient/scenario replicas are rejected before execution; the general-purpose `full` profile's `N=18` mixed-scenario setting is not currently admitted by the fixed-replica collector. Report-core settings are balanced.

## Resume, settlement and final held-out tests

`--max-jobs N` pauses after N attempted jobs while every unattempted seed remains pending. Resume with the same plan/output/project-ledger and `--resume`. Completed trials are skipped. A recoverable interrupted trial uses its verified immutable checkpoint and remaining **original** wall allowance in a new attempt directory; it never receives a fresh two-hour budget. Failed, capped and checkpoint-less interrupted trials remain explicit outcomes. Process groups are terminated on a timeout/interruption, including descendants; process identity and host/boot identity are checked before recovering an orphan.

A CLI exit does not close provider billing. After the provider is actually stopped, record the real timestamp and settle expenses without requiring a fresh software proof:

```sh
python -m experiments.learning_study --output results/learning-report-core-001 \
  --project-ledger /workspace/artifacts/glucoenv-project-budget.json \
  --settle-only --billing-stopped-at ACTUAL_PROVIDER_STOP_WITH_TIMEZONE \
  --expenses /path/to/final-actual-expenses.json
```

`--settle-only --reconcile-interrupted` can retain an interrupted trial as incomplete and release its reservation after verifiable process cleanup/actual old-provider stop. Starting a different allocation requires `--resume --new-session` with its actual new quote/start. Preserve the central ledger during transfers and include it in returned evidence. The study source/contract must still match before more training can run.

Final held-out testing/export remains a **separately budget-gated manual stage**, using the standalone evaluator and the prespecified selected checkpoints. It is not executed automatically after all 70 training trials. Verify the entire forecast fits the reserved US$20 portion before starting it; after execution replace reservations with actual charges in the same project ledger. Stop or version a smaller preconfirmation study if it cannot fit. Training, final testing, stored disks, export and idle allocations together must remain inside US$100. Never mark a still-running provider as stopped merely to move its cost between categories. Export and verify evidence before destructive cleanup.
