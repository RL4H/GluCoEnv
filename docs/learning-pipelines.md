# PPO, SAC and TD3 research pipelines

The shared runner is `python -m glucoenv.learning.train`. It implements PPO
with either a windowed LSTM or a feedforward encoder, SAC with automatic entropy
temperature, and TD3 with delayed actor/target updates. These learners use the
same observation history, reward, subjects and continuous infusion action task.
The older `glucoenv.agent.ppo` and `benchmarks.ppo` remain separate legacy/demo
and short timing interfaces; use the new runner for the learning study.

The LSTM receives the same twelve CGM/insulin history samples as the feedforward
network. Its hidden state starts fresh for each window; it is not episode
recurrent PPO. PPO uses discounted GAE (`gamma=.99`, `lambda=.95`) and a tanh
Gaussian with the change-of-variables likelihood. SAC uses twin critics and a
GPU-resident replay buffer. TD3 uses twin critics, target-policy smoothing and
separate critic/actor counters. Fractional off-policy update credit is counted
per **individual transition**, independent of the vector batch size.

## Bounded CPU smoke runs

Run from an installed checkout with the pinned CPU dependencies. Each output
directory must be new. These deliberately small runs verify execution, not
learning convergence or clinical performance.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--device cpu --solver rk4 --substeps 32 --dtype float32
        --patients 'adolescent#001' --n-envs 2 --horizon 8
        --total-transitions 64 --hidden 16 --epochs 1 --minibatch-size 8
        --learning-starts 4 --replay-batch-size 4 --replay-capacity 128
        --utd-numerator 1 --utd-denominator 2
        --eval-patients 'child#007' --eval-seeds 10000
        --eval-score-minutes 10 --hard-wall-cap-seconds 60)
for algorithm in ppo-windowed-lstm ppo-feedforward sac td3; do
  python -m glucoenv.learning.train "${common[@]}" \
    --algorithm "$algorithm" --output "results/cpu-smoke/$algorithm"
done
```

`result.json` reports completed/incomplete/failed separately. Completion requires
the exact interaction target, actual actor and critic updates, finite changed
weights, and a complete final validation bank. A warm-up-only run cannot pass.
PPO targets must be multiples of `n_envs*horizon`; SAC/TD3 targets must be multiples
of `n_envs`. Patient/scenario combinations must be evenly represented.
CUDA requests fail if CUDA is unavailable; there is no CPU fallback.

For the GPU study, generate a newly sealed design using
`experiments.learning_plan` and execute it through `experiments.learning_study`.
The study configuration overrides scientific settings and conflicting explicit
CLI arguments are rejected. An old blocked design is never silently made
executable. See [study admission and budget](rl-study-readiness.md).

## Checkpoints and continuation

Each attempt writes an immutable configuration, source hashes, update events,
frozen validation recipes, evaluation traces and full checkpoints with SHA256
manifests. `checkpoint.json` points to the latest verified payload.
Full state includes actor/critic/target networks, optimizers, SAC temperature,
replay data/write position/sampling RNG, pending PPO rollout, off-policy update
credit, physiological/digestion state, scenario/sensor RNGs, histories and global
Python/NumPy/Torch RNGs.

Resume with the **same original scientific arguments** and a new output path:

```bash
python -m glucoenv.learning.train "${common[@]}" --algorithm sac \
  --resume results/cpu-smoke/sac/checkpoint.json \
  --output results/cpu-smoke/sac-resumed
```

For an interrupted study attempt, the executor supplies the frozen study
configuration and checkpoint automatically. Source/configuration mismatches
fail; previous elapsed time is charged against the original allowance. A runtime
attempt cap does not create another experiment budget. A completed run resumed
at its final target performs no additional training. Deliberate debugging pauses
use `--stop-after-transitions`; they are recorded as incomplete.

Exact continuation is validated on the same CPU backend. Moving a full CPU
training checkpoint to CUDA is a new experiment, not an exact continuation of
CPU RNG streams. Actor weights can be evaluated on another backend separately.
CUDA continuation must pass qualification on the actual rented card.

Checkpoint cadence and retention are recorded in configuration. The default
keeps the latest two full checkpoints plus the validation-best checkpoint and
the best-checkpoint dependencies referenced by retained predecessors. The final
checkpoint is among the latest. Pruning verifies owned
payloads and records deleted hashes, retaining all metrics/traces and parent
attempts. One full million-transition replay is approximately 201 MB before
other state; retaining every optimizer-step checkpoint is unsuitable for the
100 GB rental disk. Copy verified completed attempts off the instance as the
study progresses and include archive time/storage charges in the budget.

## Evaluation and lightweight policy export

Training evaluation uses deterministic actions on frozen **validation** banks;
it restores training RNGs and module modes. Final held-out tests are a separate
operation after selection. Resolve the payload path in `checkpoint.json`, then:

```bash
python -m glucoenv.learning.evaluate --checkpoint /path/to/checkpoint.pt \
  --output results/final-test-policy-001 --split test \
  --patients 'adolescent#008,adult#008,child#008' \
  --scenarios easy,moderate,hard --seeds 20000,20001,20002 \
  --burnin-minutes 1440 --minutes 10080 --wall-cap-seconds 7200

python -m glucoenv.learning.evaluate --checkpoint /path/to/checkpoint.pt \
  --export-policy results/policies/policy-001.pt
```

The example test subset is illustrative; the sealed report design declares the
full nine-patient, ten-seed test bank. Include its execution time in admission
before spending the training envelope. Supply `--bank frozen-bank.json` instead
of recipe arguments to replay a particular bank. Test patients and protocol
seeds must exclude training/validation sets. No test score guides training or
checkpoint selection. Final-budget checkpoints are primary; validation-best
results are explicitly secondary.

An exported actor has a verified manifest, action contract and source identity;
it excludes optimizer/replay state and cannot resume training. Evaluation accepts
either full checkpoints or actor exports. Artifacts must come from trusted runs.

Evaluation records every physiological minute and native sensor interval,
including burn-in and post-terminal resets. Plasma glucose, interstitial glucose
and CGM remain distinct. Metrics include duration-weighted TIR/TBR/TAR, mean
glucose, excursion/termination counts, reward returns and complete-bank exposure.
Raw traces also retain insulin and meals. Gzip compression preserves every row;
both logical trace and compressed artifact hashes are retained. Incomplete or
deadline-limited banks produce a failure artifact and no successful metrics.

Basal, random and SBB controls are supported by `evaluate_policy`. SBB receives
patient-specific clinical parameters and perfect meal announcements; label this
privileged information when comparing it with learned policies.

## Validation scope

The regression suite checks bounded likelihoods, GAE boundaries, SAC/TD3 target
equations, temperature direction, replay overwrites, delayed updates, evaluation
isolation/coverage, corrupt checkpoint rejection, exact continuation and process
termination. Real CPU simulator runs exercise all four algorithm/architecture
identifiers. [Regression CI](validation-ci.md) runs these tests with the native
simulator regressions. CPU smoke success establishes working pipelines, not GPU
speed, policy convergence, safe dosing or stochastic parity with Simglucose.

The US$100 ceiling covers the full project: US$5 pilot, US$70 core, US$5 optional
second-card confirmation and US$20 reserve. Admission uses a shared project
ledger, actual quote and declared expenses. It cannot stop provider billing;
shut down the paid instance separately and settle its actual stop timestamp.
See [rental and data return](gpu-rental-and-data.md) before starting a rental.
