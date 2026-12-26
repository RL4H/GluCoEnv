<p align="center">
  <img src="docs/glucoenv.png" alt="GluCoEnv" width="420">
</p>

<p align="center">
  <strong>GPU-accelerated type 1 diabetes simulation and reinforcement learning in PyTorch</strong>
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#first-simulation">Simulate</a> ·
  <a href="#train-independent-policies">Train</a> ·
  <a href="research/benchmark/README.md">Reproduce the paper</a> ·
  <a href="#60-policy-ppo-benchmark">Run the benchmark</a> ·
  <a href="#citing">Cite</a>
</p>

GluCoEnv lets you test glucose control algorithms on 30 virtual profiles across
three age groups, with 10 children, 10 adolescents and 10 adults. Run a single
trajectory on a CPU, simulate a cohort on a GPU, or train multiple independent
controllers in parallel.

- **Simulation** — Vectorised patient dynamics, meals, pump actions and sensor
  noise. Choose adaptive Dopri5, fixed-step RK4 or fused CUDA RK4.
- **Training** — Run feedforward PPO, SAC or TD3 with separate networks,
  optimisers and random streams per policy. SAC and TD3 also have independent
  replay buffers. The single-policy trainer supports windowed LSTM PPO.
- **Evaluation** — Validate on fixed scenarios, resume training from a checkpoint,
  export individual actors and plot simulated trajectories.

GluCoEnv is research software for simulation only. Do not use it to make
treatment decisions or control a medical device.

## Reproduce the benchmarking and tuning paper

Follow the [manuscript experiment guide](research/benchmark/README.md) for the
published schedule, learner implementations, testing instructions and new runs.
The [paper and data](report/benchmark-tuning/README.md) include the measurements
needed to rebuild all tables and figures on CPU. From this checkout, install
the package with `python -m pip install -e '.[benchmark]'` after selecting
the PyTorch build below. Then run

```bash
python -m research.benchmark plan
python -m research.benchmark paper --output results/manuscript
```

## Installation

Use Python 3.10 and Git. The commands below use a virtual environment on
Linux. Run the examples from the repository root.

```bash
git clone https://github.com/RL4H/GluCoEnv.git
cd GluCoEnv
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose **one** PyTorch build. For CPU simulation on Linux, run

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
```

For the GPU benchmark, use Linux with a compatible NVIDIA driver, a C compiler
and Python development headers. The tested CUDA 11.8 build includes Triton.

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
```

Then install GluCoEnv in the same environment.

```bash
python -m pip install -e .
```

## First simulation

Start two virtual patients and advance the default GuardianRT sensor by one
five-minute interval. The zero action is just a check of the simulator interface.

```python
import torch
from glucoenv import T1DEnv

env = T1DEnv.make(env=["adult#001", "adolescent#001"], n_env=2,
                  scenario="moderate", device="cpu", seed=7)
obs, done = env.reset(seed=7)
action = torch.zeros((2, 1), device=env.device)
obs, reward, done, info = env.step(action)
print("CGM (mg/dL)", obs.flatten().tolist())
```

`n_env` counts all parallel environments. GluCoEnv cycles through the patient
list to fill them. Each step accepts one insulin rate in U/min per environment.
Finished environments reset automatically. For a finished row, read its last
observation from `info["terminal_observation"]`. Use `obs_type="past_history"`
for the last hour of CGM and insulin samples.

For GPU simulation, construct the environment with `device="cuda"`,
`solver="rk4-fused"`, `substeps=32` and `dtype="float32"`. Keep actions
on the same device. The first use includes kernel compilation. Check numerical
agreement for your chosen device and protocol before comparing performance.

Try the standard basal-bolus controller or plot an example trajectory.

```bash
python benchmark_example.py --device cpu --n-envs 3 --steps 5
python visualise_example.py
```

## Train independent policies

Run a small CPU example with two separately seeded PPO policies. Choose a
new output directory for each run.

```bash
python ppo_example.py --output results/ppo-example
```

For custom runs, create a JSON array with one
[training configuration](glucoenv/learning/train.py) per policy. This example
trains two policies on the same virtual adult with different seeds and
validates them on another adult. The short budget is for testing the setup.

```json
[
  {"algorithm": "ppo-feedforward", "seed": 101, "device": "cpu",
   "patients": ["adult#001"], "eval_patients": ["adult#002"],
   "solver": "rk4", "n_envs": 4, "horizon": 8, "total_transitions": 160,
   "eval_score_minutes": 5},
  {"algorithm": "ppo-feedforward", "seed": 102, "device": "cpu",
   "patients": ["adult#001"], "eval_patients": ["adult#002"],
   "solver": "rk4", "n_envs": 4, "horizon": 8, "total_transitions": 160,
   "eval_score_minutes": 5}
]
```

Save the array as `rows.json`. Check the group, then train.

```bash
python -m glucoenv.learning.batched_train --configs rows.json --preflight
python -m glucoenv.learning.batched_train --configs rows.json --output results/paired
```

- Each group uses one algorithm and compatible network and update shapes.
  For `sac` and `td3`, budget for replay capacity, warm-up and at least one
  actor update per policy.
- For CUDA, set each row's `device` to `cuda` and `solver` to `rk4-fused`.
  Add `--cuda-graphs` to both commands to use graph capture. Preflight
  estimates memory against currently free GPU memory. It reserves no resources.
  If the group is too large, split the rows into smaller groups with separate
  outputs. Keep the environment count and training budget per policy fixed.
- The trainer writes `result.json`, `events.jsonl`, checkpoints and individual
  `row-*/policy.pt` files. To continue an interrupted group, use the same
  configurations and flags, add `--resume results/paired/checkpoint.json`
  and specify a new output directory.
- To compare batch widths, run
  `python -m benchmarks.batched_training --configs rows.json --widths 1 2 --output results/widths`.

## 60-policy PPO benchmark

This example runs the workload from the **Symbiont64 technical report,
Version 5.0**. It generates its own meals, sensor noise and calibrated
starting states. No private datasets or pretrained policies are needed.

Ten adults and ten adolescents each have three independently trained policies
(seeds 12, 13 and 14). Every policy receives 196 updates of 4,096 transitions
for **48,168,960 transitions** across the cohort.

| Environments per policy | Steps per rollout | Total environments | V5 training | Example training | Example total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 256 | 960 | 60.1 s | 56.1 s | 151.7 s |
| 32 | 128 | 1,920 | 37.8 s | 36.5 s | 94.2 s |

Training time covers PPO rollout collection and optimisation on one NVIDIA
RTX 2080 SUPER with 8 GiB. The example timings are single verification runs of
the commands below. The totals include generating inputs from scratch,
validation, checkpointing and export. Input preparation alone took 82.6 s
and 44.9 s respectively. Held-out scoring is separate. Timings vary with
hardware and software.

The 32-environment variant shortens the rollout horizon, which can change
what a policy learns.

```bash
python -m benchmarks.ppo_cohort --preflight
python -m benchmarks.ppo_cohort --output results/ppo-16
python -m benchmarks.ppo_cohort --n-envs 32 --output results/ppo-32
```

For a quick GPU check, add `--policies 3 --updates 5`. To run all 60 policies
in smaller groups, add `--group-size 6`. Check `result.json` for phase times
and validation scores. The benchmark uses its own fixed meal, calibration,
reward-centering and learning-rate protocol. Use the general trainer above
for configurable PPO, SAC and TD3 experiments.

### Comparing with older versions

The simulator now converts meal grams to milligrams consistently during
digestion, samples the sensor at time zero and clears history on reset.
The basal-bolus controller also corrects the glucose target and meal
cooldown. Recheck trajectories before comparing results with earlier versions.

## Tests

```bash
python -m pip install -e '.[dev]'
python -m pytest -q -rs
```

CUDA-specific tests skip when a GPU is unavailable. Set
`GLUCOENV_TEST_COMPILE=1` to include optional compilation checks.

## Citing

For the accelerated simulator and multi-policy benchmark, cite the technical report.

```bibtex
@techreport{hettiarachchi2026glucoenv,
  author      = {Hettiarachchi, Chirath},
  title       = {{GluCoEnv}: A GPU-Accelerated Simulation Environment for Reinforcement Learning in Type 1 Diabetes},
  institution = {Symbiont64},
  type        = {Technical Report},
  number      = {Version 5.0},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/RL4H/GluCoEnv}
}
```

The original simulator and the [2023 ANU PhD thesis (DOI 10.25911/CXAQ-3151)](https://doi.org/10.25911/CXAQ-3151)
provide background on glucose control with reinforcement learning.

```bibtex
@misc{hettiarachchi2022glucoenv,
  author = {Hettiarachchi, Chirath},
  title  = {{GluCoEnv}: A Reinforcement Learning Environment for Glucose Control in Type 1 Diabetes},
  year   = {2022},
  url    = {https://github.com/RL4H/GluCoEnv}
}

@phdthesis{hettiarachchi2023reinforcement,
  author = {Hettiarachchi, Chirath},
  title  = {Reinforcement Learning-based Artificial Pancreas Systems to Automate Treatment in Type 1 Diabetes},
  school = {The Australian National University},
  year   = {2023},
  doi    = {10.25911/CXAQ-3151}
}
```

## Acknowledgements

GluCoEnv builds on the UVA/Padova 2008 model and Jinyu Xie's
[Simglucose](https://github.com/jxx123/simglucose). We thank the developers
of [PyTorch](https://pytorch.org/), [torchdiffeq](https://github.com/rtqichen/torchdiffeq)
and [torchcubicspline](https://github.com/patrick-kidger/torchcubicspline).

GluCoEnv is available under the [MIT licence](LICENSE.txt).
Please use [GitHub Issues](https://github.com/RL4H/GluCoEnv/issues) for bug
reports and feature requests.

## Contribution statement

Chirath Hettiarachchi implemented the original GluCoEnv simulator in PyTorch
(2022) to run on the GPU. The present work extends that original implementation
to achieve high-throughput, cohort-scale reinforcement learning.

OpenAI Codex, using the gpt-6.2-sol and gpt-6.3-astra models primarily at Max and
Ultra reasoning effort, assisted with the systems extensions, benchmarking, and
initial technical report—including fusing the Triton/CUDA ODE solver, reducing
kernel-launch overhead with CUDA Graphs, and batching PPO updates across
independent patient policies.

Google Antigravity, using the Gemini Neon model at High reasoning effort,
assisted with manuscript revision, structural consolidation, scientific editing,
figure redesign and verification, reference verification, and LaTeX build
configuration.

The author conceived and directed the study, made all scientific decisions,
verified the findings, and takes full responsibility for the manuscript and
its conclusions.
