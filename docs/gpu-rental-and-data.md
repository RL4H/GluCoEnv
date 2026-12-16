# GPU rental and return of experiment data

## Recommendation before paying

The research PPO (windowed LSTM and feedforward), SAC and TD3 pipelines now pass
CPU training, fixed-bank evaluation and full checkpoint/resume validation. See
[the retained CPU evidence](../benchmarks/results/learning-cpu/README.md) and
[execution/admission commands](learning-executor.md). The next stage is actual
CUDA numerical/device qualification and a measured cost forecast; CPU passes do
not establish CUDA readiness or convergence.

Start with one **on-demand NVIDIA L4, 24 GB**, on a verified Vast.ai host. A single
**A10, 24 GB**, is a reasonable fallback if the complete host offer is materially
cheaper. A10G is the AWS variant name; check the actual Vast.ai model rather than
assuming an A10 listing is an A10G. Neither card is established as faster for this
workload: the first pilot measures that. Do not rent both initially.

Select at least 8 **allocated/effective** CPU cores, 32 GB allocated host RAM,
100 GB local disk, host reliability at least 0.99, a usable direct SSH port, and
reasonable network throughput. Prefer an SSH-ready Ubuntu 22.04 development
image with Python 3.10 and a working NVIDIA driver. The separate environment
script installs the project's CUDA 11.8 PyTorch wheels; check driver/runtime and
compilation on the actual machine. A provider image/template ID has not been
verified, so do not infer one from this document.

Use on-demand rather than interruptible pricing for the first qualification.
A **US$0.50/hour compute price ceiling** is a proposed selection rule, not a live
Vast.ai quote. Compare total host/compute price and the separately quoted disk,
download and upload charges. Live listings were inaccessible from this Cloud
runtime; see [the provenance and access research](vast-ai-research.md).

**Do not start the rental yet.** The current Cloud runtime has neither verified
outbound SSH nor a configured outbound TCP/VPN grant. Its HTTP proxy also denies
Vast.ai's domains. A public SSH command and a key cannot, by themselves, fix that
network route. Establish a supported route first, or agree to a user-launched
runner/manual self-hosted CI workflow on the GPU. Creating a workflow file has
not registered a runner or rented a machine.

## Agreed total study ceiling

The user set a **US$100 total budget** in this conversation. This is a planning
limit, not authorization to purchase an instance or a forecast that every
algorithm will converge. A staged allocation is:

| Envelope | Maximum allocation | Release condition |
| --- | ---: | --- |
| Initial access/setup/engineering pilot | US$5 | Working execution and data-return route; at most four initial hours. |
| Compact confirmatory learning study | US$70 | Learner readiness, GPU numerical gates and measured per-algorithm runtime forecast. |
| Short second-GPU systems comparison | US$5 | First GPU succeeds; identical qualified workloads and source revision. |
| Storage, transfer, retries and uncommitted reserve | US$20 | Actual quoted charges and remaining balance checked. |

At the proposed compute ceiling of US$0.50/hour, the trial-compute envelope is at
most 140 hours. The compact report design specifies 70 trials capped at two
hours each; reaching a cap does not imply reaching an interaction/quality target.
This leaves no license to run the complete Cartesian product of variants. A
lower rate or early completion preserves the remainder; it does not automatically
authorize spending it on new experiments. Count all offers and both machines
against the same US$100 total, including setup/idle time and retained storage.

Only release the confirmatory envelope after the pilot predicts that mandatory
contrasts fit. If SAC/TD3 runtime or a slow configuration prevents that, freeze a
smaller scientifically coherent study before confirmation (PPO first, SAC next,
TD3/extra hardware optional), or request a revised budget. Never quietly omit
failed seeds, relax fidelity, or present cap-censored trials as complete.
The run-time limits in Python do not stop provider billing; stopping paid
instances and checking retained-storage charges remain explicit operations.

## Initial duration and cost

Use a **four-hour pilot ceiling**, billed hourly rather than a long advance
commitment. Aim to spend roughly the first portion on access/setup and numerical
qualification, then measure simulation and real PPO/SAC/TD3 collection/update throughput,
profile the bottleneck, and export evidence. This is an engineering window, not
a promise of convergence or a complete paper dataset. Stop earlier if an access,
accuracy or setup gate fails. The pilot does not authorize a purchase.

| Illustrative quoted compute rate | Four-hour compute subtotal |
| ---: | ---: |
| US$0.20/hour | US$0.80 |
| US$0.35/hour | US$1.40 |
| US$0.50/hour | US$2.00 |

These are arithmetic examples, not observed offers. Add the offer's actual disk,
network, billing and tax terms. The current staged plan reserves US$5 of the agreed US$100 total for the pilot;
this is not a spending authorization or a guaranteed all-inclusive price. Stopped
compute can retain billable storage; verify the provider's terms and retain
verified results before removing a disk/instance.

The paper-style PPO designs are larger. The balanced primary design has
4,718,592 environment interactions per fixed-interaction trial. The minimum
30-trial study contains 15 fixed-interaction trials and 15 fixed-wall-budget
trials. Those first 15 alone collect 70,778,880 interactions:

| Hypothetical measured end-to-end training rate | Fixed-interaction portion only | Compute at US$0.50/hour |
| ---: | ---: | ---: |
| 1,000 transitions/s | 19.66 hours | US$9.83 |
| 5,000 transitions/s | 3.93 hours | US$1.97 |

For a concrete sensitivity calculation, if the 15 wall-budget trials each use
exactly the default two hours, they add 30 hours. The two illustrative rates
above would then imply approximately **33.9–49.7 training hours**, or
**US$17.0–24.8 compute at US$0.50/hour**, before setup, numerical/scaling runs,
held-out evaluation and transfer. This is a conditional calculation, not a
booking recommendation; actual end-to-end rates, stopping rules and final
budgets are not measured yet. Evaluation included inside a declared wall budget
must not be added a second time. Unincluded final evaluation still adds time.

Neither throughput is a GPU prediction. Add the 15 explicitly bounded wall-time
trials, numerical/scaling jobs, held-out evaluation, setup, profiling and export.
The design's default two-hour cap per trial means 60 trial-hours at most for 30
trials, or 160 for the expanded 80-trial PPO design; these are configured stop
limits, not estimated durations. A fixed-interaction trial that hits its cap
before its target is incomplete and cannot silently enter a matched-budget plot.
SAC/TD3 need their own measured collection/update rates, replay warmup and
update-to-data ratios. They are already included in the 70-trial report-core
preset, rather than added outside its allocation. A simulator FPS number cannot
price those algorithms. Reserve the pilot-forecast complete held-out test and
export cost within the US$20 reserve before admitting core training.

After the pilot, estimate each configuration separately:

`cost = quoted hourly rate * (setup + validation + measured training + evaluation + export) / 3600 + disk/network charges`

Use observed timing ranges and reserve time for failures; do not assume linear
scaling at an unmeasured batch size. Approve a longer budget only after this
calibration and before the five-seed study. See [the paper-derived study](isaac-gym-study.md)
and [learning readiness](rl-study-readiness.md) for exactly what remains to implement.

## Information to share and authentication

Safe non-secret fields to share in chat:

- instance ID and the selected public offer's GPU, allocated CPU/RAM/disk and prices;
- the exact provider **Connect SSH** command containing host, port and login;
- the SSH host's trusted SHA256 fingerprint, obtained through the provider console
  or web terminal rather than trusting an unauthenticated network scan;
- how long the instance should remain running and the agreed budget ceiling.

Do **not** paste a Vast.ai API key, account password, SSH private key or storage
credential into chat. Once a supported route is established, a scoped task SSH
key can be created here; only its **public** key goes into Vast.ai. No private
key has been created or sent as part of the current planning work. A Vast.ai API
key is unnecessary for ordinary SSH execution on an already rented instance.
If a later supported operation genuinely requires one, bind it through secure
settings with an appropriate scope/destination, never in a script or chat.

Current provider API command documentation does not establish arbitrary Python
execution as a replacement for SSH, and its copy helper still uses SSH/rsync.
Do not buy a rental based on an unverified API-execution workaround. The packaged
provider copy CLI also disables host-key checking; use an authorized transfer
route with trusted host-key verification instead.

## Data contract and return

Before launching the study, fix its source commit, environment/dependency
versions, patient/scenario split, seeds, solver/dtype, observation/action/reward
contract, budgets and predefined quality thresholds. Retain every job status,
including failed, timed-out and unrun jobs. No existing timing CLI is evidence
that all learning curves, clinical traces or additional algorithms are ready.
The [figure contracts](isaac-gym-study.md) map each plot to its required data.

Keep one experiment output root containing the plan, source archive/hash,
configuration and hardware/driver metadata, raw timing samples, learning/evaluation
logs, selected checkpoints with optimizer/normalizer/RNG state, fixed evaluation
traces and generated figures. Keep credentials outside that root. Aggregate
training metrics online and retain detailed evaluation traces; recording every
state of every training environment is unnecessary for most figures and can
waste storage and transfer budget.

Stop writes before packaging, then on the GPU host run:

```sh
python -m experiments.archive_run pack results/gpu-pilot /workspace/artifacts/gpu-pilot.tar.gz
python -m experiments.archive_run verify /workspace/artifacts/gpu-pilot.tar.gz
```

Transfer both `gpu-pilot.tar.gz` and `gpu-pilot.tar.gz.sha256` through the
established route. Repeat verification in the Codex Cloud workspace after
receipt. The archive contains a per-file SHA256/size manifest; the verifier
streams contents without extracting paths. It preserves failed outputs too and
reports archive integrity separately from experiment success. Packaging refuses
an existing destination, symlinks and an archive placed inside its own input.

The pack/verify path has been tested on the existing CPU run, not on a GPU or a
remote transfer. There is no automatic return connection yet. If direct access
cannot be arranged, the user-run alternative must include a working return path
(e.g. user download and re-upload, or explicitly configured artifact storage)
before spending on the full study. Do not destroy the only data copy or assume
an interrupted transfer is complete. Verify the returned manifest first, then
stop paid compute and review remaining storage billing.
