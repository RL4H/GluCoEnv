"""Train the 60 independent PPO policies from the GluCoEnv V5 benchmark.

Run from a checkout with python -m benchmarks.ppo_cohort --output results/cohort.
The fixed benchmark has its own calibration, reward and validation protocol.
Use glucoenv.learning.batched_train for general training configurations.
"""

import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import torch

from glucoenv.learning.batch_memory import MIB
from glucoenv.learning.batched_ppo import BatchedPPO
from glucoenv.learning.batched_train import preflight
from glucoenv.learning.policy import _write_policy, file_hash
from glucoenv.learning.provenance import continuation_identity, source_identity
from .cohort_inputs import SAMPLES, STARTS, UPDATES, cohort, inputs, streams


def plan_group(rows):
    plan = preflight(rows, cuda_graphs=True)
    # In addition to PPO, hold simultaneous per-policy and stacked copies of
    # starts, meals, sensor and rollout noise. Allow for validation and calibration.
    extra = (512 + 40 * len(rows)) * MIB
    plan["input_and_validation_bytes"] = extra
    plan["estimated_total_bytes"] += extra
    per_row = (plan["estimated_total_bytes"] - plan["estimated_shared_bytes"] - 512 * MIB) // len(rows)
    available = plan["budget_bytes"] - plan["estimated_shared_bytes"] - 512 * MIB
    plan["suggested_max_policies"] = max(0, available // per_row)
    plan["fits"] = plan["estimated_total_bytes"] <= plan["budget_bytes"]
    if not plan["fits"]:
        width = plan["suggested_max_policies"]
        plan["reason"] = (f"Insufficient free GPU memory. Retry with --group-size {width} or smaller."
                          if width else "Free more GPU memory or use a larger GPU.")
    return plan


def score(frames):
    """Count every scheduled step, with zero credit following early termination."""
    if not torch.isfinite(frames).all():
        raise FloatingPointError("Nonfinite validation trajectory")
    values, done = frames.unbind(-1)
    active = done.cumsum(0) - done == 0
    in_range = (values >= 70) & (values <= 180) & active
    return [dict(full_tir=100 * value, failures=count, starts=done.size(2))
            for value, count in zip(in_range.double().mean((0, 2)).tolist(), done.any(0).sum(1).tolist())]


def validate(rows, banks, agent):
    from .cohort_sim import Cohort

    results = []
    # Match the benchmark's fixed validation groups of at most 3,000 lanes.
    for i in range(0, len(rows), 6):
        group = rows[i:i + 6]
        actors = [agent.export(j).actor for j in range(i, i + len(group))]
        exam = Cohort(group, banks[i:i + 6], actors, validating=True)
        results.extend(score(exam.run()))
        del exam
    return results


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def update(agent, rollout, cumulative):
    """Center each learner's rewards before GAE, including the current rollout."""
    cumulative.add_(rollout["rewards"].sum((0, 2, 3), dtype=torch.float64))
    mean = (cumulative / (agent.interactions + SAMPLES + 1e-4)).float()
    rollout["rewards"] = rollout["rewards"] - mean[None, :, None, None]
    if agent.updates == 147:
        agent.lr.fill_(.00003)
    return agent.update(rollout)


def run_group(rows, updates, folder, source):
    from .cohort_sim import Cohort

    plan = plan_group(rows)
    if not plan["fits"]:
        raise MemoryError(plan["reason"])
    folder.mkdir()
    torch.cuda.reset_peak_memory_stats()
    started = timestamp()
    agent = BatchedPPO(rows, cuda_graphs=True)
    for generator, row in zip(agent.optimizer_rng, rows):
        generator.manual_seed(streams(row)["optimizer"])
    train, validation = [], []
    for i, row in enumerate(rows):
        training_bank, fixed_day = inputs(row)
        train.append(training_bank)
        validation.append(fixed_day)
        if (i + 1) % 10 == 0:
            print(f"Prepared {i + 1}/{len(rows)} policies", flush=True)
    sim = Cohort(rows, train, agent)
    del train, training_bank
    cumulative = torch.zeros(len(rows), dtype=torch.float64, device="cuda")
    phases = dict(preparation=timestamp() - started, collection=0., optimization=0.,
                  validation=0., checkpoint=0., export=0.)
    visits = []
    for iteration in range(updates + 1):
        if iteration:
            before = timestamp()
            rollout = sim.run()
            middle = timestamp()
            metrics = update(agent, rollout, cumulative)
            end = timestamp()
            phases["collection"] += middle - before
            phases["optimization"] += end - middle
            with (folder / "training.jsonl").open("a") as handle:
                record = dict(update=iteration, collection=middle - before, optimization=end - middle,
                              actor_steps=[m["actor_steps"] for m in metrics])
                print(json.dumps(record, allow_nan=False), file=handle)
        if iteration % 49 == 0 or iteration == updates:
            before = timestamp()
            path = folder / f"checkpoint-{iteration:03}.pt"
            torch.save(dict(learner=agent.checkpoint_state(), simulation=sim.state(),
                            cumulative_reward=cumulative, learning_rate=agent.lr), path)
            middle = timestamp()
            scores = validate(rows, validation, agent)
            phases["checkpoint"] += middle - before
            phases["validation"] += timestamp() - middle
            visits.append(dict(update=iteration, results=scores))
            print(f"Update {iteration}/{updates}  mean full-day TIR "
                  f"{sum(r['full_tir'] for r in scores) / len(scores):.2f}%", flush=True)

    before = timestamp()
    digest = file_hash(path)
    weights = agent.actor_weights()
    for i, row in enumerate(rows):
        name = f"{row.patients[0].replace('#', '-')}-seed{row.seed}"
        state = dict(algorithm="ppo", config=agent.config["rows"][i],
                     actor={k: v[i] for k, v in weights.items()})
        config = dict(algorithm=row.algorithm, device=row.device, patients=row.patients, seed=row.seed,
                      max_insulin=row.max_insulin, action_curve=row.action_curve, task_version=row.task_version,
                      protocol="cohort-v5", cgm_min=39., cgm_max=600., interactions=agent.interactions)
        _write_policy(state, folder / name / "policy.pt", config, source, digest)
    phases["export"] += timestamp() - before
    return dict(phase_seconds=phases, visits=visits, elapsed_seconds=timestamp() - started,
                memory=plan, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-envs", type=int, choices=(16, 32), default=16)
    parser.add_argument("--policies", type=int, default=60, help="Run a prefix for a shorter probe")
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--group-size", type=int, default=60, help="Split policies without changing each fit")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args(argv)
    if not (1 <= args.policies <= 60 and 1 <= args.group_size <= 60 and 1 <= args.updates <= UPDATES):
        parser.error("Choose 1–60 policies per group and 1–196 updates")
    if not args.preflight and args.output is None:
        parser.error("--output is required for training")
    if not torch.cuda.is_available():
        parser.error("This benchmark requires CUDA. See README.md for a CPU example.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    start = time.perf_counter()
    rows = cohort(args.n_envs)[:args.policies]
    plan = plan_group(rows[:args.group_size])
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return 0 if plan["fits"] else 2
    if not plan["fits"]:
        parser.error(plan["reason"])
    dest = args.output
    if dest.exists():
        parser.error("Choose a new output directory")
    parent = next(p for p in dest.resolve().parents if p.exists())
    if shutil.disk_usage(parent).free < (128 + 5 * len(rows)) * MIB:
        parser.error("Allow more free disk space for checkpoints")
    dest.mkdir(parents=True)
    identity = source_identity()
    config = dict(protocol="cohort-v5", updates=args.updates, group_size=args.group_size,
                  environments_per_policy=args.n_envs, horizon=rows[0].horizon,
                  transitions_per_policy=args.updates * SAMPLES, validation_starts=STARTS,
                  patients=[dict(patient=r.patients[0], seed=r.seed, streams=streams(r)) for r in rows],
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__), source=identity)
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    groups = []
    for i in range(0, len(rows), args.group_size):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            groups.append(run_group(rows[i:i + args.group_size], args.updates,
                                    dest / f"group-{i:03}", continuation_identity(identity)))
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            parser.error(f"{exc} Choose a smaller --group-size or a larger free GPU.")
    phases = {name: sum(group["phase_seconds"][name] for group in groups)
              for name in groups[0]["phase_seconds"]}
    summary = dict(transitions=len(rows) * args.updates * SAMPLES, phase_seconds=phases,
                   training_seconds=phases["collection"] + phases["optimization"],
                   elapsed_seconds=timestamp() - start)
    (dest / "result.json").write_text(json.dumps(dict(**summary, groups=groups),
                                               indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
