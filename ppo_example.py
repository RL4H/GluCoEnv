"""A short run of two independent PPO fits with validation and actor export."""

import argparse
from pathlib import Path

import torch

from glucoenv.learning.batched_train import preflight, run_batched_training
from glucoenv.learning.train import TrainConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/ppo-example"))
    args = parser.parse_args()
    cuda = args.device == "cuda"
    rows = [
        TrainConfig(algorithm="ppo-feedforward", device=args.device, seed=seed,
                    patients=("adult#001",), eval_patients=("adult#002",),
                    n_envs=4, horizon=8, epochs=2, minibatch_size=16, total_transitions=160,
                    solver="rk4-fused" if cuda else "rk4", substeps=32, eval_score_minutes=5)
        for seed in (101, 102)
    ]
    torch.set_num_threads(1)
    plan = preflight(rows, cuda_graphs=cuda)
    if plan["fits"] is False:
        parser.error(plan["reason"])
    result = run_batched_training(rows, args.output, cuda_graphs=cuda)
    if result["status"] != "completed":
        raise RuntimeError(result["reason"])
    for policy in result["policies"]:
        print(policy["path"])


if __name__ == "__main__":
    main()
