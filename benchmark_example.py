"""Run the standard basal-bolus controller on a batch of virtual patients."""

import argparse
import time

import torch

from glucoenv import T1DEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--agent", choices=("cpu", "cuda"), help="Defaults to the simulator device")
    parser.add_argument("--n-envs", "--n_env", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.steps <= 0 or args.n_envs <= 0:
        parser.error("Use positive environment and step counts")
    solver = "rk4-fused" if args.device == "cuda" else "rk4"
    patients = ["adolescent#001", "adult#001", "child#001"][:args.n_envs]
    env = T1DEnv.make(env=patients, n_env=args.n_envs, device=args.device, solver=solver, seed=0)
    controller = T1DEnv.benchmark_controller(env=patients, n_env=args.n_envs, sample_time=env.sample_time,
                                             device=args.agent or args.device, env_device=args.device)
    action = controller.init_action()
    use_cuda = "cuda" in (args.device, args.agent)
    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        obs, _, done, info = env.step(action)
        action = controller.get_action(glucose=obs, done=done, meal=info["SBB_MA"], t=info["time"])
    if use_cuda:
        torch.cuda.synchronize()
    print(f"{args.n_envs * args.steps} transitions in {time.perf_counter() - start:.3f} s including first step")


if __name__ == "__main__":
    main()
