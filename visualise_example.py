"""Plot a simulated trajectory with glucose, meals and insulin on a shared clock."""

import argparse

from glucoenv import T1DEnv
from glucoenv.env.memory import Memory
from glucoenv.visualiser.trajectory import Trajectory, plot_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--agent", choices=("cpu", "cuda"))
    parser.add_argument("--n-envs", "--n_env", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if args.n_envs < 1 or args.steps < 1:
        parser.error("Use positive environment and step counts")
    patients = ["adolescent#001", "adolescent#002"][:args.n_envs]
    env = T1DEnv.make(env=patients, n_env=args.n_envs, device=args.device,
                      start_time=360, solver="rk4-fused" if args.device == "cuda" else "rk4")
    controller = T1DEnv.benchmark_controller(env=patients, n_env=args.n_envs, sample_time=env.sample_time,
                                             mode="error_quadratic", device=args.agent or args.device,
                                             env_device=args.device)
    mem = Memory(device=args.device, env=env, n_steps=args.steps)
    action = controller.init_action()
    for i in range(args.steps):
        obs, _, done, info = env.step(action)
        mem.update(step=i, glucose=info["BG"], CGM=obs, insulin=action,
                   CHO=info["meal"], MA=info["meal_announcement"], t=info["time"])
        action = controller.get_action(glucose=obs, done=done, meal=info["SBB_MA"], t=info["time"])
    from matplotlib import pyplot as plt
    for i, patient in enumerate(patients):
        plot_trajectories([Trajectory.from_memory(mem, lane=i, label=patient)])
    plt.show()


if __name__ == "__main__":
    main()
