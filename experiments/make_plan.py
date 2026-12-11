"""Create explicit, reviewable experiment jobs; execute with run_matrix.py."""
import argparse
import json
from pathlib import Path


def make_plan(profile, include_compile=False, legacy_root=None, rk4_substeps=32, include_convergence=False):
    smoke = profile == "cpu-smoke"
    pilot = profile == "gpu-pilot"
    jobs = []
    gates = {}
    devices = ["cpu"] if smoke else ["cpu", "cuda"]
    variants = [("dopri5", 8, False), ("rk4", rk4_substeps, False)]
    if include_compile:
        variants.append(("rk4", rk4_substeps, True))
    dtypes = ["float64"] if smoke else ["float32", "float64"]
    for device in devices:
        for dtype in dtypes:
            for solver, substeps, compile_rhs in variants:
                label = f"{device}-{dtype}-{solver}-{substeps}-compile{int(compile_rhs)}"
                identifier = "validate-" + label
                args = {"subjects": "adolescent#001,adult#001,child#001" if smoke else "all",
                        "protocol": "all", "minutes": 120 if smoke else 1440,
                        "solver": solver, "substeps": substeps, "dtype": dtype, "device": device,
                        "seed": 0, "bg-max-tolerance": 0.5, "state-relative-tolerance": 0.002,
                        "reference-rtol": 1e-10, "reference-atol": 1e-12}
                if compile_rhs:
                    args["compile"] = True
                jobs.append({"id": identifier, "kind": "reference", "args": args})
                gates[(device, dtype, solver, substeps, compile_rhs)] = identifier
            if include_convergence:
                for substeps in (2, 4, 8, 16, 64):
                    if substeps == rk4_substeps:
                        continue
                    jobs.append({"id": f"convergence-{device}-{dtype}-rk4-{substeps}", "kind": "reference",
                                 "args": {"subjects": "adolescent#001,adult#001,child#001" if smoke else "all",
                                          "protocol": "all", "minutes": 120 if smoke else 1440,
                                          "solver": "rk4", "substeps": substeps, "dtype": dtype, "device": device,
                                          "seed": 0, "bg-max-tolerance": 0.5, "state-relative-tolerance": 0.002,
                                          "reference-rtol": 1e-10, "reference-atol": 1e-12}})
    for device in devices:
        sizes = [1, 16] if smoke else (([1, 32] if device == "cpu" else [1, 32, 256, 1024]) if pilot else
                                     ([1, 16, 64, 256] if device == "cpu" else [1, 16, 64, 256, 1024, 4096, 16384]))
        for dtype in dtypes:
            for solver, substeps, compile_rhs in variants:
                for mode in ["patient", "env"]:
                    for seed in ([0] if smoke or pilot else [0, 1, 2]):
                        group = f"{device}-{dtype}-{solver}-{substeps}-{mode}-compile{int(compile_rhs)}-seed{seed}"
                        for size in sizes:
                            args = {"backend": "glucoenv", "mode": mode, "n-envs": size,
                                    "steps": 20 if smoke else (50 if pilot else 288), "warmup": 2 if smoke else (10 if pilot else 20),
                                    "repetitions": 3 if smoke or pilot else 10, "solver": solver,
                                    "substeps": substeps, "dtype": dtype, "device": device,
                                    "threads": 1, "seed": seed}
                            if compile_rhs:
                                args["compile"] = True
                            jobs.append({"id": f"throughput-{group}-n{size}", "kind": "throughput",
                                         "args": args, "capacity_group": group,
                                         "requires": [gates[(device, dtype, solver, substeps, compile_rhs)]]})
    # Run the native CPU reference on the same rented host. Multiprocess scaling
    # must be a separate labeled experiment; do not imply these runs use workers.
    for mode in ["patient", "env"]:
        for size in ([1] if smoke else ([1, 32] if pilot else [1, 16, 64])):
            jobs.append({"id": f"simglucose-{mode}-n{size}", "kind": "throughput",
                         "args": {"backend": "simglucose", "mode": mode, "n-envs": size,
                                  "steps": 20 if smoke else (50 if pilot else 288), "warmup": 2 if smoke else (10 if pilot else 20),
                                  "repetitions": 3 if smoke or pilot else 10, "threads": 1, "seed": 0,
                                  "device": "cpu", "dtype": "float64"}})
            if legacy_root is not None:
                jobs.append({"id": f"legacy-{mode}-n{size}", "kind": "throughput",
                             "args": {"backend": "legacy", "mode": mode, "n-envs": size,
                                      "steps": 20 if smoke else (50 if pilot else 288), "warmup": 2 if smoke else (10 if pilot else 20),
                                      "repetitions": 3 if smoke or pilot else 10, "threads": 1, "seed": 0,
                                      "device": "cpu", "dtype": "float32", "legacy-root": str(legacy_root),
                                      "legacy-ref": "ceee3ae96e647979af8bee80c7f3a8df0b9a88b2"}})
    if not smoke:
        for workers in ([1, 2, 4] if pilot else [1, 2, 4, 8]):
            for size in ([32] if pilot else [16, 64, 256]):
                for seed in ([0] if pilot else [0, 1, 2]):
                    jobs.append({"id": f"simglucose-pool-workers{workers}-n{size}-seed{seed}", "kind": "pool",
                                 "args": {"workers": workers, "n-envs": size, "steps": 50 if pilot else 288,
                                          "warmup": 10 if pilot else 20, "repetitions": 3 if pilot else 10,
                                          "threads": 1, "seed": seed}})
    for device in devices:
        sizes = [2] if smoke else (([32] if device == "cpu" else [32, 256]) if pilot else
                                  ([1, 16, 64] if device == "cpu" else [1, 16, 64, 256, 1024]))
        for dtype in dtypes:
            for solver, substeps, compile_rhs in variants:
                for seed in ([0] if smoke or pilot else [0, 1, 2]):
                    group = f"ppo-{device}-{dtype}-{solver}-{substeps}-compile{int(compile_rhs)}-seed{seed}"
                    for size in sizes:
                        args = {"device": device, "n-env": size, "n-step": 8 if smoke else 32,
                                "updates": 1 if smoke else (2 if pilot else 5), "warmup-updates": 0 if smoke and not compile_rhs else 1,
                                "repetitions": 1 if smoke else (3 if pilot else 10),
                                "solver": solver, "substeps": substeps, "dtype": dtype, "seed": seed,
                                "eval-interval": 0}
                        if compile_rhs:
                            args["compile"] = True
                        jobs.append({"id": f"{group}-n{size}", "kind": "ppo", "args": args,
                                     "capacity_group": group,
                                     "requires": [gates[(device, dtype, solver, substeps, compile_rhs)]]})
    return {"schema_version": 1, "profile": profile,
            "notes": ["All tolerances are provisional engineering gates, not clinical validation.",
                      "Failure of a reference gate blocks dependent performance jobs.",
                      "PPO timing is real training with evaluation disabled explicitly; full learning curves require separate experiments; see docs/performance.md.",
                      "Native multiprocessing patient runs include per-minute IPC; sequential environment runs remain a distinct workload."],
            "jobs": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["cpu-smoke", "gpu-pilot", "gpu-full"], required=True)
    parser.add_argument("--include-compile", action="store_true", help="Add experimental compiled RHS, with its own parity gate")
    parser.add_argument("--legacy-root", type=Path, help="Optional external git-archive baseline checkout; never create a worktree")
    parser.add_argument("--rk4-substeps", type=int, default=32, help="Candidate fixed-step precision; every configuration still needs its full parity gate")
    parser.add_argument("--include-convergence", action="store_true", help="Add costly coarse/fine accuracy probes; failed probes remain failures and may fail the overall manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new plan path")
    if args.rk4_substeps <= 0:
        parser.error("rk4-substeps must be positive")
    if args.legacy_root is not None and not (args.legacy_root / "glucoenv").is_dir():
        parser.error("legacy-root must contain the archived glucoenv package")
    plan = make_plan(args.profile, args.include_compile, args.legacy_root.resolve() if args.legacy_root else None,
                     args.rk4_substeps, args.include_convergence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {len(plan['jobs'])} jobs to {args.output}")


if __name__ == "__main__":
    main()
