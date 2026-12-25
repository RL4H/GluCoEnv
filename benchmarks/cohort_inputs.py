"""Generate the V5 PPO inputs from patient parameters. No external data files."""

from functools import lru_cache

import numpy as np
import torch

from glucoenv.env.core import get_params_withName, setup_envs, setup_sensor
from glucoenv.learning.train import TrainConfig

PATIENTS = tuple(f"{group}#{i:03}" for group in ("adult", "adolescent") for i in range(1, 11))
SEEDS = (12, 13, 14)
UPDATES = 196
SAMPLES = 4096
STARTS = 500
MEAL_TIMES = np.array([[420, 540], [720, 840], [1140, 1260]])
CARBS = np.array([[30, 60], [70, 100], [50, 110]])


def cohort(n_envs):
    """Interleave adults and adolescents. Repeated policy seeds pair initial weights."""
    if n_envs not in (16, 32):
        raise ValueError("Choose 16 or 32 environments per policy")
    return [
        TrainConfig(algorithm="ppo-feedforward", patients=(name,), seed=seed, device="cuda",
                    n_envs=n_envs, horizon=SAMPLES // n_envs, total_transitions=UPDATES * SAMPLES,
                    solver="rk4-fused", substeps=32, gamma=1., gae_lambda=1., eval_score_minutes=1440,
                    eval_patients=(name,), eval_seeds=(400000 + 1000 * index + 10 * seed,),
                    holdout_by_protocol_seed=True)
        for i in range(10) for index in (i, i + 10) for name in (PATIENTS[index],) for seed in SEEDS
    ]


def streams(row):
    offset = 1000 * PATIENTS.index(row.patients[0]) + 10 * row.seed
    return dict(meals=100000 + offset, initial=200000 + offset, sensor=300000 + offset,
                validation_initial=400000 + offset, validation_sensor=500000 + offset,
                rollout=600000 + offset, optimizer=700000 + offset, validation_actions=800000 + offset)


@lru_cache(maxsize=20)
def basal(name):
    params = get_params_withName(name)
    return float(params.u2ss) * float(params.BW) / 6000


def meals(seed, lanes):
    plans = []
    for lane in range(lanes):
        rng = np.random.default_rng(np.random.SeedSequence([seed, lane]))
        times = rng.integers(MEAL_TIMES[:, 0], MEAL_TIMES[:, 1] + 1, size=(2048, 3))
        grams = rng.integers(CARBS[:, 0], CARBS[:, 1] + 1, size=(2048, 3))
        grams *= rng.random((2048, 3)) < .95
        plans.append(np.column_stack((times, grams)))
    return np.stack(plans).astype(np.int32)


def sensor_noise(n, seed, length, indices=None):
    source = setup_sensor("GuardianRT", n, "cuda", seed)._noise_generator
    chunks = []
    for _ in range((length + 29) // 30):
        values = source._get_noise_seq()
        chunks.append(values if indices is None else values.index_select(0, indices))
    return torch.cat(chunks, 1)[:, :length].contiguous()


@torch.no_grad()
def calibrate(name, n, seed):
    """An hour at basal infusion before the first policy observation."""
    patient = setup_envs("cuda", [name] * n, n, 0, solver="rk4-fused", substeps=32)
    columns = [3, 4, 12]
    mean = patient.states[0, columns].cpu().numpy().astype(np.float64)
    initial = np.random.default_rng(seed).multivariate_normal(mean, np.diag(.1 * mean), size=n)
    patient.states[:, columns] = torch.as_tensor(initial, dtype=torch.float32, device="cuda")
    readings = [patient.observation()]
    action = {"insulin": torch.full((n, 1), basal(name), device="cuda"),
              "CHO": torch.zeros((n, 1), device="cuda")}
    for minute in range(60):
        patient.step(action)
        if (minute + 1) % 5 == 0:
            readings.append(patient.observation())
    return torch.cat([patient.states, patient._rk4_compensation, *readings], 1)


def history(initial, noise):
    # Four held one-minute readings and the new fifth-minute measurement.
    values = (initial[:, 26:39] + noise).clamp(39, 600)
    return (4 * values[:, :12] + values[:, 1:]) / 5, values[:, 12:13]


def validation_inputs(name, seeds):
    """First 500 eligible calibrated starts, disjoint from all training draws."""
    n = 32768
    needed = STARTS
    starts, errors = [], []
    for attempt in range(128):
        offset = attempt * 2000000
        initial = calibrate(name, n, seeds["validation_initial"] + offset)
        seed = seeds["validation_sensor"] + offset
        last = history(initial, sensor_noise(n, seed, 13))[0][:, -1]
        keep = torch.where((last >= 110) & (last <= 130))[0][:needed]
        if len(keep):
            starts.append(initial[keep])
            errors.append(sensor_noise(n, seed, 301, keep))
            needed -= len(keep)
        if not needed:
            break
    if needed:
        raise RuntimeError(f"Insufficient validation starts for {name}")
    menu = torch.tensor([480, 780, 1200, 40, 80, 60], device="cuda", dtype=torch.int32)
    return dict(warm=torch.cat(starts)[:, None, :], noise=torch.cat(errors),
                meals=menu.reshape(1, 1, 6).repeat(STARTS, 1, 1))


def inputs(row):
    """Use fixed stream shapes even for a short timing probe."""
    name, n, seeds = row.patients[0], row.n_envs, streams(row)
    episodes = 16384 // n
    train = dict(warm=calibrate(name, n * episodes, seeds["initial"]).reshape(n, episodes, 39),
                 noise=sensor_noise(n, seeds["sensor"], row.horizon * UPDATES + 13 * episodes + 1),
                 meals=torch.from_numpy(meals(seeds["meals"], n)).cuda())
    return train, validation_inputs(name, seeds)


def stack(banks):
    return {key: torch.cat([b[key] for b in banks]) for key in banks[0]}
