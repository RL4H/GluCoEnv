"""Explicit simulator snapshots; no environment objects or callbacks are pickled."""
from __future__ import annotations

import hashlib
import inspect
import json

import torch

SCHEMA_VERSION = 1
_PATIENT_DYNAMIC = (
    "states", "_rk4_compensation", "planned_meal", "to_eat", "_last_foodtaken",
    "_last_action_ins", "_last_action_CHO", "action_ins", "action_CHO", "is_eating",
    "_last_Qsto", "t0",
)
_ROOT_DYNAMIC = ("t_init", "t0", "counter", "BG_hist", "CGM_hist", "ins_hist", "prev_ma")
_ROOT_TRANSIENT = ("s_CHO", "s_BG", "s_CGM", "s_reward", "s_done")
_SCENARIO_CONSTANTS = ("prob", "time_lb", "time_ub", "time_mu", "time_sigma", "amount_mu", "amount_sigma")
_SCENARIO_DYNAMIC = ("meals", "meal_times", "rand_prob")
_SENSOR_DYNAMIC = ("_last_CGM", "CGM", "_last_noise")


def _cpu(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected a tensor in simulator state")
    return tensor.detach().cpu().clone()


def _fingerprint(tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        value = _cpu(tensor).contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _reward_identity(function):
    if not inspect.isfunction(function) or function.__closure__:
        raise ValueError("Checkpointing requires a stateless module reward function; callback state needs an explicit protocol")
    return function.__module__ + "." + function.__qualname__


def _profile(env):
    patient = env.env
    patient_static = {key: value for key, value in patient.named_buffers() if key not in _PATIENT_DYNAMIC}
    sensor = env.sensor
    noise = sensor._noise_generator
    return {
        "environment_type": type(env).__module__ + "." + type(env).__qualname__,
        "n_env": env.n_env, "patients": list(env.patient_params), "dtype": str(env.dtype),
        "obs_type": env.obs_type, "window": env.window, "sample_minutes": env._sample_minutes,
        "sensor": env.sensor_params, "pump": env.pump_params,
        "reward": _reward_identity(env.reward_fun),
        "thresholds": [env.MIN_GLUCOSE, env.MAX_GLUCOSE, env.MA],
        "solver": {"method": patient.solver, "substeps": patient.substeps,
                   "rtol": patient.rtol, "atol": patient.atol, "compiled": patient.compiled},
        "patient_constants_sha256": _fingerprint(patient_static),
        "initial_times_sha256": _fingerprint({"t_init": env.t_init}),
        "scenario_constants_sha256": _fingerprint({name: getattr(env.scenario, name) for name in _SCENARIO_CONSTANTS}),
        "scenario_meal_type": env.scenario.meal_type,
        "sensor_constants_sha256": _fingerprint(dict(sensor._params.items())),
        "pump_constants_sha256": _fingerprint(dict(env.pump._params.items())),
        "interpolation_sha256": _fingerprint({"t": noise.t, "operator": noise._operator}),
        "scenario_generator_family": env.scenario.rand_gen.device.type,
        "sensor_generator_family": noise._noise15_gen.rand_gen.device.type,
    }


def capture_environment(env):
    """Capture everything needed for the next step, including sensor refill RNG."""
    sensor = env.sensor
    noise = sensor._noise_generator
    ar = noise._noise15_gen
    return {
        "schema_version": SCHEMA_VERSION, "profile": _profile(env),
        "patient": {name: _cpu(getattr(env.env, name)) for name in _PATIENT_DYNAMIC},
        "root": {name: _cpu(getattr(env, name)) for name in _ROOT_DYNAMIC},
        "transient": {name: _cpu(getattr(env, name)) for name in _ROOT_TRANSIENT if hasattr(env, name)},
        "clock": {"elapsed_minutes": env._elapsed_minutes, "reset_count": env._reset_count, "seed": env.seed},
        "scenario": {"tensors": {name: _cpu(getattr(env.scenario, name)) for name in _SCENARIO_DYNAMIC},
                     "seed": env.scenario.seed, "rng": _cpu(env.scenario.rand_gen.get_state())},
        "sensor": {"tensors": {name: _cpu(getattr(sensor, name)) for name in _SENSOR_DYNAMIC}, "seed": sensor.seed,
                   "noise": _cpu(noise.noise), "noise_init": _cpu(noise._noise_init),
                   "noise_index": noise._index, "noise_count": noise.count, "noise_seed": noise.seed,
                   "ar_e": _cpu(ar.e), "ar_count": ar.count, "ar_seed": ar.seed,
                   "rng": _cpu(ar.rand_gen.get_state())},
        "action": {key: _cpu(value) for key, value in env.Action.action.items()},
        "info": {key: _cpu(value) for key, value in env.info.info.items()},
    }


def _validate_tensor(saved, current, name, *, variable_shape=False):
    if not isinstance(saved, torch.Tensor) or saved.dtype != current.dtype:
        raise ValueError(f"Checkpoint dtype mismatch for {name}")
    if not variable_shape and saved.shape != current.shape:
        raise ValueError(f"Checkpoint shape mismatch for {name}")


def restore_environment(env, state, *, validate_only=False):
    """Restore into an already constructed compatible environment.

    Tensor storage is portable; RNG engines are not. CPU/CUDA generator-family
    changes are rejected before mutation. CUDA resume awaits real-GPU testing.
    """
    if state.get("schema_version") != SCHEMA_VERSION or state.get("profile") != _profile(env):
        raise ValueError("Checkpoint environment configuration/constants/RNG-family mismatch")
    patient, scenario, sensor = env.env, env.scenario, env.sensor
    noise, device = sensor._noise_generator, patient.states.device
    ar = noise._noise15_gen
    groups = ((state["patient"], patient, _PATIENT_DYNAMIC),
              (state["root"], env, _ROOT_DYNAMIC),
              (state["scenario"]["tensors"], scenario, _SCENARIO_DYNAMIC))
    for saved, target, names in groups:
        if set(saved) != set(names):
            raise ValueError("Checkpoint simulator tensor fields differ from schema")
        for name in names:
            _validate_tensor(saved[name], getattr(target, name), name)
    if set(state["sensor"]["tensors"]) != set(_SENSOR_DYNAMIC):
        raise ValueError("Checkpoint sensor fields differ from schema")
    for name, tensor in state["sensor"]["tensors"].items():
        # Startup holds can be float32 before the first physical sample; later
        # held measurements are float64. Preserve saved dtype explicitly.
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (env.n_env, 1):
            raise ValueError(f"Invalid sensor hold {name}")
    saved_noise = state["sensor"]["noise"]
    if saved_noise.ndim != 2 or saved_noise.shape[0] != env.n_env or saved_noise.dtype != noise.noise.dtype:
        raise ValueError("Invalid CGM noise chunk")
    index = state["sensor"]["noise_index"]
    if not isinstance(index, int) or not 0 <= index <= saved_noise.shape[1]:
        raise ValueError("Invalid CGM noise position")
    for key in ("noise_count", "ar_count"):
        if not isinstance(state["sensor"][key], int) or state["sensor"][key] < 0:
            raise ValueError("Invalid sensor counter")
    _validate_tensor(state["sensor"]["noise_init"], noise._noise_init, "noise_init")
    _validate_tensor(state["sensor"]["ar_e"], ar.e, "ar_e")
    # Validate generator byte states on scratch generators, not the live RNGs.
    for target, saved in ((scenario.rand_gen, state["scenario"]["rng"]), (ar.rand_gen, state["sensor"]["rng"])):
        torch.Generator(device=target.device).set_state(saved.cpu())
    if set(state["clock"]) != {"elapsed_minutes", "reset_count", "seed"}:
        raise ValueError("Checkpoint environment clock fields differ from schema")
    for key, value in state["clock"].items():
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid environment clock field {key}")
    if set(state["action"]) != {"CHO", "insulin"}:
        raise ValueError("Invalid action dictionary")
    for key, value in state["action"].items():
        if not isinstance(value, torch.Tensor) or value.shape != (env.n_env, 1):
            raise ValueError(f"Invalid saved action {key}")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state["info"].items()):
        raise ValueError("Invalid environment info dictionary")
    if not set(state["transient"]).issubset(_ROOT_TRANSIENT):
        raise ValueError("Unknown simulator transient fields")
    if validate_only:
        return
    for saved, target, names in groups:
        for name in names:
            setattr(target, name, saved[name].to(device=device).clone())
    for name in _ROOT_TRANSIENT:
        if name in state["transient"]:
            setattr(env, name, state["transient"][name].to(device=device).clone())
        elif hasattr(env, name):
            delattr(env, name)
    env._elapsed_minutes = state["clock"]["elapsed_minutes"]
    env._reset_count, env.seed = state["clock"]["reset_count"], state["clock"]["seed"]
    scenario.seed = state["scenario"]["seed"]
    scenario.rand_gen.set_state(state["scenario"]["rng"].cpu())
    for name, value in state["sensor"]["tensors"].items():
        setattr(sensor, name, value.to(device=device).clone())
    sensor.seed = state["sensor"]["seed"]
    noise.noise = saved_noise.to(device=device).clone()
    noise._noise_init = state["sensor"]["noise_init"].to(device=device).clone()
    noise._index, noise.count, noise.seed = index, state["sensor"]["noise_count"], state["sensor"]["noise_seed"]
    ar.e = state["sensor"]["ar_e"].to(device=device).clone()
    ar.count, ar.seed = state["sensor"]["ar_count"], state["sensor"]["ar_seed"]
    ar.rand_gen.set_state(state["sensor"]["rng"].cpu())
    env.Action.action = {key: value.to(device=device).clone() for key, value in state["action"].items()}
    env.info.info = {key: value.to(device=device).clone() for key, value in state["info"].items()}
