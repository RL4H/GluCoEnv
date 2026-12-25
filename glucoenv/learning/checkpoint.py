"""Atomic full-run checkpoints for trusted experiment artifacts.

Payloads contain tensors and primitives, never agent/environment objects or
compiled callables. SHA256 detects corruption, not malicious authorship: load
only artifacts from trusted runs. CUDA continuation is implemented but awaits
validation on the target GPU; CPU tests establish CPU continuation only.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .environment_state import capture_environment, restore_environment

SCHEMA_VERSION = 1


def capture_rng():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": numpy_state[0], "keys": torch.tensor(numpy_state[1].astype(np.int64)),
                  "position": int(numpy_state[2]), "has_gaussian": int(numpy_state[3]),
                  "cached_gaussian": float(numpy_state[4])},
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def _numpy_rng(state):
    keys = state["keys"]
    if not isinstance(keys, torch.Tensor) or keys.dtype != torch.int64 or tuple(keys.shape) != (624,):
        raise ValueError("Invalid NumPy MT19937 checkpoint keys")
    values = keys.cpu().numpy()
    if (values < 0).any() or (values > 2**32 - 1).any():
        raise ValueError("Invalid NumPy RNG key range")
    return (state["algorithm"], values.astype(np.uint32), state["position"],
            state["has_gaussian"], state["cached_gaussian"])


def _validate_rng(state):
    # Scratch RNGs validate without advancing the live streams.
    random.Random().setstate(state["python"])
    np.random.RandomState().set_state(_numpy_rng(state["numpy"]))
    torch.Generator(device="cpu").set_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if not isinstance(cuda_states, list) or not all(isinstance(x, torch.Tensor) and x.dtype == torch.uint8 for x in cuda_states):
        raise ValueError("Invalid CUDA RNG checkpoint states")
    if cuda_states and (not torch.cuda.is_available() or len(cuda_states) != torch.cuda.device_count()):
        raise ValueError("Full resume requires the checkpoint's CUDA RNG device count; cross-backend transfer is not exact resume")
    for index, saved in enumerate(cuda_states):
        torch.Generator(device=f"cuda:{index}").set_state(saved.cpu())


def restore_rng(state):
    _validate_rng(state)
    random.setstate(state["python"])
    np.random.set_state(_numpy_rng(state["numpy"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def _tree(value, *, device="cpu", clone=True):
    """Normalize a state tree to the deliberately restricted payload schema."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=clone)
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Checkpoint primitive floats must be finite")
        return value
    if isinstance(value, dict):
        if not all(type(key) in (int, str) for key in value):
            raise TypeError("Checkpoint mapping keys must be primitive strings or integers")
        return {key: _tree(item, device=device, clone=clone) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        values = [_tree(item, device=device, clone=clone) for item in value]
        return tuple(values) if isinstance(value, tuple) else values
    raise TypeError(f"Checkpoint payload cannot contain {type(value).__module__}.{type(value).__qualname__}")


def _metadata(value):
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError("Configuration and source identity must be primitive dictionaries with string keys")
    # Tensor or custom-object metadata is deliberately rejected by json.dumps.
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_payload(path, manifest, *, mmap=False):
    # Keep one file descriptor through hashing and loading: an atomic replace
    # between the two operations cannot substitute a different payload.
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if os.fstat(stream.fileno()).st_size != manifest.get("size_bytes") or digest.hexdigest() != manifest.get("sha256"):
            raise ValueError("Checkpoint payload integrity verification failed")
        stream.seek(0)
        if mmap:
            # torch.load's mmap API requires a filename. On Linux this fd path
            # refers to the same verified inode even if the public name is
            # concurrently replaced. Returned mappings outlive this descriptor.
            descriptor_path = Path("/proc/self/fd") / str(stream.fileno())
            if not descriptor_path.exists():
                raise NotImplementedError("Verified mmap checkpoint reads require Linux /proc/self/fd; use mmap=False")
            return torch.load(str(descriptor_path), map_location="cpu", weights_only=True, mmap=True)
        return torch.load(stream, map_location="cpu", weights_only=True)


def _type_name(value):
    return type(value).__module__ + "." + type(value).__qualname__


def _agent_state(agent):
    if not callable(getattr(agent, "checkpoint_state", None)) or not callable(getattr(agent, "load_checkpoint_state", None)):
        raise TypeError("Agents must implement checkpoint_state/load_checkpoint_state including every optimizer and algorithm counter")
    return agent.checkpoint_state()


def _agent_config(agent):
    config = getattr(agent, "config", None)
    if config is None:
        return None
    config = _metadata(config)
    config.pop("device", None)  # Model state loaders own physical placement.
    return config


def _replay_config(replay):
    if replay is None:
        return None
    result = {key: list(getattr(replay, key)) if key == "obs_shape" else getattr(replay, key)
              for key in ("capacity", "obs_shape") if hasattr(replay, key)}
    if hasattr(replay, "device"):
        result["device_family"] = torch.device(replay.device).type
    return result


def _replay_state(replay):
    if replay is None:
        return None
    if not callable(getattr(replay, "state_dict", None)) or not callable(getattr(replay, "load_state_dict", None)):
        raise TypeError("Replay buffers must implement state_dict/load_state_dict including their sampling RNG")
    # The synchronous writer immediately copies these views to CPU in _tree.
    # A separate clone of a full replay ring can exhaust device memory.
    if callable(getattr(replay, "checkpoint_views", None)):
        return replay.checkpoint_views()
    return replay.state_dict()


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(temp, destination, replace):
    if replace:
        os.replace(temp, destination)
    else:
        # Atomic no-clobber publication, including a concurrent writer race.
        os.link(temp, destination)
        os.unlink(temp)


def save_checkpoint(path, *, agent, env, runner_state, replay=None, config, source_identity,
                    budget_state, replace=False):
    """Save full continuation state at a caller-defined safe rollout boundary.

    runner_state owns observations, UTD credit, rollout boundary, counters and
    statuses. budget_state owns the already-charged external ledger snapshot;
    checkpoint I/O does not reset or reinterpret wall/cost limits.
    """
    path = Path(path)
    manifest_path = path.with_name(path.name + ".manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and (path.exists() or manifest_path.exists()):
        raise FileExistsError("Checkpoint paths are immutable; choose a new step-specific filename")
    if not isinstance(runner_state, dict) or not isinstance(budget_state, dict):
        raise TypeError("Runner and budget states must be primitive/tensor dictionaries")
    config, source_identity = _metadata(config), _metadata(source_identity)
    payload = _tree({
        "schema_version": SCHEMA_VERSION,
        "metadata": {"created_utc": datetime.now(timezone.utc).isoformat(), "torch_version": str(torch.__version__),
                     "agent_type": _type_name(agent), "agent_config": _agent_config(agent),
                     "replay_type": None if replay is None else _type_name(replay), "replay_config": _replay_config(replay)},
        "config": config, "source_identity": source_identity,
        "agent": _agent_state(agent), "replay": _replay_state(replay),
        "environment": capture_environment(env), "rng": capture_rng(),
        "runner_state": runner_state, "budget_state": budget_state,
    })
    temporary_payload = temporary_manifest = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".pt", delete=False) as stream:
            temporary_payload = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        manifest = {
            "schema_version": SCHEMA_VERSION, "checkpoint_file": path.name,
            "sha256": _file_hash(temporary_payload), "size_bytes": temporary_payload.stat().st_size,
            "config_sha256": _json_hash(config), "source_sha256": _json_hash(source_identity),
            **payload["metadata"],
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".json", mode="w", delete=False) as stream:
            temporary_manifest = Path(stream.name)
            json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _publish(temporary_payload, path, replace)
        _publish(temporary_manifest, manifest_path, replace)
        _fsync_directory(path.parent)
        return {**manifest, "path": str(path), "manifest_path": str(manifest_path)}
    except Exception:
        # A partially published pair is never accepted by load_checkpoint.
        # Keep an orphan data file after a crash/failure for diagnosis rather
        # than risking deletion of another process's immutable checkpoint.
        raise
    finally:
        for temporary in (temporary_payload, temporary_manifest):
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def read_checkpoint(path, *, expected_config=None, expected_source=None, mmap=False):
    """Verify and read trusted checkpoint data without restoring live state.

    This is suitable for CPU policy evaluation/export from GPU checkpoints: no
    environment, CUDA RNG, optimizer or replay object is constructed or mutated.
    It does not establish full-resume compatibility. Optional Linux mmap avoids
    eagerly allocating replay storage; integrity verification still reads every
    payload byte. Loading always uses weights_only=True and map_location='cpu'.
    """
    path = Path(path)
    manifest_path = path.with_name(path.name + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != SCHEMA_VERSION or manifest.get("checkpoint_file") != path.name:
        raise ValueError("Checkpoint manifest schema or filename mismatch")
    if expected_config is not None and _json_hash(_metadata(expected_config)) != manifest["config_sha256"]:
        raise ValueError("Checkpoint immutable configuration mismatch")
    if expected_source is not None and _json_hash(_metadata(expected_source)) != manifest["source_sha256"]:
        raise ValueError("Checkpoint source identity mismatch")
    payload = _verified_payload(path, manifest, mmap=mmap)
    _tree(payload, clone=False)  # Reject unsupported object types even in a trusted artifact.
    fields = {"schema_version", "metadata", "config", "source_identity", "agent", "replay",
              "environment", "rng", "runner_state", "budget_state"}
    if not isinstance(payload, dict) or set(payload) != fields or type(payload.get("schema_version")) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Checkpoint payload schema mismatch")
    for name in ("agent", "environment", "rng", "runner_state", "budget_state"):
        if not isinstance(payload[name], dict):
            raise ValueError(f"Invalid checkpoint {name} state schema")
    if payload["replay"] is not None and not isinstance(payload["replay"], dict):
        raise ValueError("Invalid checkpoint replay state schema")
    if _json_hash(_metadata(payload["config"])) != manifest["config_sha256"] or _json_hash(_metadata(payload["source_identity"])) != manifest["source_sha256"]:
        raise ValueError("Checkpoint payload/manifest metadata mismatch")
    metadata = _metadata(payload["metadata"])
    required_metadata = {"created_utc", "torch_version", "agent_type", "agent_config", "replay_type", "replay_config"}
    if set(metadata) != required_metadata or any(manifest.get(key) != value for key, value in metadata.items()):
        raise ValueError("Checkpoint payload/manifest metadata mismatch")
    if payload["environment"].get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Checkpoint environment state schema mismatch")
    if set(payload["rng"]) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise ValueError("Checkpoint RNG state schema mismatch")
    return {"payload": payload, "manifest": manifest,
            "compatibility": {"config_checked": expected_config is not None, "source_checked": expected_source is not None,
                              "full_resume_validated": False, "mmap": bool(mmap)}}


def load_checkpoint(path, *, agent, env, replay=None, expected_config=None, expected_source=None):
    """Verify before applying; full resume callers should supply both identities.

    map_location='cpu' avoids allocating serialized device storage. State then
    moves explicitly to the constructed target environment/agent's device.
    Configuration comparisons are exact; keep mutable runtime budgets in the
    separate budget_state ledger rather than in immutable algorithm config.
    """
    verified = read_checkpoint(path, expected_config=expected_config, expected_source=expected_source)
    payload, manifest = verified["payload"], verified["manifest"]
    if payload["metadata"]["agent_type"] != _type_name(agent):
        raise ValueError("Checkpoint algorithm type mismatch")
    if payload["metadata"].get("agent_config") != _agent_config(agent):
        raise ValueError("Checkpoint agent hyperparameters/architecture mismatch")
    if payload["metadata"]["replay_type"] != (None if replay is None else _type_name(replay)):
        raise ValueError("Checkpoint replay type/presence mismatch")
    if payload["metadata"].get("replay_config") != _replay_config(replay):
        raise ValueError("Checkpoint replay capacity/observation shape mismatch")
    if not callable(getattr(agent, "load_checkpoint_state", None)):
        raise TypeError("Agent must implement load_checkpoint_state")
    if replay is not None and not callable(getattr(replay, "load_state_dict", None)):
        raise TypeError("Replay must implement load_state_dict")
    restore_environment(env, payload["environment"], validate_only=True)
    _validate_rng(payload["rng"])
    device = env.env.states.device
    # Module/optimizer loaders place CPU tensors onto their already-constructed
    # parameter devices. Replay loaders likewise own their storage placement;
    # a blanket move would break CPU-owned sampling RNG byte states.
    agent.load_checkpoint_state(payload["agent"])
    if replay is not None:
        replay.load_state_dict(payload["replay"])
    restore_environment(env, payload["environment"])
    restore_rng(payload["rng"])
    return {
        "runner_state": _tree(payload["runner_state"], device=device),
        "budget_state": payload["budget_state"], "config": payload["config"],
        "source_identity": payload["source_identity"], "metadata": payload["metadata"],
        "manifest": manifest,
        "compatibility": {"config_checked": expected_config is not None, "source_checked": expected_source is not None,
                          "cuda_resume_validated": False},
    }
