"""Small, verified actor exports for evaluation, distinct from full resume."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from .candidates import SAC_VARIANTS
from .checkpoint import capture_rng, read_checkpoint, restore_rng
from .offpolicy import TD3Agent
from .ppo import PPOAgent
from .provenance import continuation_identity, source_identity
from .task import TASK_VERSION, normalized_to_insulin


KIND = 'glucoenv-actor-policy-v1'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class LoadedPolicy:
    agent: object
    config: dict
    metadata: dict

    def __call__(self, observations):
        return normalized_to_insulin(self.agent.act(observations, deterministic=True),
                                     max_insulin=self.config['max_insulin'],
                                     curve=self.config.get('action_curve', 8.))

    @property
    def module(self):
        return self.agent.actor


def _construct(state, device):
    config = dict(state['config'])
    config.pop('device', None)
    algorithm = state['algorithm']
    if algorithm == 'ppo':
        agent = PPOAgent(device=device, **config)
    elif algorithm in SAC_VARIANTS:
        agent = SAC_VARIANTS[algorithm](device=device, **config)
    elif algorithm == 'td3':
        agent = TD3Agent(device=device, **config)
    else:
        raise ValueError('Unsupported policy algorithm')
    agent.actor.load_state_dict(state['actor'], strict=True)
    return agent


def load_policy(path, device='cpu', *, expected_source=None):
    """Load actor weights only; never resume replay, simulator or CUDA RNGs."""
    path = Path(path)
    manifest_path = path.with_name(path.name + '.manifest.json')
    manifest = json.loads(manifest_path.read_text())
    expected = continuation_identity(source_identity()) if expected_source is None else expected_source
    if manifest.get('kind') == KIND:
        if manifest.get('schema_version') != 1 or manifest.get('policy_file') != path.name:
            raise ValueError('Unsupported policy manifest schema or filename')
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            if os.fstat(stream.fileno()).st_size != manifest['size_bytes'] or digest.hexdigest() != manifest['sha256']:
                raise ValueError('Policy integrity verification failed')
            stream.seek(0)
            payload = torch.load(stream, map_location='cpu', weights_only=True)
        if payload.get('kind') != KIND or payload.get('source_identity') != expected:
            raise ValueError('Policy source identity or schema differs')
        if (payload.get('schema_version') != 1 or not isinstance(payload.get('parent_checkpoint_sha256'), str)
                or len(payload['parent_checkpoint_sha256']) != 64
                or payload['parent_checkpoint_sha256'] != manifest.get('parent_checkpoint_sha256')):
            raise ValueError('Policy schema or checkpoint lineage differs from its manifest')
        state, config = payload['agent'], payload['config']
    else:
        payload = read_checkpoint(path, expected_source=expected, mmap=True)['payload']
        state, config = payload['agent'], payload['config']
    if state.get('algorithm') in ('batched-ppo', 'batched-sac', 'batched-td3'):
        raise ValueError('Use the individual actor files exported by batched_train')
    if not {'max_insulin', 'action_curve', 'task_version'} <= config.keys() or config['task_version'] != TASK_VERSION:
        raise ValueError('Policy lacks the supported explicit physical task contract')
    rng = capture_rng()
    try:
        agent = _construct(state, device)
    finally:
        restore_rng(rng)
    metadata = dict(kind='actor-weights-only-evaluation', checkpoint_file=str(path.resolve()),
                    checkpoint_sha256=file_hash(path), original_training_device=config.get('device'),
                    evaluation_device=str(device), full_training_resume=False,
                    source_identity=expected, algorithm=state['algorithm'])
    return LoadedPolicy(agent, config, metadata)


def export_policy(checkpoint, destination, *, expected_source=None):
    """Export a small actor artifact; the original full checkpoint is retained."""
    expected = continuation_identity(source_identity()) if expected_source is None else expected_source
    payload = read_checkpoint(checkpoint, expected_source=expected, mmap=True)['payload']
    state = payload['agent']
    if state.get('algorithm') in ('batched-ppo', 'batched-sac', 'batched-td3'):
        raise ValueError('Use the individual actor files exported by batched_train')
    return _write_policy(state, destination, payload['config'], expected, file_hash(checkpoint))


def _write_policy(state, destination, config, source, parent_digest):
    """Publish a standalone actor, retaining its verified parent checkpoint identity."""
    selected = {key: state[key] for key in ('algorithm', 'config', 'actor')}
    selected['actor'] = {key: value.detach().cpu().clone() for key, value in state['actor'].items()}
    compact = dict(kind=KIND, schema_version=1, agent=selected, config=config,
                   source_identity=source, parent_checkpoint_sha256=parent_digest)
    destination = Path(destination)
    sidecar = destination.with_name(destination.name + '.manifest.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or sidecar.exists():
        raise FileExistsError('Policy exports are immutable; choose a new destination')
    temp_path = manifest_temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            torch.save(compact, stream)
            stream.flush()
            os.fsync(stream.fileno())
        manifest = dict(kind=KIND, schema_version=1, policy_file=destination.name,
                        sha256=file_hash(temp_path), size_bytes=temp_path.stat().st_size,
                        created_at_utc=datetime.now(timezone.utc).isoformat(),
                        parent_checkpoint_sha256=compact['parent_checkpoint_sha256'])
        with tempfile.NamedTemporaryFile(mode='w', dir=destination.parent, delete=False) as stream:
            manifest_temp = Path(stream.name)
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, destination)
        os.link(manifest_temp, sidecar)
        return dict(path=str(destination), manifest_path=str(sidecar), **manifest)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if manifest_temp is not None:
            manifest_temp.unlink(missing_ok=True)
