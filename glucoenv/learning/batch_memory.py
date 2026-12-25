"""Admission checks for a single group of independent fits on one device.

Replay storage is exact for the current 12 x 2 observation contract. Temporary
allocations, CUDA graph pools and framework workspaces are estimates.
"""
from __future__ import annotations

import torch


MIB = 1024 ** 2
GIB = 1024 ** 3
OBSERVATION_FLOATS = 12 * 2
REPLAY_FLOATS = 2 * OBSERVATION_FLOATS + 2
REPLAY_BYTES = REPLAY_FLOATS * 4 + 1  # state, next state, action, reward, bool terminal
DRAW_BLOCK = 64  # bound precomputed random data independently of training duration


def _per_policy(cfg, graphs):
    n, h = cfg.n_envs, cfg.hidden
    # Includes dynamic patient buffers, sensor knots, histories, scenario
    # data and temporary integration tensors, with an allowance per lane.
    environment = n * 32 * 1024
    replay = 0
    if cfg.algorithm == 'ppo-feedforward':
        count = n * cfg.horizon
        parameters = 2 * ((24 + 1) * h + (h + 1) * h + h + 1) + 1
        # Frames, rearranged batches, GAE buffers, permutations and noise.
        workspace = count * (512 + 12 * cfg.epochs) + min(cfg.minibatch_size, count) * (16 * h + 128) * 4
    elif cfg.algorithm in ('sac', 'td3'):
        replay = cfg.replay_capacity * REPLAY_BYTES
        actor = (24 + 1) * h + (h + 1) * h + (h + 1) * (2 if cfg.algorithm == 'sac' else 1)
        critic = 2 * ((25 + 1) * h + (h + 1) * h + h + 1)
        parameters = actor + critic + 1
        workspace = cfg.replay_batch_size * (32 * h + 4 * REPLAY_FLOATS) * 4
        # Action noise, two SAC noise samples, int64 replay indices, staging.
        workspace += DRAW_BLOCK * (8 * n + 24 * cfg.replay_batch_size)
    else:
        raise ValueError('Batch sizing supports ppo-feedforward, sac and td3')
    # Weights, gradient, Adam moments, targets, stacking and update scratch.
    model = 4 * 10 * parameters
    return replay, model, (environment + workspace) * (2 if graphs else 1)


def estimate_batch_memory(rows, *, cuda_graphs=False, free_bytes=None, total_bytes=None):
    """Pure size calculation, also usable for planning on hypothetical GPUs."""
    if not rows:
        raise ValueError('Empty policy batch')
    for cfg in rows:
        cfg.validate()
    sizes = [_per_policy(cfg, cuda_graphs) for cfg in rows]
    replay, model, scratch = (sum(col) for col in zip(*sizes))
    # Validation is sequential. Its peak depends on the largest bank, not K.
    eval_lanes = max(len(c.eval_patients) * len(c.eval_seeds) * len(c.eval_scenarios) for c in rows)
    shared = (256 if cuda_graphs else 128) * MIB + eval_lanes * 32 * 1024
    required = shared + replay + model + scratch
    plan = dict(device=rows[0].device, algorithm=rows[0].algorithm, policies=len(rows),
                lanes=sum(c.n_envs for c in rows), cuda_graphs=cuda_graphs, replay_bytes=replay,
                estimated_model_bytes=model, estimated_workspace_bytes=scratch,
                estimated_shared_bytes=shared, estimated_total_bytes=required,
                free_bytes=free_bytes, total_bytes=total_bytes, fits=None, suggested_max_policies=None)
    if free_bytes is not None:
        # Keep at least 20% of currently free memory and at least 512 MiB
        # for fragmentation, library initialization, and concurrent users.
        budget = max(0, min(free_bytes * 4 // 5, free_bytes - 512 * MIB))
        per_fit = max(sum(row) for row in sizes)
        plan.update(budget_bytes=budget, fits=required <= budget,
                    suggested_max_policies=max(0, (budget - shared) // per_fit))
    return plan


def check_batch_memory(rows, *, cuda_graphs=False, dry_run=False):
    """Consult the requested device before constructing networks or replay."""
    if not rows:
        raise ValueError('Empty policy batch')
    device = torch.device(rows[0].device)
    if any(torch.device(c.device) != device for c in rows):
        raise ValueError('A policy group requires a single device')
    if device.type == 'cpu':
        return estimate_batch_memory(rows, cuda_graphs=cuda_graphs)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'{device} requested but unavailable. No automatic device fallback.')
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f'No visible device {device}')
    # Some supported torch versions require an explicit index for mem_get_info.
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    plan = estimate_batch_memory(rows, cuda_graphs=cuda_graphs, free_bytes=free, total_bytes=total)
    plan['device'] = str(device)
    if not plan['fits']:
        width = plan['suggested_max_policies']
        advice = (f'Try groups of at most {width} policies with the same settings.' if width else
                  'Even one policy exceeds the estimate. Free memory or select a larger GPU.')
        plan['reason'] = (
            f"{device}: {len(rows)} policies need an estimated {plan['estimated_total_bytes']/GIB:.2f} GiB "
            f"including {plan['replay_bytes']/GIB:.2f} GiB of replay. {free/GIB:.2f} GiB free, "
            f"{plan['budget_bytes']/GIB:.2f} GiB usable after headroom. {advice}")
        if not dry_run:
            raise MemoryError(plan['reason'])
    return plan
