"""The explicit continuous-infusion research task shared by all learners.

This does not claim equivalence to Simglucose's pump-quantized RL environment.
Actions are U/min, and the upper rate is frozen in each study/checkpoint config.
"""
import math

import torch


TASK_VERSION = 'continuous-infusion-history-v1'


def normalize_observation(obs, cgm_min=40., cgm_max=400., max_insulin=.1):
    if obs.ndim != 3 or obs.shape[-1] != 2:
        raise ValueError('Expected (environment, history, CGM/insulin) observations')
    low = torch.as_tensor(cgm_min, device=obs.device, dtype=torch.float32)
    high = torch.as_tensor(cgm_max, device=obs.device, dtype=torch.float32)
    if not math.isfinite(max_insulin) or max_insulin <= 0:
        raise ValueError('max_insulin must be finite and positive')
    data = obs.to(dtype=torch.float32)
    # History padding below sensor range is a declared initial-state feature.
    glucose = (2 * (data[..., 0:1] - low) / (high - low) - 1).clamp(-1, 1)
    insulin = (2 * data[..., 1:2] / max_insulin - 1).clamp(-1, 1)
    return torch.cat((glucose, insulin), dim=-1)


def normalized_to_insulin(action, max_insulin=.1, curve=8.):
    if not math.isfinite(max_insulin) or max_insulin <= 0:
        raise ValueError('max_insulin must be finite and positive')
    if not math.isfinite(curve) or not 0 < curve <= 20:
        raise ValueError('curve must be finite and in (0, 20]')
    return max_insulin * torch.expm1(curve * (action + 1) / 2) / math.expm1(curve)
