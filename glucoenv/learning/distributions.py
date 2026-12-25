"""Stable bounded Normal densities shared by PPO and SAC.

The density is defined in normalized action coordinates. The common physical
insulin transform is a task choice, not an additional SAC entropy coordinate.
"""
import math

import torch
import torch.nn.functional as F


def tanh_normal_log_prob(mean, log_std, raw):
    """Log density of tanh(raw), evaluated without inverting saturated tanh."""
    log_base = -0.5 * (((raw - mean) * torch.exp(-log_std)).square()
                       + 2 * log_std + math.log(2 * math.pi))
    log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
    return (log_base - log_jacobian).sum(dim=-1, keepdim=True)


def sample_tanh_normal(mean, log_std, deterministic=False):
    raw = mean if deterministic else mean + torch.exp(log_std) * torch.randn_like(mean)
    return torch.tanh(raw), tanh_normal_log_prob(mean, log_std, raw), raw
