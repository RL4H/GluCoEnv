"""Batched CGM observations and the original Johnson SU noise process.

The spline grid is fixed for each sensor. Its interpolation operator is built
once on the CPU, then applied to every environment's noise knots on the selected
device. Sampling decisions belong to the simulation clock, not a device tensor.
"""
import math
from functools import lru_cache

import torch
import torch.nn as nn
from torchcubicspline import natural_cubic_spline_coeffs, NaturalCubicSpline


def _sample_minutes(params):
    value = params["sample_time"]
    minutes = float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
    if not math.isfinite(minutes) or minutes <= 0 or minutes > 150:
        raise ValueError("Sensor sample_time must be finite and in (0, 150] minutes")
    return minutes


@lru_cache(maxsize=16)
def _interpolation_operator(sample_minutes):
    """Return a CPU float64 natural-spline operator for the fixed 15-min grid."""
    knots = torch.arange(11, dtype=torch.float64) * 15
    samples = torch.arange(math.floor(150 / sample_minutes) + 1, dtype=torch.float64) * sample_minutes
    # Channels are the eleven independent unit vectors. Interpolating an
    # arbitrary knot vector is linear, so this solves the grid only once.
    basis = torch.eye(11, dtype=torch.float64)
    spline = NaturalCubicSpline(natural_cubic_spline_coeffs(knots, basis))
    return samples, spline.evaluate(samples)[1:].contiguous()


class Sensor(nn.Module):
    def __init__(self, params, n_env, device, seed=None):
        super().__init__()
        self._params = params
        self.n_env = n_env
        self.device = device
        self.sample_time = self._params["sample_time"]
        self.sample_minutes = _sample_minutes(params)
        self.register_buffer("_last_CGM", torch.zeros(n_env, 1, device=device, dtype=torch.float32))
        self.register_buffer("CGM", torch.zeros(n_env, 1, device=device, dtype=torch.float32))
        self.register_buffer("_last_noise", torch.zeros(n_env, 1, device=device, dtype=torch.float64))
        self.reset(seed)

    def measure(self, env, sample=None):
        """Measure at a sample boundary or hold the previous observation.

        Pass a Python ``sample`` boolean from the simulation's host clock to
        avoid a CUDA synchronization. Omitting it preserves the legacy API;
        that compatibility path reads the cohort's device clock.
        """
        if sample is None:
            sample = bool(env.t() % self.sample_time == 0)
        if sample:
            self._last_noise = next(self._noise_generator)
            self.CGM = torch.clamp(env.observation() + self._last_noise,
                                   min=self._params["min"], max=self._params["max"])
            self._last_CGM = self.CGM
        return self._last_CGM

    def min(self):
        return self._params["min"]

    def max(self):
        return self._params["max"]

    def reset(self, seed):
        self.seed = seed
        self._noise_generator = CGMNoise(self._params, self.device, self.n_env, seed=seed)
        self._last_CGM = torch.zeros_like(self._last_CGM)
        self.CGM = torch.zeros_like(self.CGM)
        self._last_noise = torch.zeros_like(self._last_noise)

    def reset_envs(self, mask, initial_bg=None):
        """Replace selected held measurements without advancing noise streams.

        The cohort's noise streams continue across partial resets. A complete
        reset with an explicit seed restarts those streams reproducibly. When
        initial glucose is supplied, reuse the current sensor error at the
        reset-patient state; peers retain both their held values and next draw.
        This defines vectorized autoreset semantics, which the scalar reference
        does not implement. Omit initial glucose to clear the selected holds.
        """
        mask = torch.as_tensor(mask, device=self._last_CGM.device, dtype=torch.bool).reshape(self.n_env, 1)
        if initial_bg is None:
            held = torch.zeros_like(self._last_CGM)
        else:
            initial_bg = torch.as_tensor(initial_bg, device=self._last_CGM.device).reshape(self.n_env, 1)
            held = torch.clamp(initial_bg + self._last_noise,
                               min=self._params["min"], max=self._params["max"])
        self._last_CGM = torch.where(mask, held, self._last_CGM)
        self.CGM = torch.where(mask, held, self.CGM)


def johnson_transform_SU(xi, lam, gamma, delta, x):
    return xi + lam * torch.sinh((x - gamma) / delta)


class noise15_iter(nn.Module):
    def __init__(self, params, device, n_env, seed=None):
        super().__init__()
        self.seed = seed
        self.n_env = n_env
        self.device = device
        self.rand_gen = torch.Generator(device=device)
        self.rand_gen.manual_seed(0 if seed is None else seed)
        self._params = params
        self.e = torch.zeros(n_env, device=device, dtype=torch.float32)
        self.count = 0

    def __iter__(self):
        return self

    def _draw(self):
        return torch.randn(self.n_env, generator=self.rand_gen, device=self.device, dtype=torch.float32)

    def __next__(self):
        draw = self._draw()
        self.e = draw if self.count == 0 else self._params["PACF"] * (self.e + draw)
        self.count += 1
        return johnson_transform_SU(self._params["xi"], self._params["lambda"],
                                    self._params["gamma"], self._params["delta"], self.e)


class CGMNoise(nn.Module):
    PRECOMPUTE = 10
    MDL_SAMPLE_TIME = 15

    def __init__(self, params, device, n_env, seed=None, *, source=None):
        super().__init__()
        self.device = device
        self.n_env = n_env
        self._params = params
        self.seed = seed
        sample_minutes = _sample_minutes(params)
        samples, operator = _interpolation_operator(sample_minutes)
        self.nsample = samples.numel()
        self.register_buffer("t", samples.to(device=device))
        self.register_buffer("_operator", operator.to(device=device))
        self._noise15_gen = noise15_iter(params, device, n_env, seed=seed) if source is None else source
        self._noise_init = next(self._noise15_gen)
        self.count = 0
        self._index = 0
        self.noise = torch.empty(n_env, 0, device=device, dtype=torch.float64)

    def _get_noise_seq(self):
        noise15 = torch.stack([self._noise_init] +
                              [next(self._noise15_gen) for _ in range(self.PRECOMPUTE)], dim=1)
        self._noise_init = noise15[:, -1]
        # Retain float64 interpolation, as in the legacy spline implementation.
        return noise15.to(self._operator.dtype) @ self._operator.T

    def __iter__(self):
        return self

    def __next__(self):
        if self._index == self.noise.shape[1]:
            self.noise = self._get_noise_seq()
            self._index = 0
        value = self.noise[:, self._index:self._index + 1]
        self._index += 1
        self.count += 1
        return value
