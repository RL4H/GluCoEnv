"""Checks for the preserved sensor noise process and explicit sampling clock."""
import unittest
from types import SimpleNamespace

import torch
from torchcubicspline import NaturalCubicSpline, natural_cubic_spline_coeffs

from glucoenv.env.sensor import CGMNoise, Sensor, noise15_iter


def parameters(period=5):
    values = dict(PACF=0.7, gamma=-0.5444, **{"lambda": 15.9574},
                  delta=1.6898, xi=-5.47, sample_time=period, min=39, max=600)
    return {key: torch.tensor([value], dtype=torch.float32) for key, value in values.items()}


def legacy_noise(params, n_env, seed):
    """Direct spline evaluation of the original AR/Johnson SU knot sequence."""
    knots = noise15_iter(params, "cpu", n_env, seed=seed)
    last = next(knots)
    period = float(params["sample_time"].item())
    times = torch.arange(int(150 // period) + 1, dtype=torch.float32) * period
    knot_times = torch.arange(11, dtype=torch.float64) * 15
    while True:
        values = torch.stack([last] + [next(knots) for _ in range(10)], dim=1)
        last = values[:, -1]
        values = values[:, None, :, None]
        spline = NaturalCubicSpline(natural_cubic_spline_coeffs(knot_times, values))
        sequence = spline.evaluate(times)[:, 0, 1:, 0]
        for index in range(sequence.shape[1]):
            yield sequence[:, index:index + 1]


class SensorTests(unittest.TestCase):
    def test_seeded_noise_matches_legacy_spline_across_chunks(self):
        # Three supported grids and two batch sizes catch shape errors and
        # continuity errors at refill boundaries; random knot draws are equal.
        for period in (1, 3, 5):
            for n_env in (1, 4):
                for seed in (0, 123):
                    params = parameters(period)
                    actual = CGMNoise(params, "cpu", n_env, seed)
                    expected = legacy_noise(params, n_env, seed)
                    for _ in range(3 * (actual.nsample - 1) + 2):
                        torch.testing.assert_close(next(actual), next(expected), atol=1e-5, rtol=2e-6)
                    self.assertIsInstance(actual.count, int)
                    self.assertIsInstance(actual._noise15_gen.count, int)

    def test_knot_noise_keeps_original_ar_draw_order(self):
        params = parameters()
        generator = torch.Generator().manual_seed(7)
        actual = noise15_iter(params, "cpu", 3, seed=7)
        e = None
        for _ in range(25):
            draw = torch.randn(3, generator=generator, dtype=torch.float32)
            e = draw if e is None else params["PACF"] * (e + draw)
            expected = params["xi"] + params["lambda"] * torch.sinh((e - params["gamma"]) / params["delta"])
            torch.testing.assert_close(next(actual), expected, rtol=0, atol=0)

    def test_explicit_sample_flag_never_reads_device_clock(self):
        sensor = Sensor(parameters(), 2, "cpu", seed=0)
        def forbidden_clock():
            raise AssertionError("Explicit sampling must not inspect the cohort clock")
        env = SimpleNamespace(t=forbidden_clock, observation=lambda: torch.full((2, 1), 150.0))
        self.assertEqual(sensor._noise_generator.count, 0)
        torch.testing.assert_close(sensor.measure(env, sample=False), torch.zeros(2, 1))
        sampled = sensor.measure(env, sample=True)
        self.assertEqual(sensor._noise_generator.count, 1)
        held = sensor.measure(env, sample=False)
        torch.testing.assert_close(sampled, held)
        self.assertEqual(sensor._noise_generator.count, 1)

    def test_reset_replays_seed_and_partial_reset_preserves_peer(self):
        sensor = Sensor(parameters(), 2, "cpu", seed=9)
        env = SimpleNamespace(observation=lambda: torch.full((2, 1), 150.0))
        first = sensor.measure(env, sample=True).clone()
        sensor.reset_envs(torch.tensor([True, False]))
        torch.testing.assert_close(sensor._last_CGM[0], torch.zeros_like(first[0]))
        torch.testing.assert_close(sensor._last_CGM[1], first[1])
        self.assertEqual(sensor._noise_generator.count, 1)
        sensor.reset(seed=9)
        torch.testing.assert_close(sensor.measure(env, sample=True), first, rtol=0, atol=0)

    def test_clipping_and_legacy_clock(self):
        sensor = Sensor(parameters(), 2, "cpu", seed=0)
        env = SimpleNamespace(t=lambda: torch.tensor([5.0]),
                              observation=lambda: torch.tensor([[-1000.0], [1000.0]]))
        torch.testing.assert_close(sensor.measure(env), torch.tensor([[39.0], [600.0]], dtype=torch.float64))

    def test_partial_reset_reuses_noise_and_does_not_change_peer_stream(self):
        params = parameters()
        actual = Sensor(params, 2, "cpu", seed=3)
        control = Sensor(params, 2, "cpu", seed=3)
        env = SimpleNamespace(observation=lambda: torch.full((2, 1), 150.0))
        actual.measure(env, sample=True)
        peer_before = control.measure(env, sample=True)[1].clone()
        old_noise = actual._last_noise.clone()
        actual.reset_envs(torch.tensor([True, False]), initial_bg=torch.tensor([[100.], [300.]]))
        torch.testing.assert_close(actual._last_CGM[0], (100. + old_noise[0]).clamp(39, 600))
        torch.testing.assert_close(actual._last_CGM[1], peer_before)
        torch.testing.assert_close(actual._last_noise, old_noise, rtol=0, atol=0)
        self.assertEqual(actual._noise_generator.count, 1)
        # A reset must not skip the next noise sample for either row.
        torch.testing.assert_close(actual.measure(env, sample=True), control.measure(env, sample=True), rtol=0, atol=0)
        actual.reset_envs(torch.tensor([True, True]), initial_bg=torch.tensor([[-1000.], [1000.]]))
        torch.testing.assert_close(actual._last_CGM, torch.tensor([[39.], [600.]], dtype=torch.float64))

    def test_initial_sample_produces_reference_zero_order_hold_cadence(self):
        for period in (1, 3, 5):
            # Isolate timing from the library-specific stochastic RNG/spline.
            params = parameters(period)
            params["lambda"].zero_()
            params["xi"].zero_()
            sensor = Sensor(params, 1, "cpu", seed=0)
            glucose = torch.tensor([[100.]])
            env = SimpleNamespace(observation=lambda: glucose)
            torch.testing.assert_close(sensor.measure(env, sample=True), torch.tensor([[100.]], dtype=torch.float64))
            windows = []
            for window in range(2):
                total = torch.zeros(1, 1, dtype=torch.float64)
                for minute in range(window * period + 1, (window + 1) * period + 1):
                    glucose.fill_(100. + minute)
                    total += sensor.measure(env, sample=minute % period == 0)
                windows.append(total.item() / period)
            self.assertEqual(windows, [101., 101. + period])

    def test_invalid_sample_period(self):
        for period in (0, -1, 151, float("nan")):
            with self.assertRaises(ValueError):
                CGMNoise(parameters(period), "cpu", 2, seed=0)


if __name__ == "__main__":
    unittest.main()
