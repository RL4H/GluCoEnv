import torch
from glucoenv import T1DEnv


def test_targets_and_bounded_meal_window():
    controller = T1DEnv.benchmark_controller(env='adult#001', n_env=2,
        sample_time=torch.tensor([5.]), mode='perfect', device='cpu')
    assert torch.all(controller.target == 140)
    assert torch.all(controller.cf_target == 150)
    zeros = torch.zeros(2, 1)
    for minute in range(0, 500, 5):
        meal = torch.full((2,1), 50.) if minute == 0 else zeros
        action = controller.get_action(torch.full((2,1), 100.), zeros.bool(), meal, zeros+minute)
        assert action.shape == (2,1) and torch.isfinite(action).all()
        assert controller.past_meal_memory.shape == (2,36)
    assert controller.past_meal_memory.sum() == 0


def test_meal_estimation_is_invariant_across_days():
    for mode in ('perfect', 'error_linear', 'error_quadratic'):
        controller = T1DEnv.benchmark_controller(env='adult#001', n_env=2,
            sample_time=torch.tensor([5.]), mode=mode, device='cpu')
        meal = torch.full((2,1), 50.)
        first = controller.carb_calc(meal, torch.full((2,1), 720.)).clone()
        second = controller.carb_calc(meal, torch.full((2,1), 2160.))
        torch.testing.assert_close(first, second)
