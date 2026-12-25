import torch
import pytest
from glucoenv.learning.distributions import sample_tanh_normal, tanh_normal_log_prob
from glucoenv.learning.task import normalize_observation, normalized_to_insulin


def test_density_matches_torch_transformed_distribution():
    mean = torch.tensor([[.2], [-.4]], dtype=torch.float64)
    log_std = torch.tensor([[-.5], [.1]], dtype=torch.float64)
    raw = torch.tensor([[.7], [-1.2]], dtype=torch.float64)
    expected = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mean, log_std.exp()),
        [torch.distributions.TanhTransform(cache_size=1)],
    ).log_prob(raw.tanh()).sum(-1, keepdim=True)
    torch.testing.assert_close(tanh_normal_log_prob(mean, log_std, raw), expected)


def test_saturated_density_and_gradients_remain_finite():
    mean = torch.tensor([[30.], [-30.]], requires_grad=True)
    log_std = torch.zeros_like(mean, requires_grad=True)
    action, log_prob, raw = sample_tanh_normal(mean, log_std)
    assert (action.abs() <= 1).all() and torch.isfinite(log_prob).all()
    (-log_prob.mean()).backward()
    assert torch.isfinite(mean.grad).all() and torch.isfinite(log_std.grad).all()


def test_common_physical_action_endpoints_and_nonmutating_observations():
    values = normalized_to_insulin(torch.tensor([[-1.], [1.]]), .1)
    torch.testing.assert_close(values, torch.tensor([[0.], [.1]]))
    obs = torch.tensor([[[100., .01], [200., .02]]])
    before = obs.clone()
    normalized = normalize_observation(obs)
    assert normalized.shape == obs.shape and normalized.dtype == torch.float32
    torch.testing.assert_close(obs, before)
    with pytest.raises(ValueError):
        normalized_to_insulin(torch.zeros(1,1), max_insulin=-1)
