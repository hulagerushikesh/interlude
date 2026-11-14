"""Tests for the three reference scores.

A score is the gradient of a log density. Automatic differentiation can compute
that gradient directly from the log density, without using our hand-written
formula. If the two agree, the formula is right.
"""

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from interlude.data.mixtures import GaussianMixture
from interlude.exact.densities import log_density_smoothed, log_density_true
from interlude.exact.scores import score_copying, score_smoothed, score_true
from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for

DIMENSIONS = [2, 8]
TIMES = [0.05, 0.5, 2.0]
TOLERANCE = 1e-8


def random_mixture(d: int, components: int, seed: int) -> GaussianMixture:
    """A mixture with unequal weights and full (not diagonal) covariances."""
    g = generator_for(seed, "test-mixture")
    raw = torch.rand(components, generator=g, dtype=torch.float64) + 0.2
    weights = raw / raw.sum()
    means = 2.0 * torch.randn(components, d, generator=g, dtype=torch.float64)
    factors = torch.randn(components, d, d, generator=g, dtype=torch.float64)
    covariances = factors @ factors.transpose(-1, -2) / d + 0.3 * torch.eye(d, dtype=torch.float64)
    return GaussianMixture(weights=weights, means=means, covariances=covariances)


def random_points(d: int, m: int, seed: int) -> torch.Tensor:
    g = generator_for(seed, "test-points")
    return 2.5 * torch.randn(m, d, generator=g, dtype=torch.float64)


def gradient_of(log_density, x: torch.Tensor) -> torch.Tensor:
    """Gradient of sum_j log_density(x_j) with respect to x, by autodiff."""
    x = x.clone().requires_grad_(True)
    log_density(x).sum().backward()
    assert x.grad is not None
    return x.grad


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = 1.0 + expected.abs().max().item()
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
def test_true_score_matches_autodiff(d: int, t: float) -> None:
    schedule = VPSchedule()
    a, s = schedule.a(t), schedule.s(t)
    mixture = random_mixture(d, components=3, seed=11)
    x = random_points(d, m=200, seed=12)
    expected = gradient_of(lambda z: log_density_true(z, mixture, a, s), x)
    assert_close(score_true(x, mixture, a, s), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
def test_copying_score_matches_autodiff(d: int, t: float) -> None:
    schedule = VPSchedule()
    a, s = schedule.a(t), schedule.s(t)
    train = random_points(d, m=40, seed=21)
    x = random_points(d, m=200, seed=22)
    expected = gradient_of(lambda z: log_density_smoothed(z, train, a, s, h=0.0), x)
    assert_close(score_copying(x, train, a, s), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("h", [0.1, 0.7])
def test_smoothed_score_matches_autodiff(d: int, t: float, h: float) -> None:
    schedule = VPSchedule()
    a, s = schedule.a(t), schedule.s(t)
    train = random_points(d, m=40, seed=31)
    x = random_points(d, m=200, seed=32)
    expected = gradient_of(lambda z: log_density_smoothed(z, train, a, s, h), x)
    assert_close(score_smoothed(x, train, a, s, h), expected)


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    d=st.sampled_from(DIMENSIONS),
    t=st.floats(min_value=0.02, max_value=3.0),
)
def test_smoothed_score_at_width_zero_is_the_copying_score(seed: int, d: int, t: float) -> None:
    schedule = VPSchedule()
    a, s = schedule.a(t), schedule.s(t)
    train = random_points(d, m=25, seed=seed)
    x = random_points(d, m=50, seed=seed + 1)
    assert_close(score_smoothed(x, train, a, s, h=0.0), score_copying(x, train, a, s))


@pytest.mark.parametrize("d", DIMENSIONS)
def test_true_log_density_matches_an_independent_library_formula(d: int) -> None:
    """Compare our log density with PyTorch's own mixture distribution."""
    schedule = VPSchedule()
    a, s = schedule.a(0.4), schedule.s(0.4)
    mixture = random_mixture(d, components=4, seed=41)
    x = random_points(d, m=100, seed=42)
    noised_covariances = a**2 * mixture.covariances + s**2 * torch.eye(d, dtype=torch.float64)
    reference = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(probs=mixture.weights),
        torch.distributions.MultivariateNormal(a * mixture.means, noised_covariances),
    )
    assert_close(log_density_true(x, mixture, a, s), reference.log_prob(x))


@pytest.mark.parametrize("d", DIMENSIONS)
def test_true_score_of_one_gaussian_is_linear(d: int) -> None:
    """For a single Gaussian the score is -C^{-1} (x - a mu), with no mixing."""
    schedule = VPSchedule()
    a, s = schedule.a(0.3), schedule.s(0.3)
    mixture = random_mixture(d, components=1, seed=51)
    x = random_points(d, m=50, seed=52)
    covariance = a**2 * mixture.covariances[0] + s**2 * torch.eye(d, dtype=torch.float64)
    expected = -torch.linalg.solve(covariance, (x - a * mixture.means[0]).T).T
    assert_close(score_true(x, mixture, a, s), expected)


def test_copying_score_points_at_the_only_training_point() -> None:
    """With one training point x_1 the copying score is (a x_1 - x) / s^2."""
    train = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    x = torch.tensor([[0.5, 0.5], [3.0, -1.0]], dtype=torch.float64)
    a, s = 0.8, 0.6
    assert_close(score_copying(x, train, a, s), (a * train - x) / s**2)


def test_scores_reject_single_precision_input() -> None:
    train = torch.zeros(3, 2, dtype=torch.float32)
    x = torch.zeros(4, 2, dtype=torch.float32)
    with pytest.raises(TypeError):
        score_copying(x, train, 0.9, 0.4)


def test_copying_score_rejects_zero_noise() -> None:
    train = torch.zeros(3, 2, dtype=torch.float64)
    x = torch.zeros(4, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        score_copying(x, train, 1.0, 0.0)


def test_scores_stay_finite_at_very_low_noise() -> None:
    """At tiny noise the mixture weights underflow unless handled with care."""
    schedule = VPSchedule()
    t = 1e-4
    a, s = schedule.a(t), schedule.s(t)
    train = random_points(8, m=30, seed=61)
    x = random_points(8, m=20, seed=62)
    for value in (score_copying(x, train, a, s), score_smoothed(x, train, a, s, h=0.01)):
        assert torch.isfinite(value).all()
    assert math.isfinite(log_density_smoothed(x, train, a, s, h=0.0).sum().item())
