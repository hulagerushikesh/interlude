"""Tests for the sampler with fresh noise at every step (R-009, D-030)."""

import math

import pytest
import torch

from interlude.exact.scores import score_copying, score_true
from interlude.measure.copies import copy_share
from interlude.measure.samples import random_directions, sliced_wasserstein
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import time_grid
from interlude.sample.stochastic import backward_step, sample_stochastic
from interlude.seeding import generator_for

from .test_sampler import N_TRAIN, T_END, T_START, copying_score, true_score, two_blobs

SCHEDULE = VPSchedule()


@pytest.mark.parametrize(("t", "u"), [(3.0, 2.5), (0.5, 0.1), (0.01, 0.009)])
def test_backward_step_matches_gaussian_conditioning(t: float, u: float) -> None:
    """The same step from the textbook rule for two joint Gaussians, an independent route.

    Given x_0, (x_u, x_t) is jointly Gaussian with means a_u x_0 and a_t x_0,
    variances s_u^2 and s_t^2 and covariance r s_u^2, so
    E[x_u | x_t] = a_u x_0 + (r s_u^2 / s_t^2)(x_t - a_t x_0) and
    Var[x_u | x_t] = s_u^2 - (r s_u^2)^2 / s_t^2.
    """
    x = torch.tensor([[0.7, -1.3]], dtype=torch.float64)
    clean = torch.tensor([[-0.4, 2.0]], dtype=torch.float64)
    mean, spread = backward_step(x, clean, t, u, SCHEDULE)
    s_t2, s_u2, r = SCHEDULE.s(t) ** 2, SCHEDULE.s(u) ** 2, math.exp(-(t - u))
    expected = SCHEDULE.a(u) * clean + r * s_u2 / s_t2 * (x - SCHEDULE.a(t) * clean)
    assert torch.allclose(mean, expected, rtol=1e-10, atol=1e-12)
    assert spread**2 == pytest.approx(s_u2 - (r * s_u2) ** 2 / s_t2, rel=1e-8)


def test_one_gaussian_variance_converges_to_the_truth() -> None:
    """For data N(0, sigma^2) every step is linear, so the output variance is computable.

    The best guess is k_t x with k_t = a_t sigma^2 / v_t, v_t = a_t^2 sigma^2 + s_t^2.
    Following the variance through the steps needs no random draws. Its
    distance from sigma^2 must shrink about in half when the steps double
    (a first-order method), and the sampler must give the same variance.
    """
    sigma2 = 4.0

    def shrink(t: float) -> float:
        a = SCHEDULE.a(t)
        return a * sigma2 / (a**2 * sigma2 + SCHEDULE.s(t) ** 2)

    def final_variance(steps: int) -> float:
        times = time_grid(T_START, T_END, steps)
        one = torch.ones(1, 1, dtype=torch.float64)
        variance = SCHEDULE.a(T_START) ** 2 * sigma2 + SCHEDULE.s(T_START) ** 2
        for t, u in zip(times, times[1:], strict=False):
            gain, spread = backward_step(one, shrink(t) * one, t, u, SCHEDULE)
            variance = gain.item() ** 2 * variance + spread**2
        return shrink(T_END) ** 2 * variance

    errors = [abs(final_variance(steps) - sigma2) for steps in (300, 600, 1200)]
    assert errors[0] / sigma2 < 0.03
    assert 1.7 < errors[0] / errors[1] < 2.3
    assert 1.7 < errors[1] / errors[2] < 2.3

    g = generator_for(0, "stochastic-one-gaussian")
    m = 100_000
    start = torch.randn(m, 1, generator=g, dtype=torch.float64)
    start *= math.sqrt(SCHEDULE.a(T_START) ** 2 * sigma2 + SCHEDULE.s(T_START) ** 2)

    def score(x: torch.Tensor, t: float) -> torch.Tensor:
        return -x / (SCHEDULE.a(t) ** 2 * sigma2 + SCHEDULE.s(t) ** 2)

    out = sample_stochastic(score, start, time_grid(T_START, T_END, 300), g)
    # Four standard errors of a sample variance: 4 sqrt(2 / m) = 1.8%.
    assert out.var().item() == pytest.approx(final_variance(300), rel=0.018)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_copying_score_returns_training_points(seed: int) -> None:
    train, _ = two_blobs(8).sample(N_TRAIN, generator_for(seed, "sampler-train"))
    g = generator_for(seed, "stochastic-copying")
    start = torch.randn(2000, 8, generator=g, dtype=torch.float64)
    samples = sample_stochastic(copying_score(train), start, time_grid(T_START, T_END, 300), g)
    distances = torch.cdist(samples, train)
    assert distances.min(dim=1).values.max().item() < 1e-5
    assert copy_share(samples, train) == 1.0
    assert distances.argmin(dim=1).unique().numel() == N_TRAIN


def test_true_score_reaches_the_floor_in_most_start_sets() -> None:
    """R-009 (b): with the exact score, W is at or under the D-014 floor in most start sets."""
    m, mixture = 10_000, two_blobs(8)
    directions = random_directions(128, 8, generator_for(0, "sw-directions"))
    reference, _ = mixture.sample(m, generator_for(0, "sw-reference"))
    floor = max(
        sliced_wasserstein(
            mixture.sample(m, generator_for(0, f"sw-floor:{j}"))[0], reference, directions
        )
        for j in range(20)
    )
    under = 0
    for k in range(5):
        g = generator_for(k, "stochastic-true")
        start = torch.randn(m, 8, generator=g, dtype=torch.float64)
        out = sample_stochastic(true_score(mixture), start, time_grid(T_START, T_END, 600), g)
        under += sliced_wasserstein(out, reference, directions) <= floor
    assert under >= 3


def test_same_stream_same_samples_and_bad_grids_are_rejected() -> None:
    mixture = two_blobs(2)
    start = torch.randn(10, 2, generator=generator_for(0, "start"), dtype=torch.float64)
    times = time_grid(T_START, T_END, 20)
    runs = [
        sample_stochastic(true_score(mixture), start, times, generator_for(seed, "z"))
        for seed in (0, 0, 1)
    ]
    assert torch.equal(runs[0], runs[1]) and not torch.equal(runs[0], runs[2])
    for bad in ([1.0], [1.0, 1.0], [1.0, 0.0]):
        with pytest.raises(ValueError):
            sample_stochastic(true_score(mixture), start, bad, generator_for(0, "z"))


def test_exact_scores_used_here_are_the_projects_own() -> None:
    """Guards the helpers imported from test_sampler: they must wrap the tested formulas."""
    mixture = two_blobs(2)
    train, _ = mixture.sample(4, generator_for(0, "few"))
    x = torch.zeros(1, 2, dtype=torch.float64)
    a, s = SCHEDULE.a(0.5), SCHEDULE.s(0.5)
    assert torch.equal(true_score(mixture)(x, 0.5), score_true(x, mixture, a, s))
    assert torch.equal(copying_score(train)(x, 0.5), score_copying(x, train, a, s))
