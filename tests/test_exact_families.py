"""Tests for families 2, 3 and 4 of H1 and for item M1 (request R-008).

Each score is checked against automatic differentiation of its log density.
Family 2 has no closed form, so it is also checked against two independent
numerical routes: a quadrature rule in 2 dimensions, and a different
random estimator (Gaussian integration by parts) in 8 dimensions.
"""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from interlude.data.mixtures import GaussianMixture
from interlude.exact.densities import (
    log_density_led_kde,
    log_density_mixture,
    log_density_smoothed,
    log_density_tempered,
)
from interlude.exact.families import (
    copying_level_for_blur,
    score_copying_smoothed,
    score_fitted_mixture,
    score_tempered,
    smoothing_draws,
)
from interlude.exact.fitting import FittedMixture, fit_mixture, kmeans, mixture_sizes
from interlude.exact.scores import score_copying, score_smoothed, score_true
from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for

DIMENSIONS = [2, 8]
TIMES = [0.05, 0.5, 2.0]
TOLERANCE = 1e-8


def random_points(d: int, m: int, seed: int) -> torch.Tensor:
    g = generator_for(seed, "test-points")
    return 2.5 * torch.randn(m, d, generator=g, dtype=torch.float64)


def levels(t: float) -> tuple[float, float]:
    schedule = VPSchedule()
    return schedule.a(t), schedule.s(t)


def gradient_of(log_density, x: torch.Tensor) -> torch.Tensor:
    """Gradient of sum_j log_density(x_j) with respect to x, by autodiff."""
    x = x.clone().requires_grad_(True)
    log_density(x).sum().backward()
    assert x.grad is not None
    return x.grad


def assert_close(actual: torch.Tensor, expected: torch.Tensor, tolerance: float = TOLERANCE):
    scale = 1.0 + expected.abs().max().item()
    assert (actual - expected).abs().max().item() <= tolerance * scale


# Family 2: the copying score averaged over nearby positions


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("h", [0.1, 0.7])
def test_family2_matches_autodiff_of_its_log_density(d: int, t: float, h: float) -> None:
    """For fixed draws, the averaged score is the gradient of the averaged log density."""
    a, s = levels(t)
    train = random_points(d, m=40, seed=71)
    x = random_points(d, m=60, seed=72)
    draws = smoothing_draws(16, d, seed=73)
    expected = gradient_of(lambda z: log_density_led_kde(z, train, a, s, h, draws), x)
    assert_close(score_copying_smoothed(x, train, a, s, h, draws), expected)


@settings(max_examples=30, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    d=st.sampled_from(DIMENSIONS),
    t=st.floats(min_value=0.02, max_value=3.0),
)
def test_family2_at_width_zero_is_the_copying_score(seed: int, d: int, t: float) -> None:
    a, s = levels(t)
    train = random_points(d, m=25, seed=seed)
    x = random_points(d, m=40, seed=seed + 1)
    draws = smoothing_draws(8, d, seed=seed + 2)
    assert_close(score_copying_smoothed(x, train, a, s, 0.0, draws), score_copying(x, train, a, s))


def per_draw_scores(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, h: float, draws: torch.Tensor
) -> torch.Tensor:
    """copy(x_j + a h u_k) for every draw k and point j, shape (D, m, d), in one call."""
    count, (m, d) = draws.shape[0], x.shape
    shifted = (x[None, :, :] + a * h * draws[:, None, :]).reshape(count * m, d)
    return score_copying(shifted, train, a, s).reshape(count, m, d)


def test_family2_draw_average_agrees_with_quadrature_in_2d() -> None:
    """Route 2 in d = 2: Gauss-Hermite quadrature of E_u[copy(x + a h u)].

    The quadrature rule is deterministic and very accurate for a smooth
    integrand; the random average must agree with it within 5 standard errors.
    """
    d, h = 2, 0.4
    a, s = levels(0.3)
    train = random_points(d, m=30, seed=81)
    x = random_points(d, m=20, seed=82)

    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    weights = weights / weights.sum()
    grid = torch.tensor(np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2))
    grid_weights = torch.tensor(np.outer(weights, weights).reshape(-1))
    quadrature = (grid_weights[:, None, None] * per_draw_scores(x, train, a, s, h, grid)).sum(0)

    draws = smoothing_draws(8192, d, seed=83)
    average = score_copying_smoothed(x, train, a, s, h, draws)
    values = per_draw_scores(x, train, a, s, h, draws)
    pairs = 0.5 * (values[:4096] + values[4096:])
    standard_error = pairs.std(0) / pairs.shape[0] ** 0.5
    assert ((average - quadrature).abs() <= 5.0 * standard_error + 1e-12).all()
    # The check has power: the unsmoothed copying score fails it at most coordinates.
    missed = (score_copying(x, train, a, s) - quadrature).abs() > 5.0 * standard_error
    assert missed.double().mean().item() > 0.9


def test_family2_draw_average_agrees_with_integration_by_parts_in_8d() -> None:
    """Route 2 in d = 8: a different estimator, from the log density alone.

    Gaussian integration by parts (derived here; Stein's identity): for
    u ~ N(0, I) and sigma > 0, E[grad f(x + sigma u)] = E[f(x + sigma u) u] / sigma.
    With f = log p_copy and sigma = a h, and in +/- pairs,
    E[(f(x + sigma u) - f(x - sigma u)) u] / (2 sigma) is family 2 without ever
    using the score formula. Independent draws; agreement within 5 standard
    errors of the difference.
    """
    d, h = 8, 1.0
    a, s = levels(0.4)
    train = random_points(d, m=30, seed=91)
    x = random_points(d, m=6, seed=92)
    sigma = a * h

    draws = smoothing_draws(4096, d, seed=93)
    values = per_draw_scores(x, train, a, s, h, draws)
    pairs = 0.5 * (values[:2048] + values[2048:])
    average = pairs.mean(0)
    error_average = pairs.std(0) / pairs.shape[0] ** 0.5

    count, block, m = 160_000, 40_000, x.shape[0]
    half = smoothing_draws(2 * count, d, seed=94)[:count]
    pieces = []
    for start in range(0, count, block):
        u = half[start : start + block]

        def log_p(points: torch.Tensor, rows: int = u.shape[0]) -> torch.Tensor:
            flat = points.reshape(-1, d)
            return log_density_smoothed(flat, train, a, s, h=0.0).reshape(rows, m)

        difference = log_p(x[None] + sigma * u[:, None, :]) - log_p(x[None] - sigma * u[:, None, :])
        pieces.append(difference[:, :, None] * u[:, None, :] / (2.0 * sigma))
    stein = torch.cat(pieces)
    error_stein = stein.std(0) / count**0.5

    combined = (error_average**2 + error_stein**2).sqrt()
    assert ((average - stein.mean(0)).abs() <= 5.0 * combined).all()
    # The check has power: the unsmoothed copying score fails it at most coordinates.
    missed = (score_copying(x, train, a, s) - stein.mean(0)).abs() > 5.0 * combined
    assert missed.double().mean().item() > 0.5


def ve_copying_score(y: torch.Tensor, train: torch.Tensor, sigma: float, temperature: float):
    """The papers' VE form, written from their formulas, not from ours.

    Zhou, Zhang, Wright, section 3.1-3.2: score = -sum_j w_j (y - x_j) / sigma^2 with
    w_j = softmax_j(f_j / T), f_j = -(d - 2) ln sigma - |y - x_j|^2 / (2 sigma^2).
    T = 1 is Gabriel et al.'s s_t^N (eq. 5) with t = sigma^2.
    """
    d = y.shape[1]
    f = -(d - 2) * np.log(sigma) - (y[:, None, :] - train[None]).pow(2).sum(-1) / (2 * sigma**2)
    w = torch.softmax(f / temperature, dim=1)
    return -(y - w @ train) / sigma**2


@pytest.mark.parametrize("d", DIMENSIONS)
def test_family2_vp_form_is_the_papers_ve_form_after_the_change_of_variables(d: int) -> None:
    """score_VP(x) = (1/a) E_u[score_VE(x/a + h u)] with sigma = s/a (derived in families.py)."""
    a, s = levels(0.4)
    h = 0.5
    train = random_points(d, m=30, seed=95)
    x = random_points(d, m=40, seed=96)
    draws = smoothing_draws(32, d, seed=97)
    ve = torch.stack([ve_copying_score(x / a + h * u, train, s / a, 1.0) for u in draws])
    assert_close(score_copying_smoothed(x, train, a, s, h, draws), ve.mean(0) / a)


def test_family2_draws_are_seeded_and_paired() -> None:
    draws = smoothing_draws(6, 3, seed=5)
    assert torch.equal(draws, smoothing_draws(6, 3, seed=5))
    assert torch.equal(draws[:3], -draws[3:])
    assert not torch.equal(draws, smoothing_draws(6, 3, seed=6))
    with pytest.raises(ValueError):
        smoothing_draws(5, 3, seed=5)


# Family 3: tempered weights


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("temperature", [0.5, 1.0, 3.0])
def test_family3_matches_autodiff_of_its_log_density(d: int, t: float, temperature: float):
    a, s = levels(t)
    train = random_points(d, m=40, seed=101)
    x = random_points(d, m=100, seed=102)
    expected = gradient_of(lambda z: log_density_tempered(z, train, a, s, temperature), x)
    assert_close(score_tempered(x, train, a, s, temperature), expected)


@settings(max_examples=30, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    d=st.sampled_from(DIMENSIONS),
    t=st.floats(min_value=0.02, max_value=3.0),
)
def test_family3_at_temperature_one_is_the_copying_score(seed: int, d: int, t: float) -> None:
    a, s = levels(t)
    train = random_points(d, m=25, seed=seed)
    x = random_points(d, m=40, seed=seed + 1)
    assert_close(score_tempered(x, train, a, s, 1.0), score_copying(x, train, a, s))


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("temperature", [1.5, 4.0])
def test_family3_is_temperature_times_a_blur(d: int, temperature: float) -> None:
    """Derived in score_tempered: T times family 1 at a^2 h^2 + s^2 = T s^2."""
    a, s = levels(0.5)
    train = random_points(d, m=30, seed=111)
    x = random_points(d, m=50, seed=112)
    h = (temperature - 1.0) ** 0.5 * s / a
    expected = temperature * score_smoothed(x, train, a, s, h)
    assert_close(score_tempered(x, train, a, s, temperature), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("temperature", [0.5, 3.0])
def test_family3_vp_form_is_the_papers_ve_form_after_the_change_of_variables(
    d: int, temperature: float
) -> None:
    """score_VP(x) = (1/a) score_VE(x/a) with sigma = s/a, ln sigma term kept in the VE form."""
    a, s = levels(0.4)
    train = random_points(d, m=30, seed=113)
    x = random_points(d, m=40, seed=114)
    expected = ve_copying_score(x / a, train, s / a, temperature) / a
    assert_close(score_tempered(x, train, a, s, temperature), expected)


def test_family3_rejects_a_non_positive_temperature() -> None:
    train = torch.zeros(3, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        score_tempered(torch.zeros(2, 2, dtype=torch.float64), train, 0.9, 0.4, 0.0)


# Family 4: fitted mixture


def blobs(d: int, per_blob: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Three tight, far-apart blobs, so k-means with K = 3 must find them."""
    g = generator_for(seed, "test-blobs")
    centres = 10.0 * torch.eye(3, d, dtype=torch.float64)
    labels = torch.arange(3).repeat_interleave(per_blob)
    noise = 0.3 * torch.randn(3 * per_blob, d, generator=g, dtype=torch.float64)
    return centres[labels] + noise, labels


def test_kmeans_finds_well_separated_blobs() -> None:
    points, truth = blobs(4, per_blob=20, seed=121)
    _, labels, _ = kmeans(points, 3, generator_for(0, "test-kmeans"))
    # Same partition, whatever numbers the clusters get.
    for group in range(3):
        assert labels[truth == group].unique().numel() == 1
    assert labels.unique().numel() == 3


def test_fit_with_one_component_is_the_sample_mean_and_covariance() -> None:
    train = random_points(5, m=50, seed=131)
    fitted = fit_mixture(train, 1, seed=0)
    assert_close(fitted.weights, torch.ones(1, dtype=torch.float64))
    assert_close(fitted.means[0], train.mean(0))
    assert_close(fitted.covariances[0], torch.cov(train.T, correction=0))


def test_fit_is_fixed_by_the_seed_and_weights_are_cluster_shares() -> None:
    train = random_points(3, m=64, seed=141)
    first, again = fit_mixture(train, 4, seed=7), fit_mixture(train, 4, seed=7)
    assert torch.equal(first.labels, again.labels)
    counts = torch.bincount(first.labels, minlength=4).to(torch.float64)
    assert_close(first.weights, counts / 64)
    assert (counts > 0).all()


def test_fit_with_one_component_per_point_is_the_training_set() -> None:
    train = random_points(3, m=32, seed=151)
    fitted = fit_mixture(train, 32, seed=3)
    order = torch.argsort(fitted.labels)
    assert torch.bincount(fitted.labels, minlength=32).eq(1).all()
    assert_close(fitted.means[fitted.labels[order]], train[order])
    assert fitted.covariances.abs().max().item() == 0.0


def test_mixture_sizes_double_then_end_at_n() -> None:
    assert mixture_sizes(1) == [1]
    assert mixture_sizes(5) == [1, 2, 4, 5]
    assert mixture_sizes(8) == [1, 2, 4, 8]


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("k", [1, 2, 4, 40])
def test_family4_matches_autodiff_of_its_log_density(d: int, t: float, k: int) -> None:
    """K = 40 = n has zero covariances; smaller K have some singular ones in d = 8."""
    a, s = levels(t)
    train = random_points(d, m=40, seed=161)
    fitted = fit_mixture(train, k, seed=0)
    x = random_points(d, m=150, seed=162)
    expected = gradient_of(
        lambda z: log_density_mixture(z, fitted.weights, fitted.means, fitted.covariances, a, s),
        x,
    )
    assert_close(score_fitted_mixture(x, fitted, a, s), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_family4_agrees_with_the_true_score_code_on_a_full_rank_mixture(d: int) -> None:
    """The same formula as score_true, written independently, must agree with it."""
    a, s = levels(0.3)
    g = generator_for(171, "test-mixture")
    factors = torch.randn(3, d, d, generator=g, dtype=torch.float64)
    mixture = GaussianMixture(
        weights=torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64),
        means=2.0 * torch.randn(3, d, generator=g, dtype=torch.float64),
        covariances=factors @ factors.transpose(-1, -2) / d
        + 0.3 * torch.eye(d, dtype=torch.float64),
    )
    fitted = FittedMixture(
        weights=mixture.weights,
        means=mixture.means,
        covariances=mixture.covariances,
        labels=torch.empty(0, dtype=torch.long),
        iterations=0,
    )
    x = random_points(d, m=300, seed=172)
    assert_close(score_fitted_mixture(x, fitted, a, s), score_true(x, mixture, a, s))


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", [0.01, *TIMES])
def test_family4_with_one_component_per_point_is_the_copying_score(d: int, t: float) -> None:
    a, s = levels(t)
    train = random_points(d, m=40, seed=181)
    fitted = fit_mixture(train, 40, seed=1)
    x = random_points(d, m=300, seed=182)
    assert_close(score_fitted_mixture(x, fitted, a, s), score_copying(x, train, a, s))


def test_family4_scores_points_in_blocks_the_same_as_all_at_once() -> None:
    a, s = levels(0.5)
    train = random_points(3, m=40, seed=191)
    fitted = fit_mixture(train, 8, seed=0)
    x = random_points(3, m=300, seed=192)
    whole = score_fitted_mixture(x, fitted, a, s)
    assert_close(score_fitted_mixture(x[:100], fitted, a, s), whole[:100])
    assert_close(score_fitted_mixture(x[250:], fitted, a, s), whole[250:])


def test_new_scores_stay_finite_at_very_low_noise() -> None:
    a, s = levels(1e-4)
    train = random_points(8, m=30, seed=201)
    x = random_points(8, m=20, seed=202)
    draws = smoothing_draws(4, 8, seed=203)
    for value in (
        score_copying_smoothed(x, train, a, s, 0.01, draws),
        score_tempered(x, train, a, s, 0.5),
        score_fitted_mixture(x, fit_mixture(train, 4, seed=0), a, s),
    ):
        assert torch.isfinite(value).all()


# Item M1: the blurred training set is the copying score at a higher noise level


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", [0.01, *TIMES])
@pytest.mark.parametrize("h", [0.05, 0.3, 1.5])
def test_m1_blur_equals_rescaled_copying_at_a_higher_noise_level(d: int, t: float, h: float):
    """score_smoothed(x; a, s, h) = c score_copying(c x; a', s'), to 1e-10 (R-008)."""
    a, s = levels(t)
    a_prime, s_prime, c = copying_level_for_blur(a, s, h)
    assert abs(a_prime**2 + s_prime**2 - 1.0) < 1e-15
    assert a_prime < a and s_prime > s
    train = random_points(d, m=50, seed=211)
    x = random_points(d, m=200, seed=212)
    blurred = score_smoothed(x, train, a, s, h)
    relabelled = c * score_copying(c * x, train, a_prime, s_prime)
    assert_close(relabelled, blurred, tolerance=1e-10)


def test_m1_level_at_width_zero_is_the_same_level() -> None:
    a, s = levels(0.7)
    a_prime, s_prime, c = copying_level_for_blur(a, s, 0.0)
    assert abs(a_prime - a) < 1e-15 and abs(s_prime - s) < 1e-15 and abs(c - 1.0) < 1e-14


def test_time_families_command(capsys: pytest.CaptureFixture[str]) -> None:
    from interlude import cli

    args = ["time-families", "--sizes", "16", "--points", "8", "--dimension", "2"]
    assert cli.main([*args, "--draws", "4", "--ks", "2", "--repeats", "1"]) == 0
    printed = capsys.readouterr().out
    assert "2 position average" in printed and "4 mixture K = 16, score" in printed
