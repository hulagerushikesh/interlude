"""Tests for the per-checkpoint measurements of D-018, each on a case whose answer is known."""

import math

import pytest
import torch

from interlude.measure.density import (
    kl_estimate,
    network_score_jacobian,
    sample_with_log_density,
    standard_gaussian_log_density,
)
from interlude.measure.samples import mean_nearest_distance, random_directions, sliced_wasserstein
from interlude.measure.score_errors import score_errors, score_times
from interlude.models.mlp import build_score_net, network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import sample_ode, sample_ode_keeping, time_grid, with_times
from interlude.seeding import generator_for
from interlude.train.loop import log_uniform_draw

SCHEDULE = VPSchedule()


def points(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float64)


def gaussian(m: int, d: int, purpose: str) -> torch.Tensor:
    return torch.randn(m, d, generator=generator_for(0, purpose), dtype=torch.float64)


# Sliced Wasserstein


def test_sliced_wasserstein_by_hand_in_one_dimension() -> None:
    """Sorted lists [0, 1, 2] and [1, 2, 3] differ by 1 everywhere: W2^2 = 1."""
    x, y = points([[0.0], [1.0], [2.0]]), points([[3.0], [1.0], [2.0]])
    assert sliced_wasserstein(x, y, points([[1.0]])) == pytest.approx(1.0, abs=1e-12)


def test_sliced_wasserstein_of_a_reordered_copy_is_zero() -> None:
    x = gaussian(500, 8, "sw-x")
    shuffled = x[torch.randperm(500, generator=generator_for(0, "sw-perm"))]
    directions = random_directions(64, 8, generator_for(0, "sw-dir"))
    assert sliced_wasserstein(x, shuffled, directions) == pytest.approx(0.0, abs=1e-12)


def test_sliced_wasserstein_of_a_shifted_copy() -> None:
    """Shifting every point by c shifts each projection by u.c: SW^2 = mean over u of (u.c)^2."""
    x = gaussian(500, 8, "sw-x")
    c = torch.linspace(-1.0, 2.0, 8, dtype=torch.float64)
    directions = random_directions(512, 8, generator_for(0, "sw-dir"))
    expected = (directions @ c).pow(2).mean().sqrt().item()
    assert sliced_wasserstein(x, x + c, directions) == pytest.approx(expected, rel=1e-10)
    # Averaged over evenly spread directions, (u.c)^2 is |c|^2 / d (checked numerically).
    assert expected**2 == pytest.approx(c.pow(2).sum().item() / 8, rel=0.1)


def test_directions_are_unit_vectors() -> None:
    directions = random_directions(512, 8, generator_for(0, "sw-dir"))
    assert torch.allclose(directions.norm(dim=1), torch.ones(512, dtype=torch.float64))


def test_sliced_wasserstein_refuses_unequal_sizes() -> None:
    with pytest.raises(ValueError):
        sliced_wasserstein(gaussian(5, 2, "a"), gaussian(6, 2, "b"), points([[1.0, 0.0]]))


# Nearest-neighbour distances


def test_mean_nearest_distance_by_hand() -> None:
    reference = points([[0.0, 0.0], [10.0, 0.0]])
    x = points([[0.0, 0.0], [3.0, 4.0], [9.0, 0.0]])  # distances 0, 5, 1
    assert mean_nearest_distance(x, reference) == pytest.approx(2.0, abs=1e-12)


def test_samples_that_are_training_points_have_distance_zero() -> None:
    train = gaussian(50, 8, "train")
    copies = train[torch.randint(50, (3000,), generator=generator_for(0, "pick"))]
    assert mean_nearest_distance(copies, train) == pytest.approx(0.0, abs=1e-6)


def test_mean_nearest_distance_in_chunks_matches_the_whole_table() -> None:
    x, reference = gaussian(3000, 8, "x"), gaussian(70, 8, "reference")
    whole = torch.cdist(x, reference).min(dim=1).values.mean().item()
    assert mean_nearest_distance(x, reference) == pytest.approx(whole, rel=1e-12)


# Score errors


def three_scores() -> tuple[torch.Tensor, torch.Tensor]:
    return gaussian(200, 4, "true"), gaussian(200, 4, "copy")


def test_score_errors_scaling_by_hand() -> None:
    """One point, difference (1, 1): s^2 |diff|^2 / d = 0.25 * 2 / 2."""
    zero, one = points([[0.0, 0.0]]), points([[1.0, 1.0]])
    errors = score_errors(network=one, true=zero, copying=one, s=0.5)
    assert errors.err_true == pytest.approx(0.25)
    assert errors.err_copy == pytest.approx(0.0)
    assert errors.gap == pytest.approx(0.25)
    assert errors.rho == pytest.approx(1.0)


def test_true_score_sits_at_rho_zero_and_copying_at_one() -> None:
    true, copying = three_scores()
    at_true = score_errors(true, true, copying, s=0.3)
    assert at_true.err_true == 0.0 and at_true.rho == pytest.approx(0.0, abs=1e-12)
    assert at_true.err_copy == pytest.approx(at_true.gap)
    at_copy = score_errors(copying, true, copying, s=0.3)
    assert at_copy.err_copy == 0.0 and at_copy.rho == pytest.approx(1.0)


def test_halfway_between_gives_rho_one_half() -> None:
    true, copying = three_scores()
    halfway = true + 0.5 * (copying - true)
    errors = score_errors(halfway, true, copying, s=0.3)
    assert errors.rho == pytest.approx(0.5)
    assert errors.err_true == pytest.approx(errors.gap / 4)


def test_rho_is_missing_when_copying_equals_true() -> None:
    true, _ = three_scores()
    assert score_errors(true + 1.0, true, true, s=0.3).rho is None


def test_score_times_are_log_spaced_with_exact_ends() -> None:
    times = score_times(0.001, 3.0, 16)
    assert len(times) == 16 and times[0] == 0.001 and times[-1] == 3.0
    ratios = [later / earlier for earlier, later in zip(times, times[1:], strict=False)]
    assert all(r == pytest.approx(3000 ** (1 / 15)) for r in ratios)


# Sampler grid that passes chosen times


def test_grid_with_extra_times_passes_them_exactly() -> None:
    grid = time_grid(3.0, 0.001, 50)
    extra = score_times(0.001, 3.0, 16)
    merged = with_times(grid, extra)
    assert set(extra) <= set(merged)
    assert merged == sorted(merged, reverse=True) and len(set(merged)) == len(merged)
    assert merged[0] == 3.0 and merged[-1] == 0.001
    with pytest.raises(ValueError):
        with_times(grid, [5.0])


def test_keeping_points_does_not_change_the_samples() -> None:
    def score(x: torch.Tensor, t: float) -> torch.Tensor:
        return -x / (1.0 + t)

    start = gaussian(100, 3, "start")
    times = with_times(time_grid(3.0, 0.01, 40), [3.0, 1.0, 0.1])
    end, kept = sample_ode_keeping(score, start, times, keep=[3.0, 1.0, 0.1])
    assert torch.equal(end, sample_ode(score, start, times))
    assert torch.equal(kept[3.0], start) and set(kept) == {3.0, 1.0, 0.1}
    with pytest.raises(ValueError, match="not on the grid"):
        sample_ode_keeping(score, start, times, keep=[2.5])


# The sampler's exact density and KL


def test_log_density_matches_the_closed_form_for_gaussian_data() -> None:
    """Data N(0, sigma^2 I) with its exact score: every step is linear, so q is Gaussian.

    Derived here. The noised data is N(0, v_t I), v_t = a_t^2 sigma^2 + s_t^2, and
    the flow scales points by sqrt(v_t / v_T). Starting from N(0, I) at T, the
    points at t_end have variance v_end / v_T; denoising multiplies by
    a sigma^2 / v_end. So y ~ N(0, c^2 I) with c^2 = a^2 sigma^4 / (v_end v_T),
    and KL(q || N(0, sigma^2 I)) = d/2 (c^2/sigma^2 - 1 - log(c^2/sigma^2)).
    """
    d, sigma2, t_start, t_end = 3, 0.25, 3.0, 0.01

    def v(t: float) -> float:
        return SCHEDULE.a(t) ** 2 * sigma2 + SCHEDULE.s(t) ** 2

    def score_jacobian(x: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        jacobian = -torch.eye(d, dtype=torch.float64).expand(x.shape[0], d, d) / v(t)
        return -x / v(t), jacobian

    start = gaussian(400, d, "density-start")
    y, log_q = sample_with_log_density(
        score_jacobian, start, time_grid(t_start, t_end, 2000), SCHEDULE
    )
    assert log_q is not None
    c2 = SCHEDULE.a(t_end) ** 2 * sigma2**2 / (v(t_end) * v(t_start))
    assert torch.allclose(y, start * math.sqrt(c2), rtol=1e-4)
    # The exact map is y = sqrt(c^2) * start, so log q(y) = log N(start) - (d/2) log c^2.
    exact_log_q = standard_gaussian_log_density(start) - 0.5 * d * math.log(c2)
    assert torch.allclose(log_q, exact_log_q, atol=1e-5)

    log_p = standard_gaussian_log_density(y / math.sqrt(sigma2)) - 0.5 * d * math.log(sigma2)
    ratio = c2 / sigma2
    exact_kl = 0.5 * d * (ratio - 1 - math.log(ratio))
    # The exact log densities make the estimate exact up to the spread of 400 samples.
    assert kl_estimate(log_q, log_p) == pytest.approx(exact_kl, abs=0.05)


def test_folded_denoising_step_gives_no_density() -> None:
    def score_jacobian(x: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        d = x.shape[1]
        return -100 * x, -100 * torch.eye(d, dtype=torch.float64).expand(x.shape[0], d, d)

    _, log_q = sample_with_log_density(
        score_jacobian, gaussian(10, 3, "s"), time_grid(1.0, 0.5, 2), SCHEDULE
    )
    # I + s^2 J = (1 - 100 s^2) I with s^2 = 0.63 at t = 0.5: three negative factors.
    assert log_q is None


def test_network_jacobian_matches_automatic_differentiation() -> None:
    model = build_score_net(3, generator_for(0, "jac-init"), width=16, blocks=2)
    x, t = gaussian(5, 3, "jac-x"), 0.4
    score, jacobian = network_score_jacobian(model, SCHEDULE)(x, t)
    assert torch.allclose(score, network_score(model, SCHEDULE)(x, t), atol=1e-6)
    for j in range(5):
        expected = torch.autograd.functional.jacobian(
            lambda row: -model(row[None], torch.tensor([t]))[0] / SCHEDULE.s(t),
            x[j].float(),
        )
        assert torch.allclose(jacobian[j], expected.double(), atol=1e-5)


# Training-time draw


def test_log_uniform_draw_spreads_log_t_evenly() -> None:
    draw = log_uniform_draw(0.001, 3.0)
    t = draw(100_000, generator_for(0, "log-uniform"))
    assert t.dtype == torch.float64 and t.min() >= 0.001 and t.max() <= 3.0
    middle = (math.log(0.001) + math.log(3.0)) / 2
    assert torch.log(t).mean().item() == pytest.approx(middle, abs=0.02)
    with pytest.raises(ValueError):
        log_uniform_draw(3.0, 0.001)
