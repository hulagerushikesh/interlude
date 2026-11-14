"""Tests for the probability-flow ODE sampler.

The last three tests are reproduction R1 in miniature (spec section 5):
sampling with the exact copying score returns training points, and sampling
with the true score returns new points from the data distribution. They check
the formulas and the sampler together, end to end.
"""

import math

import pytest
import torch

from interlude.data.mixtures import GaussianMixture
from interlude.exact.scores import score_copying, score_true
from interlude.measure.copies import copy_share
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import ScoreFn, denoise, sample_ode, time_grid
from interlude.seeding import generator_for

SCHEDULE = VPSchedule()
T_START = 3.0
T_END = 1e-4
STEPS = 300
N_TRAIN = 64
N_SAMPLES = 2000


def two_blobs(d: int) -> GaussianMixture:
    """Two equal round blobs centred at +(1, ..., 1) and -(1, ..., 1), unit variance.

    The data of Bonnaire et al., appendix B, eq. (23), which reproduction R2 targets.
    """
    centre = torch.ones(1, d, dtype=torch.float64)
    return GaussianMixture(
        weights=torch.tensor([0.5, 0.5], dtype=torch.float64),
        means=torch.cat([centre, -centre]),
        covariances=torch.eye(d, dtype=torch.float64).repeat(2, 1, 1),
    )


def copying_score(train: torch.Tensor) -> ScoreFn:
    return lambda x, t: score_copying(x, train, SCHEDULE.a(t), SCHEDULE.s(t))


def true_score(mixture: GaussianMixture) -> ScoreFn:
    return lambda x, t: score_true(x, mixture, SCHEDULE.a(t), SCHEDULE.s(t))


def sample_with_copying_score(train: torch.Tensor, seed: int) -> torch.Tensor:
    """Start from the noised training set at T_START, follow the ODE, remove the last noise."""
    g = generator_for(seed, "sampler-copying-start")
    chosen = torch.randint(train.shape[0], (N_SAMPLES,), generator=g)
    start = SCHEDULE.noise(train[chosen], T_START, g)
    score = copying_score(train)
    end = sample_ode(score, start, time_grid(T_START, T_END, STEPS))
    return denoise(end, score(end, T_END), SCHEDULE.a(T_END), SCHEDULE.s(T_END))


def sample_with_true_score(mixture: GaussianMixture, seed: int) -> torch.Tensor:
    g = generator_for(seed, "sampler-true-start")
    clean, _ = mixture.sample(N_SAMPLES, g)
    start = SCHEDULE.noise(clean, T_START, g)
    return sample_ode(true_score(mixture), start, time_grid(T_START, T_END, STEPS))


def test_time_grid_runs_down_by_a_fixed_ratio() -> None:
    times = time_grid(4.0, 0.25, 4)
    assert times == pytest.approx([4.0, 2.0, 1.0, 0.5, 0.25])
    assert times[-1] == 0.25


def test_time_grid_rejects_bad_input() -> None:
    for start, end, steps in ((1.0, 2.0, 5), (1.0, 0.0, 5), (1.0, 0.5, 0), (math.inf, 0.5, 5)):
        with pytest.raises(ValueError):
            time_grid(start, end, steps)


def test_sample_ode_rejects_times_that_do_not_decrease() -> None:
    x = torch.zeros(1, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="strictly decreasing"):
        sample_ode(lambda points, t: -points, x, [1.0, 1.0])
    with pytest.raises(ValueError, match="strictly decreasing"):
        sample_ode(lambda points, t: -points, x, [1.0])


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
def test_one_gaussian_has_a_known_flow(sigma: float) -> None:
    """For data N(mu, sigma^2 I) the ODE can be solved by hand.

    The noised density is N(a_t mu, v_t I) with v_t = a_t^2 sigma^2 + s_t^2,
    and its score is -(x - a_t mu) / v_t. Put y = x - a_t mu. The ODE becomes
    dy/dt = y (1 - v_t) / v_t, and since dv/dt = 2 (1 - v_t), that is
    dy/dt = y * (d/dt) log sqrt(v_t). So y_t / sqrt(v_t) stays constant:

        x_t = a_t mu + sqrt(v_t / v_T) (x_T - a_T mu).

    (Derived here; this test is its numerical check.)
    """
    d = 3
    mu = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)

    def variance(t: float) -> float:
        return SCHEDULE.a(t) ** 2 * sigma**2 + SCHEDULE.s(t) ** 2

    def score(x: torch.Tensor, t: float) -> torch.Tensor:
        return -(x - SCHEDULE.a(t) * mu) / variance(t)

    start = 2.0 * torch.randn(50, d, generator=generator_for(0, "flow"), dtype=torch.float64)
    t_start, t_end = 2.0, 1e-3
    scale = math.sqrt(variance(t_end) / variance(t_start))
    expected = SCHEDULE.a(t_end) * mu + scale * (start - SCHEDULE.a(t_start) * mu)

    def worst_error(steps: int) -> float:
        got = sample_ode(score, start, time_grid(t_start, t_end, steps))
        return (got - expected).abs().max().item()

    # The sampler takes finite steps, so it is close to the exact flow, not
    # equal to it. Two things must hold: the error is small, and it falls
    # about fourfold each time the number of steps doubles, which is the
    # signature of Heun's method working as intended.
    coarse, fine, finer = worst_error(200), worst_error(400), worst_error(800)
    assert coarse < 2e-3
    assert 3.0 < coarse / fine < 5.0
    assert 3.0 < fine / finer < 5.0


def test_denoise_recovers_the_clean_point_when_there_is_only_one() -> None:
    """With a single possible clean point x_0, the best guess must be x_0 itself."""
    x0 = torch.tensor([[0.3, -1.2]], dtype=torch.float64)
    t = 0.4
    a, s = SCHEDULE.a(t), SCHEDULE.s(t)
    x = SCHEDULE.noise(x0.repeat(5, 1), t, generator_for(0, "denoise"))
    score = -(x - a * x0) / s**2  # score of N(a x_0, s^2 I)
    assert torch.allclose(denoise(x, score, a, s), x0.repeat(5, 1), atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r1_copying_score_returns_training_points_in_8_dimensions(seed: int) -> None:
    mixture = two_blobs(8)
    train, _ = mixture.sample(N_TRAIN, generator_for(seed, "sampler-train"))
    samples = sample_with_copying_score(train, seed)

    distances = torch.cdist(samples, train)
    assert distances.min(dim=1).values.max().item() < 1e-5  # every sample sits on a training point
    assert copy_share(samples, train) == 1.0
    # No training point is left out: 2,000 samples spread over all 64.
    assert distances.argmin(dim=1).unique().numel() == N_TRAIN


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r1_true_score_returns_new_points_in_8_dimensions(seed: int) -> None:
    mixture = two_blobs(8)
    train, _ = mixture.sample(N_TRAIN, generator_for(seed, "sampler-train"))
    samples = sample_with_true_score(mixture, seed)

    assert copy_share(samples, train) < 0.005
    # The data has mean 0 and, in every coordinate, variance 1 (within a blob)
    # plus 1 (the blobs sit at +1 and -1): 2 in total.
    assert samples.mean(dim=0).abs().max().item() < 0.15
    assert samples.var(dim=0).mean().item() == pytest.approx(2.0, rel=0.08)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r1_in_2_dimensions_against_the_chance_baseline(seed: int) -> None:
    """In 2 dimensions fresh points pass the copy test about 1 time in 9 by chance.

    So the true score is compared with fresh draws from the data, not with
    zero. The copying score still gives far more copies than chance, though
    not all: where two training points nearly coincide, the last noise cannot
    tell them apart.
    """
    mixture = two_blobs(2)
    train, _ = mixture.sample(N_TRAIN, generator_for(seed, "sampler-train"))
    fresh, _ = mixture.sample(N_SAMPLES, generator_for(seed, "sampler-fresh"))

    by_chance = copy_share(fresh, train)
    with_true_score = copy_share(sample_with_true_score(mixture, seed), train)
    with_copying_score = copy_share(sample_with_copying_score(train, seed), train)

    assert by_chance == pytest.approx(1.0 / 9.0, abs=0.04)
    assert with_true_score == pytest.approx(by_chance, abs=0.04)
    assert with_copying_score > 0.9
