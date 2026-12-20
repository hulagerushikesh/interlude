"""Tests for R-010: the best-Gaussian-fit and pure-noise scores, and the remeasure run.

The two scores are checked against automatic differentiation of their log
densities, and the log densities against PyTorch's own Gaussian. A remeasure
of a stored run must repeat the stored "fresh" numbers exactly and leave the
stored run untouched.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from interlude import cli
from interlude.config import RunConfig
from interlude.data.draws import draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.densities import log_density_gaussian_fit, log_density_pure_noise
from interlude.exact.scores import (
    score_gaussian_fit,
    score_pure_noise,
    score_true,
    training_moments,
)
from interlude.measure.score_errors import scaled_error
from interlude.process.schedule import VPSchedule
from interlude.store.records import RunRow, SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train import run
from interlude.train.run import run_training

from .test_exact_scores import assert_close, gradient_of, random_points
from .test_stored_run_sources import child, raw_config, scores, stored_parent
from .test_train_run import snapshot

DIMENSIONS = [2, 8]
TIMES = [0.001, 0.05, 0.5, 2.0]


def random_training_set(n: int, d: int, seed: int) -> torch.Tensor:
    """Points with a mean away from 0 and unequal spread, as the real sets have."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(d, d, generator=g, dtype=torch.float64)
    return torch.randn(n, d, generator=g, dtype=torch.float64) @ mix + 1.5


def moments_and_points(n: int, d: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean, covariance = training_moments(random_training_set(n, d, seed=3))
    return mean, covariance, random_points(d, m=60, seed=4)


def test_training_moments_divide_by_n() -> None:
    train = random_training_set(40, 3, seed=1)
    mean, covariance = training_moments(train)
    assert_close(mean, train.mean(dim=0))
    assert_close(covariance, torch.cov(train.T, correction=0))


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("n", [50, 4], ids=["full", "singular"])
def test_gaussian_fit_score_matches_autodiff(d: int, t: float, n: int) -> None:
    """Also when n <= d, where C is singular and only a^2 C + s^2 I can be inverted."""
    if n <= d:
        assert torch.linalg.matrix_rank(training_moments(random_training_set(n, d, 3))[1]) < d
    schedule = VPSchedule()
    a, s = schedule.a(t), schedule.s(t)
    mean, covariance, x = moments_and_points(n, d)
    expected = gradient_of(lambda z: log_density_gaussian_fit(z, mean, covariance, a, s), x)
    assert_close(score_gaussian_fit(x, mean, covariance, a, s), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("t", TIMES)
def test_pure_noise_score_matches_autodiff(d: int, t: float) -> None:
    s = VPSchedule().s(t)
    x = random_points(d, m=60, seed=5)
    expected = gradient_of(lambda z: log_density_pure_noise(z, s), x)
    assert_close(score_pure_noise(x, s), expected)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_log_densities_match_torch_gaussians(d: int) -> None:
    schedule = VPSchedule()
    a, s = schedule.a(0.4), schedule.s(0.4)
    mean, covariance, x = moments_and_points(50, d)
    eye = torch.eye(d, dtype=torch.float64)
    fit = torch.distributions.MultivariateNormal(a * mean, a**2 * covariance + s**2 * eye)
    noise = torch.distributions.MultivariateNormal(torch.zeros(d, dtype=torch.float64), s**2 * eye)
    assert_close(log_density_gaussian_fit(x, mean, covariance, a, s), fit.log_prob(x))
    assert_close(log_density_pure_noise(x, s), noise.log_prob(x))


@pytest.mark.parametrize("d", DIMENSIONS)
def test_gaussian_fit_is_the_true_score_of_that_gaussian(d: int) -> None:
    """A second, separately written route: `score_true` on a one-component mixture."""
    schedule = VPSchedule()
    a, s = schedule.a(0.3), schedule.s(0.3)
    mean, covariance, x = moments_and_points(50, d)
    one = GaussianMixture(
        weights=torch.ones(1, dtype=torch.float64), means=mean[None], covariances=covariance[None]
    )
    assert_close(score_gaussian_fit(x, mean, covariance, a, s), score_true(x, one, a, s))


def test_pure_noise_is_the_gaussian_fit_of_a_single_point_at_zero() -> None:
    d, s = 3, VPSchedule().s(0.2)
    zero = torch.zeros(d, dtype=torch.float64)
    x = random_points(d, m=20, seed=6)
    fitted = score_gaussian_fit(x, zero, torch.zeros(d, d, dtype=torch.float64), 0.7, s)
    assert_close(score_pure_noise(x, s), fitted)


def test_new_scores_refuse_zero_noise_and_single_precision() -> None:
    x = torch.ones(2, 2, dtype=torch.float64)
    mean, covariance = torch.zeros(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError):
        score_pure_noise(x, 0.0)
    with pytest.raises(ValueError):
        score_gaussian_fit(x, mean, covariance, 1.0, 0.0)
    with pytest.raises(TypeError):
        score_pure_noise(x.float(), 0.5)


def test_scaled_error_scale() -> None:
    """s^2 * mean over points of |difference|^2 / d: a difference of 1 in every coordinate."""
    a = torch.zeros(5, 4, dtype=torch.float64)
    assert scaled_error(a, a + 1.0, 0.5) == pytest.approx(0.25)
    assert scaled_error(a, a, 0.5) == 0.0


# The remeasure run


def remeasure_setup(tmp_path: Path) -> tuple[tuple[Path, RunConfig], RunConfig, Path]:
    parent = stored_parent(tmp_path, [1, 5, 12])
    again = child(raw_config("again", [5, 12]), "remeasure", parent)
    root = tmp_path / "results"
    run_training(parent[1], 0, root)
    return parent, again, root


def test_remeasure_repeats_the_stored_fresh_numbers(tmp_path: Path) -> None:
    parent, again, root = remeasure_setup(tmp_path)
    untouched = snapshot(root)
    outcome = run_training(again, 0, root)
    assert outcome.steps_run == [5, 12]
    for step in (5, 12):
        stored = [r for r in scores(root, parent[1].run_id(0), step) if r.eval_set == "fresh"]
        new = scores(root, again.run_id(0), step)
        assert len(new) == len(stored) == 4  # score_levels in the test config
        four = {"err_gaussian_fit": None, "err_pure_noise": None}
        assert [r.model_copy(update=four) for r in new] == stored
        for r in new:
            assert r.err_gaussian_fit is not None and r.err_gaussian_fit > 0
            assert r.err_pure_noise is not None and r.err_pure_noise > 0

    after = snapshot(root)
    assert all(after[name] == stamp for name, stamp in untouched.items())
    assert not (root / "checkpoints" / again.run_id(0)).exists()
    assert not any(r.run_id == again.run_id(0) for r in read_table(root, SampleMetricRow))
    rows = {r.run_id: r for r in read_table(root, RunRow)}
    assert rows[again.run_id(0)].source == f"remeasures {parent[1].run_id(0)}"
    assert run_training(again, 0, root).status == "already_complete"


def replaced_network(
    monkeypatch: pytest.MonkeyPatch, reference: Callable[[torch.Tensor, float], torch.Tensor]
) -> None:
    """Make every network score in `run` return `reference(x, t)` instead."""
    monkeypatch.setattr(run, "network_score", lambda model, schedule: reference)


def remeasured(config: RunConfig, root: Path) -> list[ScoreErrorRow]:
    experiment = run.experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    train_set = draw_training_set(mixture, config.data.n, 0, config.data.split)
    session = run.new_session(config, 0)
    fresh = run.score_eval_sets(experiment, mixture, train_set, 0)["fresh"]
    return run.remeasure_scores(session.model, experiment, mixture, train_set, fresh, "x", 1)


def test_each_new_error_is_zero_when_the_network_is_that_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, again, root = remeasure_setup(tmp_path)
    schedule = VPSchedule()
    mixture = mixture_from_config(again.data.mixture)
    train_set = draw_training_set(mixture, again.data.n, 0, again.data.split)
    mean, covariance = training_moments(train_set)

    def fit(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_gaussian_fit(x, mean, covariance, schedule.a(t), schedule.s(t))

    replaced_network(monkeypatch, fit)
    rows = remeasured(again, root)
    assert all(r.err_gaussian_fit == 0.0 for r in rows)
    assert all(r.err_pure_noise is not None and r.err_pure_noise > 0 for r in rows)

    replaced_network(monkeypatch, lambda x, t: score_pure_noise(x, schedule.s(t)))
    rows = remeasured(again, root)
    assert all(r.err_pure_noise == 0.0 for r in rows)
    assert all(r.err_gaussian_fit is not None and r.err_gaussian_fit > 0 for r in rows)

    replaced_network(monkeypatch, lambda x, t: score_true(x, mixture, schedule.a(t), schedule.s(t)))
    rows = remeasured(again, root)
    assert all(r.err_true == 0.0 and r.rho == 0.0 for r in rows)


def test_a_remeasure_must_keep_the_stored_measure_settings(tmp_path: Path) -> None:
    parent = stored_parent(tmp_path, [1, 5])
    with pytest.raises(ValueError, match="settings differ"):
        other = raw_config("other", [5])
        other["experiment"]["measure"]["eval_points"] = 16
        run.source_run_id(child(other, "remeasure", parent), 0)
    with pytest.raises(ValueError, match="not checkpoints"):
        run.source_run_id(child(raw_config("late", [7]), "remeasure", parent), 0)


def test_plan_names_the_remeasure_and_charges_no_training(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parent = stored_parent(tmp_path, [100_000])
    again = child(raw_config("again", [100_000]), "remeasure", parent)
    assert run.estimate_seconds(again, 0) < run.estimate_seconds(parent[1], 0) / 10

    path = tmp_path / "again.yaml"
    path.write_text(yaml.safe_dump(again.model_dump(mode="json")))
    assert cli.main(["plan", str(path), "--seed", "0", "--results-root", str(tmp_path / "r")]) == 0
    assert f"remeasures {parent[1].run_id(0)}" in capsys.readouterr().out
