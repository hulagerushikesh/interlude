from pathlib import Path

import pytest
import torch

from interlude.config import RunConfig
from interlude.data.draws import draw_training_set, load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.seeding import generator_for


def test_same_seed_gives_the_same_training_set(small_config: RunConfig) -> None:
    mixture = mixture_from_config(small_config.data.mixture)
    assert torch.equal(
        draw_training_set(mixture, 50, seed=3), draw_training_set(mixture, 50, seed=3)
    )


def test_different_seeds_give_different_training_sets(small_config: RunConfig) -> None:
    mixture = mixture_from_config(small_config.data.mixture)
    assert not torch.equal(
        draw_training_set(mixture, 50, seed=3), draw_training_set(mixture, 50, seed=4)
    )


def test_different_purposes_use_different_random_streams() -> None:
    first = torch.randn(5, generator=generator_for(0, "one"))
    second = torch.randn(5, generator=generator_for(0, "two"))
    assert not torch.equal(first, second)


def test_sample_statistics_match_the_mixture() -> None:
    """With many draws, the sample mean and covariance approach the mixture's."""
    weights = torch.tensor([0.3, 0.7], dtype=torch.float64)
    means = torch.tensor([[-1.0, 2.0], [3.0, 0.0]], dtype=torch.float64)
    covariances = torch.tensor(
        [[[1.0, 0.4], [0.4, 0.5]], [[0.2, 0.0], [0.0, 2.0]]], dtype=torch.float64
    )
    mixture = GaussianMixture(weights=weights, means=means, covariances=covariances)
    points, labels = mixture.sample(200_000, generator_for(1, "statistics"))

    assert abs((labels == 1).double().mean().item() - 0.7) < 0.01
    overall_mean = (weights[:, None] * means).sum(0)
    assert (points.mean(0) - overall_mean).abs().max().item() < 0.03
    # Covariance of a mixture: average within-component covariance plus the
    # covariance of the component centres around the overall mean.
    centred = means - overall_mean
    expected = (
        weights[:, None, None] * (covariances + centred[:, :, None] * centred[:, None, :])
    ).sum(0)
    assert (torch.cov(points.T) - expected).abs().max().item() < 0.05


def test_training_set_is_stored_once_and_reloaded(tmp_path: Path, small_config: RunConfig) -> None:
    mixture = mixture_from_config(small_config.data.mixture)
    path = tmp_path / "datasets" / "train.npy"
    first = load_or_draw_training_set(path, mixture, 20, seed=5)
    modified = path.stat().st_mtime_ns
    second = load_or_draw_training_set(path, mixture, 20, seed=5)
    assert torch.equal(first, second)
    assert path.stat().st_mtime_ns == modified


def test_stored_training_set_from_another_seed_is_rejected(
    tmp_path: Path, small_config: RunConfig
) -> None:
    mixture = mixture_from_config(small_config.data.mixture)
    path = tmp_path / "train.npy"
    load_or_draw_training_set(path, mixture, 20, seed=5)
    with pytest.raises(RuntimeError):
        load_or_draw_training_set(path, mixture, 20, seed=6)


def test_mixture_rejects_weights_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError):
        GaussianMixture(
            weights=torch.tensor([0.5, 0.6], dtype=torch.float64),
            means=torch.zeros(2, 2, dtype=torch.float64),
            covariances=torch.eye(2, dtype=torch.float64).expand(2, 2, 2).clone(),
        )
