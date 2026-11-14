"""Tests for the copy criterion (Bonnaire et al., eq. 6)."""

import pytest
import torch

from interlude.measure.copies import copy_share, nearest_ratio
from interlude.seeding import generator_for


def points(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float64)


def test_ratio_by_hand() -> None:
    train = points([[0.0, 0.0], [4.0, 0.0]])
    samples = points(
        [
            [0.0, 0.0],  # on a training point: 0 / 4
            [1.0, 0.0],  # 1 from one, 3 from the other
            [2.0, 0.0],  # halfway: 2 / 2
            [0.0, 3.0],  # 3 from one, 5 from the other (3-4-5 triangle)
        ]
    )
    expected = torch.tensor([0.0, 1.0 / 3.0, 1.0, 3.0 / 5.0], dtype=torch.float64)
    assert torch.allclose(nearest_ratio(samples, train), expected, atol=1e-12)


def test_share_counts_ratios_strictly_below_the_threshold() -> None:
    train = points([[0.0, 0.0], [4.0, 0.0]])
    samples = points([[0.0, 0.0], [0.5, 0.0], [2.0, 0.0], [3.9, 0.0]])
    # Ratios: 0, 0.5/3.5 = 0.143, 1, 0.1/3.9 = 0.026. Three are below 1/3.
    assert copy_share(samples, train) == pytest.approx(0.75)
    assert copy_share(samples, train, threshold=0.1) == pytest.approx(0.5)


def test_training_points_are_copies_of_themselves() -> None:
    train = torch.randn(50, 8, generator=generator_for(0, "copies-train"), dtype=torch.float64)
    assert copy_share(train, train) == 1.0


def test_coincident_training_points_do_not_divide_by_zero() -> None:
    train = points([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]])
    ratio = nearest_ratio(points([[1.0, 1.0]]), train)
    assert ratio.item() == 1.0


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least two"):
        nearest_ratio(points([[0.0, 0.0]]), points([[1.0, 1.0]]))
    with pytest.raises(ValueError, match="same d"):
        nearest_ratio(points([[0.0, 0.0]]), points([[1.0], [2.0]]))
    with pytest.raises(ValueError, match="threshold"):
        copy_share(points([[0.0, 0.0]]), points([[1.0, 1.0], [2.0, 2.0]]), threshold=1.0)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_unrelated_points_pass_the_test_at_the_rate_k_to_the_d(d: int) -> None:
    """Fresh points among evenly spread training points are "copies" k^d of the time.

    Training points are uniform in a box and samples are uniform in its middle,
    away from the edges, where the even-spread argument in copies.py applies.
    """
    k = 1.0 / 3.0
    g = generator_for(d, "copies-baseline")
    train = torch.rand(4000, d, generator=g, dtype=torch.float64)
    samples = 0.25 + 0.5 * torch.rand(20000, d, generator=g, dtype=torch.float64)
    share = copy_share(samples, train, threshold=k)
    # 20,000 samples: the standard error is below 0.004 for every d here.
    assert share == pytest.approx(k**d, abs=0.015)
