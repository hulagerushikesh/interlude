"""The copy criterion: is a generated sample a copy of a training point?

Source: Bonnaire et al., arXiv 2505.17638, eq. (6), as recorded in
docs/research/RELATED_WORK.md entry B1. A sample x is called a copy if

    |x - nearest training point| / |x - second nearest training point| < k,

with k = 1/3 and ordinary Euclidean distances. A sample that sits on a
training point has ratio 0; a sample equally far from its two nearest
training points has ratio 1.

A caution that follows from the definition, not from that paper: a fresh point
that has nothing to do with the training set still passes the test now and
then, simply by landing close to some training point. Where the training
points are spread evenly on the scale of their spacing, the ratio raised to
the power d is uniform between 0 and 1, so the chance is k^d: 1 in 9 for
d = 2 at k = 1/3, and about 1 in 6,600 for d = 8. (Derived here: the number of
training points in a ball grows with its volume, which goes as radius^d.
Checked numerically in tests/test_copies.py.) In low dimension the copy share
must therefore be compared with this baseline, not with zero.
"""

import torch

DEFAULT_THRESHOLD = 1.0 / 3.0


def nearest_ratio(samples: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
    """For each sample: distance to its nearest training point over distance to the second nearest.

    samples has shape (m, d), train has shape (n, d) with n >= 2. Returns (m,).
    A sample exactly on two coincident training points gets ratio 1.
    """
    if samples.ndim != 2 or train.ndim != 2 or samples.shape[1] != train.shape[1]:
        raise ValueError("samples and train must be (m, d) and (n, d) with the same d")
    if train.shape[0] < 2:
        raise ValueError("the copy criterion needs at least two training points")
    ratios = []
    # A thousand samples at a time, so the full table of distances is never in memory.
    for chunk in torch.split(samples, 1024):
        two_smallest = torch.cdist(chunk, train).topk(2, dim=1, largest=False).values
        nearest, second = two_smallest[:, 0], two_smallest[:, 1]
        ratios.append(torch.where(second > 0, nearest / second, torch.ones_like(nearest)))
    return torch.cat(ratios)


def copy_share(
    samples: torch.Tensor, train: torch.Tensor, threshold: float = DEFAULT_THRESHOLD
) -> float:
    """Share of samples that are copies: nearest_ratio below the threshold."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    return (nearest_ratio(samples, train) < threshold).double().mean().item()
