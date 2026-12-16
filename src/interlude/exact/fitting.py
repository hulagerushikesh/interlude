"""Fitting a K-component Gaussian mixture to a training set, for family 4 of H1.

The recipe is the one Wang and Vastola describe (arXiv 2412.09726, appendix
A.5, eq. 41): split the training set into K clusters by k-means, then give
each cluster i a Gaussian with the cluster's own mean and full covariance, and
a weight N_i / N, its share of the points. The paper calls this a fast
heuristic, roughly one step of the usual fitting method (EM); it is not the
best-fitting mixture, and is not meant to be.

k-means, in plain words: pick K centres; give every point to its nearest
centre; move each centre to the mean of its points; repeat until no point
changes centre. The paper used scikit-learn's mini-batch k-means with seed 0.
It is written here in torch, with the full data each step rather than
mini-batches (our sets have at most a few thousand points), so that no new
dependency is needed (request R-008).

Two choices are made here and recorded in decision D-027:
- The covariance of a cluster divides by N_i (the "maximum likelihood"
  covariance), not N_i - 1. A cluster of one point then has zero covariance,
  so at K = n the fitted mixture is exactly the training set, and its score
  is exactly the copying score. The paper says only "empirical covariance".
- Starting centres are chosen by k-means++ (the default of the library the
  paper used): the first at random, each next one at random with probability
  proportional to its squared distance from the nearest centre chosen so far.
  At K = n this picks every point once, whatever the seed.
"""

from dataclasses import dataclass

import torch

from interlude.exact.densities import require_float64
from interlude.seeding import generator_for

MAX_ITERATIONS = 300


@dataclass(frozen=True)
class FittedMixture:
    """Weights (K,), means (K, d) and covariances (K, d, d) of a fitted mixture.

    Unlike `GaussianMixture`, a covariance may be singular (a cluster of fewer
    than d + 1 points has no spread in some directions). That is allowed
    because the scores only ever use a^2 Sigma_k + s^2 I, which is positive
    definite whenever s > 0.
    """

    weights: torch.Tensor
    means: torch.Tensor
    covariances: torch.Tensor
    labels: torch.Tensor
    iterations: int

    @property
    def components(self) -> int:
        return self.weights.shape[0]


def squared_distances(points: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """|x_j - c_k|^2 for every point j and centre k, shape (n, K).

    Written as |x|^2 - 2 x.c + |c|^2 so that the memory is n * K numbers, not
    n * K * d. The small rounding this brings does not matter for deciding
    which centre is nearest; it is clamped at 0 so it can never go negative.
    """
    return (
        points.pow(2).sum(1)[:, None] - 2.0 * points @ centres.T + centres.pow(2).sum(1)[None, :]
    ).clamp_min(0.0)


def kmeans_plus_plus(points: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    """Indices of k starting centres, chosen by k-means++ (Arthur and Vassilvitskii, 2007)."""
    n = points.shape[0]
    chosen = [int(torch.randint(n, (1,), generator=generator).item())]
    nearest = squared_distances(points, points[chosen]).squeeze(1)
    # A chosen point is exactly at distance 0 from itself; rounding must not
    # leave it a tiny chance of being chosen again.
    nearest[chosen[0]] = 0.0
    for _ in range(1, k):
        total = nearest.sum()
        if total <= 0:
            raise ValueError(
                f"cannot choose {k} distinct centres: the training set has repeated points"
            )
        index = int(torch.multinomial(nearest / total, 1, generator=generator).item())
        chosen.append(index)
        nearest = torch.minimum(nearest, squared_distances(points, points[[index]]).squeeze(1))
        nearest[index] = 0.0
    return torch.tensor(chosen)


def kmeans(
    points: torch.Tensor, k: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Lloyd's k-means. Returns centres (K, d), each point's cluster (n,), iterations used.

    If a cluster ever empties, its centre moves to the point farthest from its
    own centre, so that every cluster keeps at least one point. Fails loudly if
    the assignments have not settled after MAX_ITERATIONS rounds.
    """
    n = points.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"K must be between 1 and n = {n}, got {k}")
    centres = points[kmeans_plus_plus(points, k, generator)].clone()
    labels = squared_distances(points, centres).argmin(1)
    for iteration in range(1, MAX_ITERATIONS + 1):
        counts = torch.bincount(labels, minlength=k)
        for empty in torch.nonzero(counts == 0).flatten().tolist():
            own = (points - centres[labels]).pow(2).sum(1)
            farthest = int(own.argmax().item())
            labels[farthest] = empty
            centres[empty] = points[farthest]
            counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(centres).index_add_(0, labels, points)
        centres = sums / counts[:, None].to(points.dtype)
        new_labels = squared_distances(points, centres).argmin(1)
        if torch.equal(new_labels, labels):
            return centres, labels, iteration
        labels = new_labels
    raise RuntimeError(f"k-means did not settle in {MAX_ITERATIONS} rounds (K = {k}, n = {n})")


def fit_mixture(train: torch.Tensor, k: int, seed: int) -> FittedMixture:
    """Fit the family-4 mixture with K components to the training set (n, d).

    Weights N_i / n, means the cluster means, covariances
    (1 / N_i) sum_{j in cluster i} (x_j - mean_i)(x_j - mean_i)^T
    (Wang and Vastola, appendix A.5, eq. 41; the divisor N_i is decision D-027).
    The k-means stream is generator_for(seed, f"fit-mixture-K{k}"), so each K
    has its own stream and the run's seed fixes all of them.
    """
    require_float64(train=train)
    n, d = train.shape
    _, labels, iterations = kmeans(train, k, generator_for(seed, f"fit-mixture-K{k}"))
    counts = torch.bincount(labels, minlength=k).to(train.dtype)
    means = torch.zeros(k, d, dtype=train.dtype).index_add_(0, labels, train) / counts[:, None]
    centred = train - means[labels]
    outer = centred[:, :, None] * centred[:, None, :]
    covariances = torch.zeros(k, d, d, dtype=train.dtype).index_add_(0, labels, outer)
    covariances = covariances / counts[:, None, None]
    # The sum of outer products is symmetric in exact arithmetic; this removes rounding.
    covariances = 0.5 * (covariances + covariances.transpose(-1, -2))
    return FittedMixture(
        weights=counts / n,
        means=means,
        covariances=covariances,
        labels=labels,
        iterations=iterations,
    )


def mixture_sizes(n: int) -> list[int]:
    """K = 1, 2, 4, 8, ... below n, then n itself (request R-008)."""
    if n < 1:
        raise ValueError("n must be positive")
    sizes = []
    k = 1
    while k < n:
        sizes.append(k)
        k *= 2
    sizes.append(n)
    return sizes
