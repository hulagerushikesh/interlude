"""The three reference scores, by formula (spec section 4.2).

A score is the gradient of a log density: an arrow at each point x that points
towards higher probability. All three densities here are mixtures of
Gaussians, and the score of any mixture p(x) = sum_k w_k p_k(x) is

    score(x) = sum_k r_k(x) * score_k(x),

where r_k(x) = w_k p_k(x) / p(x) is the probability that x came from component
k, and score_k is the score of component k alone. (Derived: differentiate
log sum_k w_k p_k and use grad p_k = p_k * score_k.)

Notation: x_t = a x_0 + s eps, with a = a_t and s = s_t.

Each formula is tested against automatic differentiation in
tests/test_exact_scores.py.
"""

import torch

from interlude.data.mixtures import GaussianMixture
from interlude.exact.densities import (
    component_log_densities,
    isotropic_variance,
    noised_components,
    require_float64,
)


def score_true(x: torch.Tensor, mixture: GaussianMixture, a: float, s: float) -> torch.Tensor:
    """Score of the noised true distribution at each row of x, shape (m, d).

    score(x) = - sum_k r_k(x) C_k^{-1} (x - a mu_k),   C_k = a^2 Sigma_k + s^2 I,

    with r_k(x) proportional to w_k N(x; a mu_k, C_k). A single Gaussian
    N(m, C) has score -C^{-1}(x - m); the mixture rule above does the rest.
    """
    require_float64(x=x)
    m, d = x.shape
    k = mixture.components
    means, factors = noised_components(mixture, a, s)
    log_terms = torch.log(mixture.weights)[None, :] + component_log_densities(x, means, factors)
    responsibilities = torch.softmax(log_terms, dim=1)
    diff = (x[:, None, :] - means[None, :, :]).unsqueeze(-1)
    solved = torch.cholesky_solve(diff, factors.expand(m, k, d, d)).squeeze(-1)
    return -(responsibilities.unsqueeze(-1) * solved).sum(dim=1)


def score_copying(x: torch.Tensor, train: torch.Tensor, a: float, s: float) -> torch.Tensor:
    """Score of the noised training set at each row of x, shape (m, d).

    The training set treated as the whole distribution gives the density
    (1/n) sum_i N(x; a x_i, s^2 I), whose score is

        score(x) = (a * sum_i r_i(x) x_i - x) / s^2,

    with r_i(x) proportional to exp(-|x - a x_i|^2 / (2 s^2)). This is the
    exact minimiser of the training loss; a model that learns it reproduces
    training points.

    Written out separately from `score_smoothed` on purpose, so that the test
    "smoothed at width 0 equals copying" compares two pieces of code.
    """
    require_float64(x=x, train=train)
    if s <= 0:
        raise ValueError("the copying score needs s > 0: with no noise it is undefined")
    squared = (x[:, None, :] - a * train[None, :, :]).pow(2).sum(-1)
    responsibilities = torch.softmax(-squared / (2.0 * s**2), dim=1)
    return (a * responsibilities @ train - x) / s**2


def score_smoothed(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, h: float
) -> torch.Tensor:
    """Score of the noised, blurred training set at each row of x, shape (m, d).

    Blurring each training point by N(0, h^2 I) before noising gives the
    density (1/n) sum_i N(x; a x_i, v I) with v = a^2 h^2 + s^2, whose score is

        score(x) = (a * sum_i r_i(x) x_i - x) / v,

    with r_i(x) proportional to exp(-|x - a x_i|^2 / (2 v)). Width h = 0 is
    the copying score; a large width loses the data's structure.
    """
    require_float64(x=x, train=train)
    variance = isotropic_variance(a, s, h)
    squared = (x[:, None, :] - a * train[None, :, :]).pow(2).sum(-1)
    responsibilities = torch.softmax(-squared / (2.0 * variance), dim=1)
    return (a * responsibilities @ train - x) / variance
