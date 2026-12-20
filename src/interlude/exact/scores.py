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


# Request R-010: two more references, the best Gaussian fit and pure noise.


def training_moments(train: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean m (d,) and covariance C (d, d) of the training set, dividing by n.

        m = (1/n) sum_i x_i,    C = (1/n) sum_i (x_i - m)(x_i - m)^T.

    Dividing by n rather than n - 1 gives the maximum-likelihood Gaussian,
    the one that fits the training set best, as in D-027 for family 4 (D-033).
    """
    require_float64(train=train)
    mean = train.mean(dim=0)
    centred = train - mean
    return mean, centred.T @ centred / train.shape[0]


def score_gaussian_fit(
    x: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor, a: float, s: float
) -> torch.Tensor:
    """Score of the best Gaussian fit to the training set, noised, shape (m, d).

    If x_0 ~ N(m, C) then x_t = a x_0 + s eps ~ N(a m, a^2 C + s^2 I), whose
    score is

        score(x) = -(a^2 C + s^2 I)^{-1} (x - a m)

    (derived here, as for one component of `score_true`). With m and C from
    `training_moments` this is the "best linear denoiser" stage of
    Latourelle-Vigeant et al. (RELATED_WORK.md B4, Theorem 1 remark (c),
    section 3.2) as request R-010 states it. B4 writes that stage as a
    spectral shrinkage of the input and assumes data of mean zero
    (Assumption 2(a)); its optimal shrinkage has this Wiener form, but B4
    does not write it as a Gaussian score, so the identification is R-010's.
    C may be singular (n <= d); a^2 C + s^2 I is positive definite when s > 0.
    """
    require_float64(x=x, mean=mean, covariance=covariance)
    if s <= 0:
        raise ValueError("the Gaussian-fit score needs s > 0 when C may be singular")
    d = x.shape[1]
    noised = a**2 * covariance + s**2 * torch.eye(d, dtype=torch.float64)
    factor = torch.linalg.cholesky(noised)
    return -torch.cholesky_solve((x - a * mean).T, factor).T


def score_pure_noise(x: torch.Tensor, s: float) -> torch.Tensor:
    """Score of pure noise, as Latourelle-Vigeant et al. define it, shape (m, d).

        score(x) = -x / s^2,

    the score of N(0, s^2 I). Source (cited): arXiv 2608.23938 v1, section
    3.2, Theorem 1 remark (c): "The limit -u/sigma^2 of f_t/sigma is the
    rescaled score of the pure-noise distribution N(0, sigma^2 I_d)", with
    sigma = sigma_t = sqrt(1 - e^{-2t}) of their eq. (2), which is our s_t.
    Theorem 2 (section 3.3) says the risk plateaus at that of "the rescaled
    pure-noise score -u/sigma^2"; section 5 lists phase II as "f approx
    -u/sigma, noise score". The paper gives it no equation number of its own.

    It is the score the noised distribution would have if the clean data were
    the single point 0, and it uses neither the data's mean nor its spread.
    B4 assumes data of mean zero (Assumption 2(a)); ours is not centred, and
    this is B4's definition taken literally, not re-centred at a m (D-033).
    """
    require_float64(x=x)
    if s <= 0:
        raise ValueError("the pure-noise score needs s > 0")
    return -x / s**2
