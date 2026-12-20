"""Log densities of the noised distributions.

These exist so that the scores in `scores.py` can be tested: a score is the
gradient of a log density, and automatic differentiation of the functions here
gives that gradient without using the hand-written score formulas.

Notation throughout: x_t = a x_0 + s eps, with a = a_t and s = s_t.
"""

import math

import torch

from interlude.data.mixtures import GaussianMixture


def require_float64(**tensors: torch.Tensor) -> None:
    """Stop if any input is not double precision.

    At low noise the mixture weights differ by many orders of magnitude and
    single precision silently gives wrong scores.
    """
    for name, tensor in tensors.items():
        if tensor.dtype != torch.float64:
            raise TypeError(f"{name} must be float64, got {tensor.dtype}")


def noised_components(
    mixture: GaussianMixture, a: float, s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Means a mu_k (K, d) and Cholesky factors of a^2 Sigma_k + s^2 I (K, d, d).

    Derived: if x_0 ~ N(mu_k, Sigma_k) then a x_0 ~ N(a mu_k, a^2 Sigma_k), and
    adding independent noise s eps adds s^2 I to the covariance.
    """
    d = mixture.dimension
    covariances = a**2 * mixture.covariances + s**2 * torch.eye(d, dtype=torch.float64)
    return a * mixture.means, torch.linalg.cholesky(covariances)


def component_log_densities(
    x: torch.Tensor, means: torch.Tensor, factors: torch.Tensor
) -> torch.Tensor:
    """log N(x_j; m_k, C_k) for every point j and component k, shape (m, K).

    With C_k = L_k L_k^T (Cholesky), the Gaussian log density is
    -0.5 * (d log(2 pi) + log det C_k + |L_k^{-1} (x - m_k)|^2),
    and log det C_k = 2 * sum(log diag L_k).
    """
    m, d = x.shape
    k = means.shape[0]
    diff = (x[:, None, :] - means[None, :, :]).unsqueeze(-1)
    whitened = torch.linalg.solve_triangular(factors.expand(m, k, d, d), diff, upper=False)
    mahalanobis = whitened.squeeze(-1).pow(2).sum(-1)
    log_det = 2.0 * torch.log(torch.diagonal(factors, dim1=-2, dim2=-1)).sum(-1)
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det[None, :] + mahalanobis)


def log_density_true(x: torch.Tensor, mixture: GaussianMixture, a: float, s: float) -> torch.Tensor:
    """Log density of the noised true distribution at each row of x.

    p_t(x) = sum_k w_k N(x; a mu_k, a^2 Sigma_k + s^2 I)   (spec section 4.2).
    """
    require_float64(x=x)
    means, factors = noised_components(mixture, a, s)
    log_terms = torch.log(mixture.weights)[None, :] + component_log_densities(x, means, factors)
    return torch.logsumexp(log_terms, dim=1)


def log_density_smoothed(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, h: float
) -> torch.Tensor:
    """Log density of the noised, blurred training set at each row of x.

    p_t(x) = (1/n) sum_i N(x; a x_i, (a^2 h^2 + s^2) I)   (spec section 4.2).

    h is the blur width. h = 0 gives the noised training set itself, whose
    score is the copying score.
    """
    require_float64(x=x, train=train)
    variance = isotropic_variance(a, s, h)
    n, d = train.shape
    squared = (x[:, None, :] - a * train[None, :, :]).pow(2).sum(-1)
    log_terms = -0.5 * (d * math.log(2.0 * math.pi * variance) + squared / variance)
    return torch.logsumexp(log_terms, dim=1) - math.log(n)


def isotropic_variance(a: float, s: float, h: float) -> float:
    """The common variance a^2 h^2 + s^2 of every blurred, noised training point."""
    if h < 0:
        raise ValueError(f"width h must be non-negative, got {h}")
    variance = a**2 * h**2 + s**2
    if variance <= 0:
        raise ValueError(
            "a^2 h^2 + s^2 must be positive: with no noise and no blur the score is undefined"
        )
    return variance


# Log densities for families 2 to 4 of H1 (request R-008). Each exists so that
# the matching score in `families.py` can be checked by automatic
# differentiation; constants that do not depend on x are left out.


def log_density_led_kde(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, h: float, draws: torch.Tensor
) -> torch.Tensor:
    """Family 2's log density, up to a constant, averaged over the given draws.

    (1/D) sum_k log p_copy(x + a h u_k), where p_copy is the noised training set
    (1/n) sum_i N(.; a x_i, s^2 I). This is the VP LED-KDE of Gabriel et al.
    (arXiv 2505.22841, Definition 1) with the average over u taken over the
    draws, and without its normalising constant Z (which does not depend on x).
    """
    require_float64(x=x, train=train, draws=draws)
    total = torch.zeros(x.shape[0], dtype=torch.float64)
    for u in draws:
        total = total + log_density_smoothed(x + a * h * u, train, a, s, h=0.0)
    return total / draws.shape[0]


def log_density_tempered(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, temperature: float
) -> torch.Tensor:
    """Family 3's log density, up to a constant: T log sum_i exp(-|x - a x_i|^2 / (2 T s^2)).

    Derived in `families.score_tempered`: its gradient is the tempered score.
    """
    require_float64(x=x, train=train)
    squared = (x[:, None, :] - a * train[None, :, :]).pow(2).sum(-1)
    return temperature * torch.logsumexp(-squared / (2.0 * temperature * s**2), dim=1)


def log_density_mixture(
    x: torch.Tensor,
    weights: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
    a: float,
    s: float,
) -> torch.Tensor:
    """log sum_k w_k N(x; a mu_k, a^2 Sigma_k + s^2 I), where Sigma_k may be singular.

    The same density as `log_density_true`, for family 4's fitted mixtures,
    whose covariances `GaussianMixture` would refuse. Needs s > 0.
    """
    require_float64(x=x)
    d = x.shape[1]
    noised = a**2 * covariances + s**2 * torch.eye(d, dtype=torch.float64)
    factors = torch.linalg.cholesky(noised)
    log_terms = torch.log(weights)[None, :] + component_log_densities(x, a * means, factors)
    return torch.logsumexp(log_terms, dim=1)


def log_density_gaussian_fit(
    x: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor, a: float, s: float
) -> torch.Tensor:
    """log N(x; a m, a^2 C + s^2 I) at each row of x, for `score_gaussian_fit` (R-010).

    C may be singular; needs s > 0. Written with a log-determinant and a
    linear solve, not with the Cholesky route of `score_gaussian_fit`.
    """
    require_float64(x=x)
    d = x.shape[1]
    noised = a**2 * covariance + s**2 * torch.eye(d, dtype=torch.float64)
    diff = x - a * mean
    mahalanobis = (diff * torch.linalg.solve(noised, diff.T).T).sum(-1)
    return -0.5 * (d * math.log(2.0 * math.pi) + torch.logdet(noised) + mahalanobis)


def log_density_pure_noise(x: torch.Tensor, s: float) -> torch.Tensor:
    """log N(x; 0, s^2 I) at each row of x, for `score_pure_noise` (R-010)."""
    require_float64(x=x)
    d = x.shape[1]
    return -0.5 * (d * math.log(2.0 * math.pi * s**2) + x.pow(2).sum(-1) / s**2)
