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
