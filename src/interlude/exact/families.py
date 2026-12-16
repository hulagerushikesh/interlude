"""Families 2, 3 and 4 of hypothesis H1, and the M1 relabelling of family 1.

H1 (`docs/research/H1_PLAN.md`, section 2) compares the network's score with
"families": formula scores with one knob, which equal the copying score at one
end of the knob. Family 1, the blurred training set, is `score_smoothed` in
`scores.py`. This module adds the other three (request R-008).

Notation, as everywhere in the project: x_t = a x_0 + s eps with a = a_t,
s = s_t and a^2 + s^2 = 1 (variance preserving, "VP"). The training set is
x_1, ..., x_n, and the copying score is

    copy(x; a, s) = (a sum_i r_i(x) x_i - x) / s^2,
    r_i(x) proportional to exp(-|x - a x_i|^2 / (2 s^2)).

The three papers write their formulas for a process without the shrinking
factor a ("variance exploding", VE): y = x_0 + sigma eps. Every VP formula
below comes from one change of variables, derived here:

    x_t = a x_0 + s eps = a (x_0 + (s / a) eps),

so x_t / a is a VE point at noise sigma = s / a. A density p_VE(y) becomes
p_VP(x) = a^(-d) p_VE(x / a), and its score becomes

    score_VP(x) = (1 / a) score_VE(x / a).                          (VE->VP)

Every formula here is tested in tests/test_exact_families.py against automatic
differentiation of a log density, or (family 2) against independent
numerical routes, before any use (CLAUDE.md, mathematics).
"""

import math

import torch

from interlude.exact.densities import require_float64
from interlude.exact.fitting import FittedMixture
from interlude.exact.scores import score_copying
from interlude.seeding import generator_for

# Points are scored in blocks of this many rows so that memory stays near
# (block * K * d) numbers however many points are asked for.
BLOCK = 128


# Family 2: the copying score averaged over nearby positions


def smoothing_draws(count: int, d: int, seed: int) -> torch.Tensor:
    """Standard Gaussian draws u_1, ..., u_count in d dimensions, in +/- pairs.

    The second half is the first half with signs flipped ("antithetic"
    pairs), so the draws average to exactly zero. That removes the largest
    part of the random error of the average in `score_copying_smoothed`.
    The stream is generator_for(seed, "family2-draws").
    """
    if count < 2 or count % 2:
        raise ValueError(f"count must be an even number of at least 2, got {count}")
    half = torch.randn(
        count // 2, d, generator=generator_for(seed, "family2-draws"), dtype=torch.float64
    )
    return torch.cat([half, -half])


def score_copying_smoothed(
    x: torch.Tensor,
    train: torch.Tensor,
    a: float,
    s: float,
    h: float,
    draws: torch.Tensor,
) -> torch.Tensor:
    """Family 2: the copying score averaged over a Gaussian blob of positions, shape (m, d).

    Source (cited): Gabriel, Ged, Han Veiga, Schertzer, arXiv 2505.22841,
    section 4, the "mollified score" K * s_t^N (x) = integral K(x, y) s_t^N(y) dy,
    with a Gaussian kernel K = G_h in section 5.2. It is the score of their
    LED-KDE density (Definition 1), exp[K * log(G_t * p_0^N)] / Z, which
    averages the log density over positions rather than the density itself.
    Their process is Brownian motion with no drift (VE, eq. 1), and their
    G_h has variance h. Here h is a width (standard deviation), as for
    family 1, so that the two knobs are in the same units.

    VP form (derived here). In VE units, with u a standard Gaussian vector,
    the family is score_VE_h(y) = E_u[score_VE(y + h u)]. By (VE->VP),

        score_h(x) = (1/a) E_u[score_VE(x/a + h u)]
                   = E_u[(1/a) score_VE((x + a h u) / a)]
                   = E_u[copy(x + a h u; a, s)],

    so in x_t space the blob has width a h: h is measured in clean-data
    units, like family 1's blur. (Because H1 fits h separately at each noise
    level, measuring the blob in x_t units instead would give the same set
    of scores with h relabelled by a factor a; decision D-027.) It is also
    the gradient of the VP LED-KDE log density E_u[log p_copy(x + a h u)],
    up to a constant.

    No closed form is known (the paper gives none), so the average over u is
    taken over the given draws (shape (D, d), from `smoothing_draws`):

        score_h(x) ~ (1/D) sum_k copy(x + a h u_k; a, s).

    h = 0 gives the copying score exactly, for any draws.
    """
    require_float64(x=x, train=train, draws=draws)
    if h < 0:
        raise ValueError(f"width h must be non-negative, got {h}")
    if draws.ndim != 2 or draws.shape[1] != x.shape[1]:
        raise ValueError("draws must have shape (D, d) with the points' dimension d")
    if h == 0:
        return score_copying(x, train, a, s)
    total = torch.zeros_like(x)
    for u in draws:
        total += score_copying(x + a * h * u, train, a, s)
    return total / draws.shape[0]


# Family 3: the copying score with tempered weights


def score_tempered(
    x: torch.Tensor, train: torch.Tensor, a: float, s: float, temperature: float
) -> torch.Tensor:
    """Family 3: the copying score with its weights tempered by T, shape (m, d).

    Source (cited): Zhou, Zhang, Wright, arXiv 2601.19285, section 3.2. Their
    weights are w_j(x; T) = exp(f_j / T) / sum_l exp(f_l / T), with
    f_j = -(d - 2) ln sigma_j - |x - mu_j|^2 / (2 sigma_j^2) (section 3.1), and
    T = 1 gives back their eq. 5. Their process is VE; their centres mu_j
    are the training points, each with its own best noise shell sigma_j.

    Single noise level (derived here). In our setting every training point
    has the same noise s / a at time t, so the ln sigma term is the same for
    every j and cancels in the ratio. What is left is a softmax of
    -|x/a - x_j|^2 / (2 T (s/a)^2) = -|x - a x_j|^2 / (2 T s^2).

    VP form (derived here, by (VE->VP), with the paper's score
    -sum_j w_j (y - x_j) / sigma^2 kept as it is and only the weights
    tempered):

        score_T(x) = (a sum_i r_i^T(x) x_i - x) / s^2,
        r_i^T(x) proportional to exp(-|x - a x_i|^2 / (2 T s^2)).

    T = 1 is the copying score. T > 1 spreads the weight over more training
    points (the paper's direction); T < 1 sharpens it towards the nearest one.

    It is a gradient (derived here; the paper calls it a "smoothed proxy",
    section 4.2): score_T(x) = T grad log sum_i exp(-|x - a x_i|^2 / (2 T s^2)).
    So it equals T times family 1's score at the blur width with
    a^2 h^2 + s^2 = T s^2, when T >= 1.
    """
    require_float64(x=x, train=train)
    if temperature <= 0:
        raise ValueError(f"temperature T must be positive, got {temperature}")
    if s <= 0:
        raise ValueError("the tempered score needs s > 0: with no noise it is undefined")
    squared = (x[:, None, :] - a * train[None, :, :]).pow(2).sum(-1)
    responsibilities = torch.softmax(-squared / (2.0 * temperature * s**2), dim=1)
    return (a * responsibilities @ train - x) / s**2


# Family 4: the true-score formula applied to a fitted mixture


def score_fitted_mixture(
    x: torch.Tensor, fitted: FittedMixture, a: float, s: float
) -> torch.Tensor:
    """Family 4: the score of a fitted K-component mixture, noised, shape (m, d).

    Source (cited): Wang and Vastola, arXiv 2412.09726, eqs. 7 and 8, VE form:
    s(x, sigma) = sum_i w_i(x, sigma) (sigma^2 I + Sigma_i)^(-1) (mu_i - x), with
    w_i proportional to pi_i N(x; mu_i, sigma^2 I + Sigma_i). The mixture is
    fitted to the training set as in their appendix A.5 (`fit_mixture`).

    VP form (derived here). If x_0 ~ N(mu_k, Sigma_k) then
    x_t = a x_0 + s eps ~ N(a mu_k, C_k) with C_k = a^2 Sigma_k + s^2 I, so

        score(x) = - sum_k r_k(x) C_k^(-1) (x - a mu_k),
        r_k(x) proportional to pi_k N(x; a mu_k, C_k).

    This is the same formula as `score_true` (spec section 4.2), and is the
    paper's eq. 7 after (VE->VP) with sigma = s / a. It is written again here
    because a fitted covariance may be singular (a cluster of one point has
    none), which `GaussianMixture` rightly refuses, and because K can be in
    the thousands, where solving with each C_k for every point at once would
    need gigabytes. Here each C_k is inverted once.

    With K = n, one point per cluster, the weights are 1/n, the means are the
    training points and the covariances are zero, so C_k = s^2 I and this is
    exactly the copying score.
    """
    require_float64(x=x)
    if s <= 0:
        raise ValueError("the mixture score needs s > 0 when a covariance may be singular")
    m, d = x.shape
    covariances = a**2 * fitted.covariances + s**2 * torch.eye(d, dtype=torch.float64)
    factors = torch.linalg.cholesky(covariances)
    precisions = torch.cholesky_inverse(factors)
    log_det = 2.0 * torch.log(torch.diagonal(factors, dim1=-2, dim2=-1)).sum(-1)
    log_prefactor = torch.log(fitted.weights) - 0.5 * (d * math.log(2.0 * math.pi) + log_det)
    means = a * fitted.means
    out = torch.empty_like(x)
    for start in range(0, m, BLOCK):
        block = x[start : start + BLOCK]
        diff = block[:, None, :] - means[None, :, :]
        solved = torch.einsum("kij,mkj->mki", precisions, diff)
        log_terms = log_prefactor[None, :] - 0.5 * (diff * solved).sum(-1)
        responsibilities = torch.softmax(log_terms, dim=1)
        out[start : start + BLOCK] = -(responsibilities.unsqueeze(-1) * solved).sum(dim=1)
    return out


# Item M1: family 1 is the copying score at a higher noise level


def copying_level_for_blur(a: float, s: float, h: float) -> tuple[float, float, float]:
    """The noise level (a', s') and scale c at which blur h equals copying (item M1).

    Statement (derived in `docs/research/G0_RECOMMENDATION.md`, item M1;
    cited for VE in Adaloglou et al., arXiv 2411.10257, section 3):

        score_smoothed(x; a, s, h) = c * score_copying(c x; a', s'),
        a'^2 = 1 / (1 + h^2 + s^2 / a^2),   s'^2 = 1 - a'^2,   c = a' / a.

    Check (derived here): the blurred, noised training set is the mixture of
    N(a x_i, v I) with v = a^2 h^2 + s^2. If x has that law, c x has the law
    N(c a x_i, c^2 v I) = N(a' x_i, c^2 v I), and
    c^2 v = a'^2 (h^2 + s^2 / a^2) = 1 - a'^2 = s'^2. So the blurred density is
    c^d times the copying density at (c x; a', s'), and taking the gradient of
    the log gives the line above.

    s'^2 is computed as q / (1 + q) with q = h^2 + s^2 / a^2, which keeps its
    digits when s'^2 is small.
    """
    if a <= 0 or s < 0 or h < 0:
        raise ValueError("need a > 0, s >= 0 and h >= 0")
    q = h**2 + (s / a) ** 2
    if q <= 0:
        raise ValueError("with no noise and no blur there is no matching noise level")
    a_prime = 1.0 / math.sqrt(1.0 + q)
    s_prime = math.sqrt(q / (1.0 + q))
    return a_prime, s_prime, a_prime / a
