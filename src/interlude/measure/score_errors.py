"""Score errors at one noise level on one set of points (decision D-018, request R-001).

Three scores are compared at the same points x_t: the network's, the true
score and the copying score (spec section 4.2). Every error is

    s_t^2 * (1/P) sum_j |score_A(x_j) - score_B(x_j)|^2 / d,

over the P points. Why s_t^2: the network guesses the noise eps, and its score
is -eps_guess / s_t, so s_t^2 |score error|^2 = |noise-guess error|^2, which
stays of order 1 at every noise level (derived here, from x_t = a_t x_0 + s_t eps).
Why / d: it puts d = 8 and d = 32 on one scale.

- err_true: network against true score.
- err_copy: network against copying score.
- gap: copying against true score. It needs no network.
- rho: position rho of HYPOTHESES.md, how far the network has moved from the
  true score towards the copying score,

      rho = sum_j (net - true) . (copy - true) / sum_j |copy - true|^2,

  a ratio of sums, not a mean of ratios, so single points where copy and true
  nearly agree cannot dominate it. rho = 0 for the true score, 1 for the
  copying score.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ScoreErrors:
    err_true: float
    err_copy: float
    gap: float
    rho: float | None  # missing when the copying and true scores agree at every point


def score_errors(
    network: torch.Tensor, true: torch.Tensor, copying: torch.Tensor, s: float
) -> ScoreErrors:
    """The four numbers above from the three scores at the same P points, each (P, d)."""
    if not network.shape == true.shape == copying.shape or network.ndim != 2:
        raise ValueError("the three scores must all be (P, d) at the same points")
    if s <= 0:
        raise ValueError("s must be positive")
    d = network.shape[1]

    def scaled(difference: torch.Tensor) -> float:
        return s**2 * difference.pow(2).sum(dim=1).mean().item() / d

    towards_copy = copying - true
    spread = towards_copy.pow(2).sum().item()
    rho = ((network - true) * towards_copy).sum().item() / spread if spread > 0 else None
    return ScoreErrors(
        err_true=scaled(network - true),
        err_copy=scaled(network - copying),
        gap=scaled(towards_copy),
        rho=rho,
    )


def score_times(t_low: float, t_high: float, levels: int) -> list[float]:
    """`levels` times from t_low to t_high, evenly spaced in log t, ends exact."""
    if not 0 < t_low < t_high or levels < 2:
        raise ValueError("need 0 < t_low < t_high and levels >= 2")
    ratio = t_high / t_low
    middle = [t_low * ratio ** (k / (levels - 1)) for k in range(1, levels - 1)]
    return [t_low, *middle, t_high]
