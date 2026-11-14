"""The variance-preserving noise schedule.

The noising process (spec section 4.2) is

    x_t = a_t x_0 + s_t eps,

where x_0 is a clean data point, eps is a standard Gaussian vector, a_t says
how much of the data is left at time t and s_t how much noise has been added.

This schedule is the Ornstein-Uhlenbeck process dx = -x dt + sqrt(2) dB, for
which

    a_t = exp(-t),    s_t = sqrt(1 - exp(-2t)),

so that a_t^2 + s_t^2 = 1 ("variance preserving"). Source: Bonnaire et al.,
arXiv 2505.17638, eq. (1) with Delta_t = 1 - exp(-2t); the same process is
used by Biroli et al., arXiv 2402.18491, eq. (1).
"""

import math

import torch


class VPSchedule:
    """a_t = exp(-t) and s_t = sqrt(1 - exp(-2t)) for time t >= 0."""

    def a(self, t: float) -> float:
        """Signal scale a_t = exp(-t)."""
        self._check(t)
        return math.exp(-t)

    def s(self, t: float) -> float:
        """Noise scale s_t = sqrt(1 - exp(-2t)).

        Computed as sqrt(-expm1(-2t)) because 1 - exp(-2t) loses digits when t
        is tiny, and tiny t is where the copying score is most delicate.
        """
        self._check(t)
        return math.sqrt(-math.expm1(-2.0 * t))

    def noise(self, x0: torch.Tensor, t: float, generator: torch.Generator) -> torch.Tensor:
        """Draw x_t = a_t x_0 + s_t eps for each row of x0."""
        eps = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
        return self.a(t) * x0 + self.s(t) * eps

    @staticmethod
    def _check(t: float) -> None:
        if not math.isfinite(t) or t < 0:
            raise ValueError(f"time must be finite and non-negative, got {t}")
