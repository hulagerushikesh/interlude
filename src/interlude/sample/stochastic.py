"""A sampler with fresh noise at every step, beside the ODE one (request R-009, D-030).

Noising from time u to a later time t, for the schedule of process/schedule.py,
is one Gaussian step (derived here: a_t = a_u r and the process forgets its past):

    x_t = r x_u + sigma z,    r = a_t / a_u = exp(-(t - u)),    sigma^2 = 1 - r^2.

If the clean point x_0 were known, x_u given both x_t and x_0 would be Gaussian.
Multiply the density of x_u given x_0, N(a_u x_0, s_u^2 I), by the density of
x_t given x_u, N(r x_u, sigma^2 I), and complete the square. The precisions add,

    1/v = 1/s_u^2 + r^2/sigma^2 = s_t^2 / (s_u^2 sigma^2),

because r^2 s_u^2 + sigma^2 = s_t^2, so

    v    = s_u^2 sigma^2 / s_t^2,
    mean = v (a_u x_0 / s_u^2 + r x_t / sigma^2)
         = (a_u sigma^2 x_0 + r s_u^2 x_t) / s_t^2.

(Derived here; this is the posterior step of DDPM sampling written for our
schedule. Checked numerically in tests/test_stochastic_sampler.py.)

Sampling does not know x_0, so it uses the best guess E[x_0 | x_t] that the
score gives (`denoise`, Tweedie's formula). One backward step is then

    x_u = mean(guess, x_t) + sqrt(v) z,    z a fresh standard Gaussian.

As the steps shrink this becomes the reverse-time equation
dx = (-x - 2 score) dt + sqrt(2) dB run backwards (derived here by expanding
mean and v to first order in t - u), which has the same noised densities as the
probability-flow ODE. So with an exact score both samplers draw from the same
distribution. With a network's score, which is not exactly the score of any
noising process, they need not agree, and that is the reason to have both.

With the copying score the last guesses settle on one training point, so the
samples end on training points, as with the ODE.
"""

import math
from collections.abc import Sequence
from itertools import pairwise

import torch

from interlude.process.schedule import VPSchedule
from interlude.sample.ode import ScoreFn, denoise


def backward_step(
    x: torch.Tensor, clean: torch.Tensor, t: float, u: float, schedule: VPSchedule
) -> tuple[torch.Tensor, float]:
    """Mean and standard deviation of x_u given x_t = x and x_0 = clean, for u < t."""
    r = math.exp(-(t - u))
    sigma2 = -math.expm1(-2.0 * (t - u))
    s_t2, s_u2 = schedule.s(t) ** 2, schedule.s(u) ** 2
    mean = (schedule.a(u) * sigma2 * clean + r * s_u2 * x) / s_t2
    return mean, math.sqrt(s_u2 * sigma2 / s_t2)


def sample_stochastic(
    score: ScoreFn,
    x_start: torch.Tensor,
    times: Sequence[float],
    generator: torch.Generator,
) -> torch.Tensor:
    """Samples from times[0] down to times[-1], then the final best guess of the clean point.

    `x_start` holds points distributed as the noised distribution at times[0].
    All the noise comes from `generator`. One score call per step.
    """
    if len(times) < 2 or any(later >= earlier for earlier, later in pairwise(times)):
        raise ValueError("times must be strictly decreasing and have at least two entries")
    if times[-1] <= 0:
        raise ValueError("the last time must be positive: scores are undefined at t = 0")
    schedule = VPSchedule()
    x = x_start
    with torch.no_grad():
        for t, u in pairwise(times):
            clean = denoise(x, score(x, t), schedule.a(t), schedule.s(t))
            mean, spread = backward_step(x, clean, t, u, schedule)
            x = mean + spread * torch.randn(x.shape, generator=generator, dtype=x.dtype)
        end = times[-1]
        return denoise(x, score(x, end), schedule.a(end), schedule.s(end))
