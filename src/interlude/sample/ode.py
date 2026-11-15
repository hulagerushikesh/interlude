"""The probability-flow ODE sampler.

Noising (see process/schedule.py) moves points by dx = -x dt + sqrt(2) dB.
Write p_t for the density of the noised points at time t. Its change in time
is given by the Fokker-Planck equation of that process,

    d p_t / dt = div(x p_t) + laplacian(p_t).

Because laplacian(p) = div(p * grad log p), the right-hand side equals
-div(v p_t) with the velocity field

    v(x, t) = -x - score(x, t),        score = grad log p_t.

So points that simply move with velocity v, with no randomness, have exactly
the same density p_t at every time as the noised points do. (Derived here, in
the three lines above. Checked numerically in tests/test_sampler.py against a
case with a known answer.) This is the probability-flow ODE:

    dx/dt = -x - score(x, t).

Sampling runs it backwards: start from points distributed as p_T at a large
time T, where p_T is close to a standard Gaussian, and follow the ODE down to
a small time. The points then follow the distribution whose score was used.

With the true score that is the data distribution. With the copying score it
is the training set itself: the arrows lead onto training points.
"""

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import torch

# A score: takes points (m, d) and a time t, returns arrows (m, d).
ScoreFn = Callable[[torch.Tensor, float], torch.Tensor]


def time_grid(t_start: float, t_end: float, steps: int) -> list[float]:
    """Times from t_start down to t_end, each a fixed fraction of the one before.

    Scores grow like 1/s_t^2, about 1/(2t) for small t, so the ODE changes
    fastest near t = 0. Shrinking the step in proportion to t keeps
    (step size) x (rate of change) roughly constant along the way.
    """
    if not (math.isfinite(t_start) and math.isfinite(t_end)) or not t_start > t_end > 0:
        raise ValueError("need t_start > t_end > 0")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    ratio = (t_end / t_start) ** (1.0 / steps)
    times = [t_start * ratio**k for k in range(steps)]
    times.append(t_end)  # exact, not the rounded power
    return times


def with_times(grid: Sequence[float], extra: Sequence[float]) -> list[float]:
    """The decreasing grid with the times in `extra` added, so the sampler passes them exactly.

    A grid time within a relative 1e-9 of an extra time is replaced by it,
    so that no step is vanishingly short. Every extra time must lie between
    the grid's first and last times.
    """
    first, last = grid[0], grid[-1]
    if any(not last <= t <= first for t in extra):
        raise ValueError("every extra time must lie between the grid's first and last times")
    kept = [t for t in grid if all(abs(t - e) > 1e-9 * e for e in extra)]
    return sorted({*kept, *extra}, reverse=True)


def velocity(score: ScoreFn, x: torch.Tensor, t: float) -> torch.Tensor:
    """The probability-flow velocity v(x, t) = -x - score(x, t)."""
    return -x - score(x, t)


def sample_ode(score: ScoreFn, x_start: torch.Tensor, times: Sequence[float]) -> torch.Tensor:
    """Follow the probability-flow ODE from times[0] down to times[-1].

    `x_start` holds points distributed as the noised distribution at times[0].
    Uses Heun's method: take a trial step with the velocity at the start, then
    redo the step with the average of the velocities at the start and at the
    trial end. Its error per step shrinks with the cube of the step size.
    """
    x, _ = sample_ode_keeping(score, x_start, times, keep=())
    return x


def sample_ode_keeping(
    score: ScoreFn, x_start: torch.Tensor, times: Sequence[float], keep: Sequence[float]
) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """`sample_ode`, also returning the points as they were at each time in `keep`.

    Every time in `keep` must be one of `times` (see `with_times`).
    """
    if len(times) < 2 or any(later >= earlier for earlier, later in pairwise(times)):
        raise ValueError("times must be strictly decreasing and have at least two entries")
    if times[-1] <= 0:
        raise ValueError("the last time must be positive: scores are undefined at t = 0")
    missing = set(keep) - set(times)
    if missing:
        raise ValueError(f"times to keep are not on the grid: {sorted(missing)}")
    wanted = set(keep)
    x = x_start
    kept: dict[float, torch.Tensor] = {}
    if times[0] in wanted:
        kept[times[0]] = x
    with torch.no_grad():
        for t_now, t_next in pairwise(times):
            dt = t_next - t_now  # negative: we move backwards in time
            v_now = velocity(score, x, t_now)
            trial = x + dt * v_now
            v_next = velocity(score, trial, t_next)
            x = x + dt * 0.5 * (v_now + v_next)
            if t_next in wanted:
                kept[t_next] = x
    return x, kept


def denoise(x: torch.Tensor, score_at_x: torch.Tensor, a: float, s: float) -> torch.Tensor:
    """Best guess of the clean point behind each noised point (Tweedie's formula).

    For x_t = a x_0 + s eps, the average clean point given x_t is

        E[x_0 | x_t] = (x_t + s^2 score(x_t)) / a.

    (Derived: score(x_t) = E[-(x_t - a x_0) / s^2 | x_t], because the noised
    density is an average of Gaussians N(a x_0, s^2 I) over x_0; solve for
    E[x_0 | x_t].) Used once, at the end of sampling, to remove the last
    remaining noise of size s.
    """
    if a <= 0:
        raise ValueError("a must be positive")
    return (x + s**2 * score_at_x) / a
