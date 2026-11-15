"""The 1,000-step DDPM schedule, as times on Interlude's clock, and the step number of a time.

Lives here, apart from the training loop, because the network uses it too:
its time code is a table indexed by the DDPM step (models/mlp.py, D-020).
"""

import torch

DDPM_STEPS = 1000
BETA_FIRST, BETA_LAST = 1e-4, 2e-2


def ddpm_times(
    steps: int = DDPM_STEPS, beta_first: float = BETA_FIRST, beta_last: float = BETA_LAST
) -> torch.Tensor:
    """The time of each DDPM step, in float64, increasing.

    Entry k (zero-based, k = 0 .. steps - 1, the authors' indexing of abar)
    is the time after k + 1 noise steps.

    The noise rate beta_k rises evenly from beta_first to beta_last. The share
    of signal left after step k is abar_k = (1 - beta_1)(1 - beta_2)...(1 - beta_k),
    and t_k = -1/2 log abar_k, so that a_t = exp(-t) = sqrt(abar_k) as in
    process/schedule.py. Source: Bonnaire et al., arXiv 2505.17638, appendix
    A.1 and eq. 21; agreed for training in decision D-013.

    log abar_k is summed as log1p(-beta) because 1 - beta loses digits when
    beta is tiny.
    """
    if steps < 2 or not 0 < beta_first < beta_last < 1:
        raise ValueError("need steps >= 2 and 0 < beta_first < beta_last < 1")
    beta = torch.linspace(beta_first, beta_last, steps, dtype=torch.float64)
    return -0.5 * torch.cumsum(torch.log1p(-beta), dim=0)


def training_times() -> torch.Tensor:
    """The times training draws from: zero-based DDPM steps 1 to 999, never step 0.

    Source: the authors' code draws `torch.randint(low=1, high=1000)` (read in
    RELATED_WORK.md B1, "Added 15 Nov"; R-006 d, D-020).
    """
    return ddpm_times()[1:]


def step_of_time(t: torch.Tensor, grid: torch.Tensor | None = None) -> torch.Tensor:
    """The zero-based DDPM step k at each time t, fractional between steps, float64.

    Entry k of `grid` (default `ddpm_times()`) is step k, so a time on the grid
    gives a whole k exactly. Between steps k and k + 1, k grows in proportion
    to t; since t = -1/2 log abar, that is the same as inverting
    abar_k = exp(-2t) with log abar straight between neighbouring steps (an
    inference: the authors' sampler only uses whole steps; R-006 c).
    Times outside the grid have no step and are refused.
    """
    steps = ddpm_times() if grid is None else grid
    t = t.to(torch.float64)
    if bool(((t < steps[0]) | (t > steps[-1])).any()):
        raise ValueError(
            f"time outside the DDPM steps ({steps[0].item():.3g} to {steps[-1].item():.3g})"
        )
    below = torch.searchsorted(steps, t, right=True) - 1
    below = below.clamp(0, steps.numel() - 2)
    low, high = steps[below], steps[below + 1]
    return below.to(torch.float64) + (t - low) / (high - low)
