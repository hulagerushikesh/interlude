"""Training by denoising score matching.

One step: take every training point x_0, pick a time t for it, add noise
x_t = a_t x_0 + s_t eps, ask the network to guess eps, and nudge the weights
to shrink the average squared miss

    loss = mean over points of |eps_guess(x_t, t) - eps|^2.

The function that minimises this loss exactly, over the fixed training set,
is the copying score (in its noise-guess form). That is why a network trained
for long enough copies.

Times are drawn as decision D-013 agreed: one of 1,000 DDPM steps, evenly,
converted to Interlude's time (see `ddpm_times`). The optimiser's numbers are
still placeholders for the research track to fix before any real run. The
whole training set is used at every step with fresh noise, as in Bonnaire et
al., appendix B.
"""

from collections.abc import Callable

import torch

from interlude.models.mlp import ScoreNet


def scales(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """a_t = exp(-t) and s_t = sqrt(1 - exp(-2t)) for a tensor of times.

    The same schedule as process/schedule.py, which works on one time at once.
    """
    return torch.exp(-t), torch.sqrt(-torch.expm1(-2.0 * t))


DDPM_STEPS = 1000
BETA_FIRST, BETA_LAST = 1e-4, 2e-2


def ddpm_times(
    steps: int = DDPM_STEPS, beta_first: float = BETA_FIRST, beta_last: float = BETA_LAST
) -> torch.Tensor:
    """The time t_k of each DDPM step k = 1 .. steps, in float64, increasing.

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


def draw_times(m: int, grid: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """m times, each one entry of `grid` picked evenly at random (float64)."""
    if grid.ndim != 1 or grid.numel() < 1:
        raise ValueError("grid must be a non-empty list of times")
    picks = torch.randint(0, grid.numel(), (m,), generator=generator)
    return grid.to(torch.float64)[picks]


def noise_guess_loss(
    model: ScoreNet, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
) -> torch.Tensor:
    """Mean over points of |eps_guess(a_t x_0 + s_t eps, t) - eps|^2."""
    a, s = scales(t)
    x_t = a[:, None] * x0 + s[:, None] * eps
    return (model(x_t, t) - eps).pow(2).sum(dim=1).mean()


def log_spaced_steps(last: int, count: int) -> list[int]:
    """About `count` step numbers from 1 to `last`, evenly spaced on a log scale.

    Rounding to whole steps makes early ones collide, so duplicates are
    dropped and the list can be shorter than `count`.
    """
    if last < 1 or count < 2:
        raise ValueError("need last >= 1 and count >= 2")
    raw = (last ** (k / (count - 1)) for k in range(count))
    return sorted({min(last, max(1, round(value))) for value in raw})


def train(
    model: ScoreNet,
    train_set: torch.Tensor,
    optimiser: torch.optim.Optimizer,
    steps: int,
    generator: torch.Generator,
    grid: torch.Tensor | None = None,
    first_step: int = 1,
    after_step: Callable[[int, float], None] | None = None,
) -> None:
    """Run training steps first_step .. first_step + steps - 1.

    Each point's time is drawn evenly from `grid`, by default the 1,000 DDPM
    step times of `ddpm_times`. All noise and all times come from `generator`.
    `after_step(step, loss)` is called after each step; it is where a caller saves checkpoints.
    """
    dtype = next(model.parameters()).dtype
    x0 = train_set.to(dtype)
    n, d = x0.shape
    times = ddpm_times() if grid is None else grid
    for step in range(first_step, first_step + steps):
        t = draw_times(n, times, generator).to(dtype)
        eps = torch.randn(n, d, generator=generator, dtype=torch.float64).to(dtype)
        loss = noise_guess_loss(model, x0, t, eps)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if after_step is not None:
            after_step(step, loss.item())
