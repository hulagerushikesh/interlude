"""Training by denoising score matching.

One step: take every training point x_0, pick a time t for it, add noise
x_t = a_t x_0 + s_t eps, ask the network to guess eps, and nudge the weights
to shrink the average squared miss

    loss = mean over points and coordinates of (eps_guess(x_t, t) - eps)^2,

that is, the mean of all n x d squared entries, as PyTorch's `nn.MSELoss()`
computes it in the authors' code (D-021, R-007). Until 17 Nov 2026 the loss
was summed over the d coordinates and averaged over points only, d times
larger; runs and checkpoints made before then used that older loss.

The function that minimises this loss exactly, over the fixed training set,
is the copying score (in its noise-guess form). That is why a network trained
for long enough copies.

Times are drawn as decision D-013 agreed by default: one of the DDPM steps,
evenly, converted to Interlude's time; steps 1 to 999 of the zero-based 1,000,
never step 0, as in the authors' code (`training_times`, D-020). The only other
choice is log-uniform between two times (`log_uniform_draw`, D-018). The optimiser's numbers are
still placeholders for the research track to fix before any real run. The
whole training set is used at every step with fresh noise, as in Bonnaire et
al., appendix B.
"""

import math
from collections.abc import Callable

import torch

from interlude.models.mlp import ScoreNet
from interlude.process.ddpm import (  # noqa: F401  (re-exported for callers)
    BETA_FIRST,
    BETA_LAST,
    DDPM_STEPS,
    ddpm_times,
    training_times,
)


def scales(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """a_t = exp(-t) and s_t = sqrt(1 - exp(-2t)) for a tensor of times.

    The same schedule as process/schedule.py, which works on one time at once.
    """
    return torch.exp(-t), torch.sqrt(-torch.expm1(-2.0 * t))


def draw_times(m: int, grid: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """m times, each one entry of `grid` picked evenly at random (float64)."""
    if grid.ndim != 1 or grid.numel() < 1:
        raise ValueError("grid must be a non-empty list of times")
    picks = torch.randint(0, grid.numel(), (m,), generator=generator)
    return grid.to(torch.float64)[picks]


# A time draw: given m and a random stream, returns m times (float64).
TimeDraw = Callable[[int, torch.Generator], torch.Tensor]


def grid_draw(grid: torch.Tensor) -> TimeDraw:
    """Each time is one entry of `grid`, picked evenly (`draw_times`)."""
    return lambda m, generator: draw_times(m, grid, generator)


def log_uniform_draw(t_low: float, t_high: float) -> TimeDraw:
    """Each time is exp(u) with u drawn evenly between log t_low and log t_high."""
    if not 0 < t_low < t_high:
        raise ValueError("need 0 < t_low < t_high")
    low, high = math.log(t_low), math.log(t_high)

    def draw(m: int, generator: torch.Generator) -> torch.Tensor:
        u = torch.rand(m, generator=generator, dtype=torch.float64)
        return torch.exp(low + (high - low) * u)

    return draw


def noise_guess_loss(
    model: ScoreNet, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
) -> torch.Tensor:
    """Mean over all n x d entries of (eps_guess(a_t x_0 + s_t eps, t) - eps)^2.

    Points and coordinates are averaged together, like `nn.MSELoss()` (D-021).
    """
    a, s = scales(t.to(torch.float64))
    x_t = (a[:, None] * x0 + s[:, None] * eps).to(x0.dtype)
    return (model(x_t, t) - eps).pow(2).mean()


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
    times: torch.Tensor | TimeDraw | None = None,
    first_step: int = 1,
    after_step: Callable[[int, float], None] | None = None,
) -> None:
    """Run training steps first_step .. first_step + steps - 1.

    `times` is either a grid of times, from which each point's time is picked
    evenly, or a time draw. By default it is DDPM steps 1 to 999 of
    `training_times`, as in the authors' code (D-020). All noise and all
    times come from `generator`.
    `after_step(step, loss)` is called after each step; it is where a caller saves checkpoints.
    """
    dtype = next(model.parameters()).dtype
    x0 = train_set.to(dtype)
    n, d = x0.shape
    if times is None:
        times = training_times()
    draw = grid_draw(times) if isinstance(times, torch.Tensor) else times
    for step in range(first_step, first_step + steps):
        # Times stay in double precision: the network turns them into DDPM
        # step numbers, and a whole step must give a whole number (D-020).
        t = draw(n, generator)
        eps = torch.randn(n, d, generator=generator, dtype=torch.float64).to(dtype)
        loss = noise_guess_loss(model, x0, t, eps)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if after_step is not None:
            after_step(step, loss.item())
