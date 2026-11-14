"""Training by denoising score matching.

One step: take every training point x_0, pick a time t for it, add noise
x_t = a_t x_0 + s_t eps, ask the network to guess eps, and nudge the weights
to shrink the average squared miss

    loss = mean over points of |eps_guess(x_t, t) - eps|^2.

The function that minimises this loss exactly, over the fixed training set,
is the copying score (in its noise-guess form). That is why a network trained
for long enough copies.

Two settings here are placeholders, chosen so that speed can be measured, and
are the research track's to fix before any real run: how times are drawn
(log-uniform between t_min and t_max) and the optimiser's numbers. The whole
training set is used at every step with fresh noise, as in Bonnaire et al.,
appendix B.
"""

import math
from collections.abc import Callable

import torch

from interlude.models.mlp import ScoreNet


def scales(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """a_t = exp(-t) and s_t = sqrt(1 - exp(-2t)) for a tensor of times.

    The same schedule as process/schedule.py, which works on one time at once.
    """
    return torch.exp(-t), torch.sqrt(-torch.expm1(-2.0 * t))


def draw_times(m: int, t_min: float, t_max: float, generator: torch.Generator) -> torch.Tensor:
    """m times whose logarithm is uniform between log t_min and log t_max (float64)."""
    if not 0 < t_min < t_max:
        raise ValueError("need 0 < t_min < t_max")
    u = torch.rand(m, generator=generator, dtype=torch.float64)
    return torch.exp(math.log(t_min) + u * (math.log(t_max) - math.log(t_min)))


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
    t_min: float,
    t_max: float,
    first_step: int = 1,
    after_step: Callable[[int, float], None] | None = None,
) -> None:
    """Run training steps first_step .. first_step + steps - 1.

    All noise and all times come from `generator`. `after_step(step, loss)` is
    called after each step; it is where a caller saves checkpoints.
    """
    dtype = next(model.parameters()).dtype
    x0 = train_set.to(dtype)
    n, d = x0.shape
    for step in range(first_step, first_step + steps):
        t = draw_times(n, t_min, t_max, generator).to(dtype)
        eps = torch.randn(n, d, generator=generator, dtype=torch.float64).to(dtype)
        loss = noise_guess_loss(model, x0, t, eps)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if after_step is not None:
            after_step(step, loss.item())
