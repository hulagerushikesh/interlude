"""A small residual network that predicts the noise in a noised point.

The network takes a noised point x_t = a_t x_0 + s_t eps and the time t, and
outputs its guess of the noise eps. Its score is then

    score(x, t) = -eps_guess(x, t) / s_t,

because the score of the noised data is the average of -(x_t - a_t x_0) / s_t^2
= -eps / s_t over the clean points that could lie behind x_t (the same
identity as in sample/ode.py, `denoise`).

Shape: one layer in, a few residual blocks, one layer out. A residual block
adds a small correction to its input: h + f(h). The time enters as a short
list of waves of log t, so that both tiny and large times are told apart.

The size follows Bonnaire et al., arXiv 2505.17638, appendix B (three blocks
of width 128, about 10^5 parameters), as recorded in RELATED_WORK.md entry B1.
Their exact layer layout was not available in the parts read, so the
parameter count here (103,304 for d = 8) is close to theirs (102,024), not
equal.
"""

import math
from collections.abc import Callable

import torch
from torch import nn

from interlude.process.schedule import VPSchedule

TIME_WAVES = 8  # sines and cosines of log t at 8 frequencies: 16 time inputs


class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.second(torch.nn.functional.silu(self.first(torch.nn.functional.silu(h))))


class ScoreNet(nn.Module):
    """Guess of the noise eps from (x_t, t). Input (m, d) and (m,), output (m, d)."""

    def __init__(self, d: int, width: int = 128, blocks: int = 3) -> None:
        super().__init__()
        if d < 1 or width < 1 or blocks < 1:
            raise ValueError("d, width and blocks must be positive")
        self.d = d
        self.enter = nn.Linear(d + 2 * TIME_WAVES, width)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(blocks))
        self.leave = nn.Linear(width, d)
        frequencies = 2.0 ** torch.arange(TIME_WAVES, dtype=torch.float64) / 8.0
        self.frequencies: torch.Tensor
        self.register_buffer("frequencies", frequencies)

    def time_inputs(self, t: torch.Tensor) -> torch.Tensor:
        """sin and cos of (frequency x log t), frequencies 1/8, 1/4, ..., 16."""
        angles = torch.log(t)[:, None] * self.frequencies[None, :].to(t.dtype)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.enter(torch.cat([x, self.time_inputs(t)], dim=1))
        for block in self.blocks:
            h = block(h)
        return self.leave(torch.nn.functional.silu(h))


def build_score_net(
    d: int,
    generator: torch.Generator,
    width: int = 128,
    blocks: int = 3,
    dtype: torch.dtype = torch.float32,
) -> ScoreNet:
    """A network whose starting weights are fixed by the given random stream.

    PyTorch normally draws starting weights from one shared global stream,
    which would make them depend on whatever ran before. Here every weight and
    bias is redrawn from `generator`: uniform between -1/sqrt(k) and
    1/sqrt(k), where k is the number of inputs to that layer (PyTorch's own
    default range for a linear layer).
    """
    model = ScoreNet(d, width=width, blocks=blocks).to(dtype)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                bound = 1.0 / math.sqrt(module.in_features)
                for parameter in (module.weight, module.bias):
                    draw = torch.rand(parameter.shape, generator=generator, dtype=torch.float64)
                    parameter.copy_(((2.0 * draw - 1.0) * bound).to(dtype))
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def network_score(
    model: ScoreNet, schedule: VPSchedule
) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """The network's score as a function of (points, time), in double precision.

    The exact scores are in double precision, so the network's output is
    converted to match before any comparison.
    """
    dtype = next(model.parameters()).dtype

    def score(x: torch.Tensor, t: float) -> torch.Tensor:
        times = torch.full((x.shape[0],), t, dtype=dtype)
        with torch.no_grad():
            eps_guess = model(x.to(dtype), times)
        return -eps_guess.to(torch.float64) / schedule.s(t)

    return score
