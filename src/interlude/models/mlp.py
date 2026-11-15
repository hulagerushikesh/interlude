"""A small residual network that predicts the noise in a noised point.

The network takes a noised point x_t = a_t x_0 + s_t eps and the time t, and
outputs its guess of the noise eps. Its score is then

    score(x, t) = -eps_guess(x, t) / s_t,

because the score of the noised data is the average of -(x_t - a_t x_0) / s_t^2
= -eps / s_t over the clean points that could lie behind x_t (the same
identity as in sample/ode.py, `denoise`).

Layout, following Bonnaire et al., arXiv 2505.17638, appendix B.1 and Fig. 8,
as recorded in RELATED_WORK.md entry B1 (decision D-015):

    h = enter(x)                                  one layer, d -> W
    for each of the 3 blocks:
        h = h + time_code(t)                      fixed waves, no weights
        h = LayerNorm(h + second(silu(first(h))))  two layers, skip, norm
    eps_guess = leave(h)                          one layer, W -> d

Parameter count: enter W*d + W, each block 2(W^2 + W) for its layers and 2W
for its norm, leave W*d + d. With 3 blocks that is W(2d + 13) + d + 6W^2,
the paper's formula (102,024 for d = 8, W = 128).

The record says the time code is "sinusoidal" and "added to the first feature
of each block" and the count leaves no room for learned time weights, so the
code here is W fixed waves added to the block's input. Which function of t
feeds the waves, where the activation sits and which activation is used are
not in the record; the choices below are this project's (D-015).
"""

import math
from collections.abc import Callable

import torch
from torch import nn

from interlude.process.schedule import VPSchedule

# The waves are sines and cosines of (frequency x log t). log t is used because
# training times run from about 5e-5 to about 5 (D-013), five orders of
# magnitude. Frequencies run geometrically from LOW to HIGH.
LOW_FREQUENCY, HIGH_FREQUENCY = 1.0 / 8.0, 16.0


def paper_parameter_count(d: int, width: int) -> int:
    """W(2d + 13) + d + 6W^2: Bonnaire et al. appendix B.1, for three blocks."""
    return width * (2 * d + 13) + d + 6 * width**2


class ResidualBlock(nn.Module):
    """h -> LayerNorm(h + second(silu(first(h)))), after the time code is added."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h: torch.Tensor, time_code: torch.Tensor) -> torch.Tensor:
        h = h + time_code
        return self.norm(h + self.second(torch.nn.functional.silu(self.first(h))))


class ScoreNet(nn.Module):
    """Guess of the noise eps from (x_t, t). Input (m, d) and (m,), output (m, d)."""

    def __init__(self, d: int, width: int = 128, blocks: int = 3) -> None:
        super().__init__()
        if d < 1 or width < 2 or blocks < 1:
            raise ValueError("need d >= 1, width >= 2 and blocks >= 1")
        if width % 2:
            raise ValueError("width must be even: the time code is half sines, half cosines")
        self.d = d
        self.enter = nn.Linear(d, width)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(blocks))
        self.leave = nn.Linear(width, d)
        waves = width // 2
        ratio = HIGH_FREQUENCY / LOW_FREQUENCY
        exponents = torch.arange(waves, dtype=torch.float64) / max(waves - 1, 1)
        frequencies = LOW_FREQUENCY * ratio**exponents
        self.frequencies: torch.Tensor
        self.register_buffer("frequencies", frequencies)

    def time_code(self, t: torch.Tensor) -> torch.Tensor:
        """sin and cos of (frequency x log t); shape (m, width)."""
        angles = torch.log(t)[:, None] * self.frequencies[None, :].to(t.dtype)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        code = self.time_code(t)
        h = self.enter(x)
        for block in self.blocks:
            h = block(h, code)
        return self.leave(h)


def build_score_net(
    d: int,
    generator: torch.Generator,
    width: int = 128,
    blocks: int = 3,
    dtype: torch.dtype = torch.float32,
) -> ScoreNet:
    """A network whose starting weights are fixed by the given random stream.

    PyTorch normally draws starting weights from one shared global stream,
    which would make them depend on whatever ran before. Here every linear
    layer's weight and bias is redrawn from `generator`: uniform between
    -1/sqrt(k) and 1/sqrt(k), where k is the number of inputs to that layer
    (PyTorch's own default range for a linear layer). Layer norms keep
    PyTorch's fixed start (scale 1, shift 0), which uses no randomness.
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
