"""A small residual network that predicts the noise in a noised point.

The network takes a noised point x_t = a_t x_0 + s_t eps and the time t, and
outputs its guess of the noise eps. Its score is then

    score(x, t) = -eps_guess(x, t) / s_t,

because the score of the noised data is the average of -(x_t - a_t x_0) / s_t^2
= -eps / s_t over the clean points that could lie behind x_t (the same
identity as in sample/ode.py, `denoise`).

Layout, following Bonnaire et al., arXiv 2505.17638, appendix B.1 and Fig. 8,
and the authors' code (`TinyModels.SimpleTimeModel`), as recorded in
RELATED_WORK.md entry B1 (decisions D-015 and D-020):

    h = enter(x)                                          one layer, d -> W
    for each of the 3 blocks:
        h = LayerNorm(h + second(gelu(first(h + code(t)))))  skip without the code
    eps_guess = leave(h)                                  one layer, W -> d

Parameter count: enter W*d + W, each block 2(W^2 + W) for its layers and 2W
for its norm, leave W*d + d. With 3 blocks that is W(2d + 13) + d + 6W^2,
the paper's formula (102,024 for d = 8, W = 128).

The time code has no weights. It is the authors' table on the zero-based
DDPM step k: column j is cos (even j) or sin (odd j) of

    k * MIN_FREQUENCY^(2 floor(j/2) / W),       MIN_FREQUENCY = 1e-4.

The authors index it by whole steps only. The ODE sampler needs times between
steps, where k is fractional (process/ddpm.py, `step_of_time`; an inference,
D-020). GELU is PyTorch's default, exact form, as in their code.
"""

import math
from collections.abc import Callable

import torch
from torch import nn

from interlude.process.ddpm import ddpm_times, step_of_time
from interlude.process.schedule import VPSchedule

MIN_FREQUENCY = 1e-4  # `min_freq` of the authors' PositionalEncoding


def step_code(k: torch.Tensor, width: int) -> torch.Tensor:
    """The authors' table at steps k (m,), float64: shape (m, width).

    Column j is cos (even j) or sin (odd j) of k * 1e-4^(2 floor(j/2) / width).
    """
    j = torch.arange(width, dtype=torch.float64)
    frequencies = MIN_FREQUENCY ** (2.0 * torch.div(j, 2, rounding_mode="floor") / width)
    angles = k.to(torch.float64)[:, None] * frequencies[None, :]
    even = (j % 2 == 0)[None, :]
    return torch.where(even, torch.cos(angles), torch.sin(angles))


def paper_parameter_count(d: int, width: int) -> int:
    """W(2d + 13) + d + 6W^2: Bonnaire et al. appendix B.1, for three blocks."""
    return width * (2 * d + 13) + d + 6 * width**2


class ResidualBlock(nn.Module):
    """h -> LayerNorm(h + second(gelu(first(h + code)))): the skip carries h without the code."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h: torch.Tensor, time_code: torch.Tensor) -> torch.Tensor:
        inner = self.second(torch.nn.functional.gelu(self.first(h + time_code)))
        return self.norm(h + inner)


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
        self.width = width
        # A plain attribute, not a buffer, so that model.to(float32) leaves the
        # step times in double precision.
        self.step_times = ddpm_times()

    def time_code(self, t: torch.Tensor) -> torch.Tensor:
        """The table at the (fractional) DDPM step of each time, in the weights' precision."""
        dtype = self.enter.weight.dtype
        return step_code(step_of_time(t, self.step_times), self.width).to(dtype)

    def forward_with_code(self, x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        """The network given the time code already worked out, (m, d) and (m, width)."""
        h = self.enter(x)
        for block in self.blocks:
            h = block(h, code)
        return self.leave(h)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_code(x, self.time_code(t))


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
        # Every point shares the time, so the code is worked out once and
        # repeated: the same numbers as model(x, t), without M copies of the trig.
        code = model.time_code(torch.tensor([t], dtype=torch.float64)).expand(x.shape[0], -1)
        with torch.no_grad():
            eps_guess = model.forward_with_code(x.to(dtype), code)
        return -eps_guess.to(torch.float64) / schedule.s(t)

    return score
