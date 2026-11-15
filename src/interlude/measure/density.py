"""The exact density of the ODE sampler's output, and KL(model || true) (decision D-018).

The sampler (sample/ode.py) moves each point with the velocity
v(x, t) = -x - score(x, t), starting from a standard Gaussian at t_start, and
ends with one denoising step. Write q for the density of the points it makes.

Along a path that moves with velocity v, the log density of the moving cloud
changes at the rate

    d/dt log q_t(x(t)) = -div v = d + div score

(instantaneous change of variables, standard; derived here from the
continuity equation dq/dt = -div(v q)). So, following the path from t_start
down to t_end and adding up the rate gives log q at t_end. It is added up with
the same Heun steps that move the point.

The denoising step y = (x + s^2 score(x)) / a has Jacobian
(I + s^2 J) / a, where J is the score's Jacobian at x, so

    log q(y) = log q_end(x) - log det(I + s^2 J) + d log a.

KL(model || true) is estimated as the mean over the samples of
log q(y) - log p(y), with p the true mixture density by formula.
`kl_estimate` returns None when the denoising step folds space over (a
non-positive determinant): then the density formula does not apply.
"""

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import torch
from torch.func import jacrev, vmap

from interlude.models.mlp import ScoreNet
from interlude.process.schedule import VPSchedule

# Score and its Jacobian at points (m, d) and time t: returns (m, d) and (m, d, d).
ScoreJacobianFn = Callable[[torch.Tensor, float], tuple[torch.Tensor, torch.Tensor]]

# Jacobians are taken this many points at a time to keep memory well under 1 GB.
CHUNK = 2000


def network_score_jacobian(model: ScoreNet, schedule: VPSchedule) -> ScoreJacobianFn:
    """The network's score -eps_guess / s_t and its Jacobian, returned in double precision."""
    dtype = next(model.parameters()).dtype

    def eps_one(x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        return model.forward_with_code(x[None], code[None])[0]

    def eps_and_jacobian(x: torch.Tensor, code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return eps_one(x, code), jacrev(eps_one)(x, code)

    batched = vmap(eps_and_jacobian)

    def score_jacobian(x: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        s = schedule.s(t)
        # The time code depends on t only, so it is worked out once, outside
        # the per-point derivatives.
        code = model.time_code(torch.tensor([t], dtype=torch.float64))[0]
        eps_parts, jacobian_parts = [], []
        for chunk in torch.split(x.to(dtype), CHUNK):
            codes = code.expand(chunk.shape[0], -1)
            eps, jacobian = batched(chunk, codes)
            eps_parts.append(eps.detach())
            jacobian_parts.append(jacobian.detach())
        eps = torch.cat(eps_parts).to(torch.float64)
        jacobian = torch.cat(jacobian_parts).to(torch.float64)
        return -eps / s, -jacobian / s

    return score_jacobian


def standard_gaussian_log_density(x: torch.Tensor) -> torch.Tensor:
    """log N(x; 0, I) for each row of x."""
    d = x.shape[1]
    return -0.5 * (d * math.log(2.0 * math.pi) + x.pow(2).sum(dim=1))


def sample_with_log_density(
    score_jacobian: ScoreJacobianFn,
    x_start: torch.Tensor,
    times: Sequence[float],
    schedule: VPSchedule,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The sampler's output y and log q(y), from standard Gaussian starts at times[0].

    The same Heun steps and the same final denoising as sample/ode.py.
    log q is None if the denoising step is not invertible at some point.
    """
    if len(times) < 2 or any(later >= earlier for earlier, later in pairwise(times)):
        raise ValueError("times must be strictly decreasing and have at least two entries")
    x = x_start.to(torch.float64)
    m, d = x.shape
    log_q = standard_gaussian_log_density(x)
    identity = torch.eye(d, dtype=torch.float64)

    def rates(points: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        score, jacobian = score_jacobian(points, t)
        divergence = jacobian.diagonal(dim1=-2, dim2=-1).sum(dim=1)
        return -points - score, d + divergence

    for t_now, t_next in pairwise(times):
        dt = t_next - t_now
        v_now, g_now = rates(x, t_now)
        trial = x + dt * v_now
        v_next, g_next = rates(trial, t_next)
        x = x + dt * 0.5 * (v_now + v_next)
        log_q = log_q + dt * 0.5 * (g_now + g_next)

    t_end = times[-1]
    a, s = schedule.a(t_end), schedule.s(t_end)
    score, jacobian = score_jacobian(x, t_end)
    y = (x + s**2 * score) / a
    sign, log_det = torch.linalg.slogdet(identity + s**2 * jacobian)
    if (sign <= 0).any():
        return y, None
    return y, log_q - log_det + d * math.log(a)


def kl_estimate(log_q: torch.Tensor, log_p: torch.Tensor) -> float:
    """Mean over samples of log q - log p: KL(model || true) for samples drawn from q."""
    if log_q.shape != log_p.shape or log_q.ndim != 1:
        raise ValueError("log_q and log_p must be (M,) at the same samples")
    return (log_q - log_p).mean().item()
