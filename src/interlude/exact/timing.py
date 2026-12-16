"""How long one call of each H1 reference score takes (request R-008).

Times one call per family on random points, so the research track can cost
the H1 comparison before planning it. Saves nothing and uses no stored run.
"""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

from interlude.exact.families import (
    score_copying_smoothed,
    score_fitted_mixture,
    score_tempered,
    smoothing_draws,
)
from interlude.exact.fitting import fit_mixture
from interlude.exact.scores import score_copying, score_smoothed
from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for


@dataclass(frozen=True)
class FamilyTiming:
    family: str
    n: int
    seconds: float


def best_of(repeats: int, call: Callable[[], object]) -> float:
    """Shortest of `repeats` timed calls, after one untimed warm-up call."""
    call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def time_families(
    sizes: list[int], points: int, d: int, draws: int, ks: list[int], repeats: int
) -> Iterator[FamilyTiming]:
    """Seconds per call at each training-set size n, for every family.

    Fixed settings (they do not change the cost much): t = 0.3, h = 0.5,
    T = 2. Family 4 is timed twice per K: the k-means fit (done once per
    training set in practice) and the score call.
    """
    schedule = VPSchedule()
    a, s = schedule.a(0.3), schedule.s(0.3)
    x = 2.0 * torch.randn(points, d, generator=generator_for(0, "timing-x"), dtype=torch.float64)
    u = smoothing_draws(draws, d, seed=0)
    for n in sizes:
        train = torch.randn(n, d, generator=generator_for(0, "timing-train"), dtype=torch.float64)
        yield from time_one_size(train, x, a, s, u, ks, repeats)


def time_one_size(
    train: torch.Tensor,
    x: torch.Tensor,
    a: float,
    s: float,
    u: torch.Tensor,
    ks: list[int],
    repeats: int,
) -> Iterator[FamilyTiming]:
    """The timings for one training set; see `time_families`."""
    n = train.shape[0]
    yield FamilyTiming("copying", n, best_of(repeats, lambda: score_copying(x, train, a, s)))
    yield FamilyTiming("1 blur", n, best_of(repeats, lambda: score_smoothed(x, train, a, s, 0.5)))
    yield FamilyTiming(
        f"2 position average, {u.shape[0]} draws",
        n,
        best_of(repeats, lambda: score_copying_smoothed(x, train, a, s, 0.5, u)),
    )
    yield FamilyTiming(
        "3 tempered", n, best_of(repeats, lambda: score_tempered(x, train, a, s, 2.0))
    )
    for k in [k for k in ks if k <= n] + ([n] if n not in ks else []):
        fitted = fit_mixture(train, k, seed=0)
        yield FamilyTiming(
            f"4 mixture K = {k}, fit", n, best_of(1, lambda k=k: fit_mixture(train, k, seed=0))
        )
        yield FamilyTiming(
            f"4 mixture K = {k}, score",
            n,
            best_of(repeats, lambda fitted=fitted: score_fitted_mixture(x, fitted, a, s)),
        )
