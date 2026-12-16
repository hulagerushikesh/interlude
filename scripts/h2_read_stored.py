"""H2 step 1: look for the quality dip in runs already stored (H2_PLAN.md, section 4).

Exploratory. Trains nothing. Rules fixed in H2_PLAN.md before the first run of
this script. Cells are one d and n with five seeds: R2 (d = 8, seeds 0 to 4)
and C1 (d = 16, seeds 10 to 14).

  C_c      mean W (sliced Wasserstein distance to the true distribution) over
           the five checkpoints 1,000 steps apart centred on c; centres 3,000 to
           13,000 every 1,000, then the grid from 20,126 on
  tol      two standard errors of the difference of two group means, from the
           leftover of a straight line inside each non-overlapping group (the
           D-023 formula), over the whole run
  S        spread between seeds: at each centre, largest minus smallest C over
           the five seeds; the median of that over the centres
  saturate first centre whose copy share is at least 0.9; "never" if none
  dip      a centre p, not after saturation, with
             rise = C_p - (smallest C before p) > S   and
             fall = C_p - (smallest C after p)  > tol
           If several, the one with the largest rise. If none, the run's
           largest rise is shown with the fall after it
  P2a      holds in a cell if at least 4 of its 5 runs have a dip
  strict   beside it: the same with fall > S as well
  P2b      floor = W of 10,000 points taken from the training set as evenly as
           possible, against the run's own reference set: what perfect copying
           would score. Shown beside C at the last centre and its copy share
  P2c      at the centre of the earlier minimum and at the peak: rho on fresh
           points (median over the band, D-028 rule on this run's stored gaps)
           and the copy share

Reads stored rows and training sets only, saves nothing, prints only.

    uv run python scripts/h2_read_stored.py
"""

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from interlude.config import load_config
from interlude.data.mixtures import mixture_from_config
from interlude.measure.samples import random_directions, sliced_wasserstein
from interlude.seeding import generator_for
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of, spread_indices

RESULTS = Path("results")
CELLS = [(f"configs/r2_stage2g_n{n}.yaml", range(5)) for n in (256, 512, 1024, 2048)] + [
    (f"configs/c1_d16_n{n}.yaml", range(10, 15)) for n in (192, 384, 768, 1536)
]
GRID_FROM = 20126
SATURATED = 0.9
GAP_SHARE = 0.1


@dataclass
class Curve:
    seed: int
    centres: list[int]
    quality: list[float]  # C_c
    tol: float
    copies: list[float]
    rho: dict[int, float]
    floor: float  # P2b
    sw_floor: float  # what perfect samples score

    @property
    def saturated(self) -> int | None:
        return next((i for i, v in enumerate(self.copies) if v >= SATURATED), None)


@dataclass
class Peak:
    low: int
    top: int
    rise: float
    fall: float


def members(c: int) -> list[int]:
    return [c + 1000 * j for j in range(-2, 3)]


def noise_tolerance(centres: list[int], w: dict[int, float]) -> float:
    leftover, used, last = 0.0, 0, -math.inf
    for c in centres:
        if c - last < 5000:
            continue
        x, y = np.array(members(c), dtype=float), np.array([w[s] for s in members(c)])
        leftover += float(((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2).sum())
        used, last = used + 1, c
    return 2 * math.sqrt(2) * math.sqrt(leftover / (3 * used)) / math.sqrt(5)


def copying_floor(config_path: Path, seed: int) -> float:
    config = load_config(config_path)
    experiment = experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    stored = RESULTS / "datasets" / config.run_id(seed) / "train.npy"
    train = torch.from_numpy(np.load(stored)).to(torch.float64)
    m = experiment.samples
    # The run's own directions and reference set (train/run.py, build_fixtures).
    directions = random_directions(
        experiment.measure.sw_directions, mixture.dimension, generator_for(seed, "sw-directions")
    )
    reference, _ = mixture.sample(m, generator_for(seed, "sw-reference"))
    picks = spread_indices(train.shape[0], m, generator_for(seed, "h2-copying-floor"))
    return sliced_wasserstein(train[picks], reference, directions)


def read_curve(
    config_path: Path, seed: int, samples: list[SampleMetricRow], errors: list[ScoreErrorRow]
) -> Curve:
    by_step = {r.step: r for r in samples}
    w = {s: r.sliced_wasserstein for s, r in by_step.items() if r.sliced_wasserstein is not None}
    centres = [
        c
        for c in sorted(w)
        if all(s in w for s in members(c))
        and ((3000 <= c <= 13000 and c % 1000 == 0) or c >= GRID_FROM)
    ]
    fresh = [r for r in errors if r.eval_set == "fresh" and r.gap is not None]
    gaps: dict[float, list[float]] = defaultdict(list)
    for r in fresh:
        gaps[r.noise_level].append(r.gap or 0.0)
    gap = {t: statistics.median(g) for t, g in gaps.items()}
    band = {t for t, g in gap.items() if g >= GAP_SHARE * max(gap.values())}
    rho: dict[int, list[float]] = defaultdict(list)
    for r in fresh:
        if r.noise_level in band and r.rho is not None:
            rho[r.step].append(r.rho)
    copies = [by_step[c].copy_share for c in centres]
    sw_floor = by_step[centres[0]].sw_floor
    if sw_floor is None or any(v is None for v in copies):
        raise ValueError(f"{config_path} seed {seed}: copy share or floor missing")
    return Curve(
        seed=seed,
        centres=centres,
        quality=[statistics.fmean(w[s] for s in members(c)) for c in centres],
        tol=noise_tolerance(centres, w),
        copies=[v for v in copies if v is not None],
        rho={s: statistics.median(v) for s, v in rho.items()},
        floor=copying_floor(config_path, seed),
        sw_floor=sw_floor,
    )


def peaks(curve: Curve) -> list[Peak]:
    q = curve.quality
    end = curve.saturated if curve.saturated is not None else len(q) - 1
    out = []
    for p in range(1, min(end, len(q) - 1) + 1):
        low = min(range(p), key=lambda i: q[i])
        after = q[p + 1 :]
        out.append(Peak(low, p, q[p] - q[low], q[p] - min(after) if after else 0.0))
    return out


def main() -> None:
    samples: dict[str, list[SampleMetricRow]] = defaultdict(list)
    errors: dict[str, list[ScoreErrorRow]] = defaultdict(list)
    for r in read_table(RESULTS, SampleMetricRow):
        samples[r.run_id].append(r)
    for r in read_table(RESULTS, ScoreErrorRow):
        errors[r.run_id].append(r)

    print("H2 step 1, stored runs. Exploratory. W: distance to the true distribution.")
    for name, seeds in CELLS:
        path = Path(name)
        config = load_config(path)
        curves = [
            read_curve(path, s, samples[config.run_id(s)], errors[config.run_id(s)]) for s in seeds
        ]
        if len({tuple(c.centres) for c in curves}) != 1:
            raise ValueError(f"{name}: seeds have different centres")
        columns = list(zip(*(c.quality for c in curves), strict=True))
        spread = statistics.median(max(v) - min(v) for v in columns)
        d, n = config.data.mixture.dimension, config.data.n
        print(f"\nd {d}, n {n}: spread between seeds S = {spread:.4f}")
        print("  mean C over seeds by centre:")
        shown = [
            f"{c:,}: {statistics.fmean(v):.3f}"
            for c, v in zip(curves[0].centres, columns, strict=True)
        ]
        for i in range(0, len(shown), 7):
            print("    " + "   ".join(shown[i : i + 7]))
        found = strict = 0
        for c in curves:
            every = peaks(c)
            dips = [p for p in every if p.rise > spread and p.fall > c.tol]
            found += bool(dips)
            strict += any(p.fall > spread for p in dips)
            best = max(dips or every, key=lambda p: p.rise)
            low, top = c.centres[best.low], c.centres[best.top]
            at = c.saturated
            print(
                f"  seed {c.seed}: {'DIP' if dips else 'no dip'}"
                f"; low {c.quality[best.low]:.3f} at {low:,}, peak {c.quality[best.top]:.3f}"
                f" at {top:,}; rise {best.rise:.3f}, fall {best.fall:.3f} (tol {c.tol:.3f})"
            )
            print(
                f"      rho {c.rho[low]:.2f} -> {c.rho[top]:.2f}; copy share"
                f" {c.copies[best.low]:.3f} -> {c.copies[best.top]:.3f}; saturates"
                f" {f'{c.centres[at]:,}' if at is not None else 'never'};"
                f" last centre {c.centres[-1]:,}: C {c.quality[-1]:.3f}, copy share"
                f" {c.copies[-1]:.3f}; copying floor {c.floor:.3f}, perfect {c.sw_floor:.3f}"
            )
        verdict = "HOLDS" if found >= 4 else "does not hold"
        print(
            f"  P2a: {found} of {len(curves)} runs dip: {verdict} in this cell"
            f" (strict: {strict} of {len(curves)})"
        )


if __name__ == "__main__":
    main()
