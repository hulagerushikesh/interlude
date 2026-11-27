"""Read the two times of an R2 run measured with grouped checkpoints (D-023).

A group is five stored checkpoints 1,000 steps apart, centred on step c
(c - 2,000, ..., c + 2,000). Every stored step whose four neighbours are all
stored is a group centre; in the D-023 configs that gives centres every 1,000
steps from 3,000 to 13,000, then one at each stage-2 grid step from 20,126 on.

  C_c       mean of W over the group centred on c
  tau_mem   D-014, unchanged, read on the group centres in order
  noise     within each group, fit a straight line in step to the five W values;
            pool the leftover variance (3 degrees of freedom each) over groups
            that do not overlap (taken in order, centres at least 5,000 apart)
            and start before the tau_mem bracket; s = its square root
  tol       2 * sqrt(2) * s / sqrt(5): two standard errors of the difference of
            two group means (derived, standard)
  tau_gen   first centre whose C_c is within tol of the mean C of the later
            centres before the tau_mem bracket (quality no longer measurably
            worse than what follows), still true at the next two centres

Not "within tol of the smallest C": the smallest of many noisy group means
sits below the plateau by chance, which made that reading jump from about
3,000 to about 27,000 steps when the tolerance was halved on the diagnostic
run (exploratory, 17 Nov).

Reported beside it, not deciding Gate G1: tau_gen with half and twice the
tolerance (how sensitive it is), the smallest C, and the single-checkpoint
D-022 reading on the group centres. Saves nothing; prints only. Takes about ten
seconds (the floor redraw of `r2_read_times.py`).

    uv run python scripts/r2_read_groups.py configs/r2_stage2g_n256.yaml --seed 0
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from r2_read_times import bracket, first_held, floor_spread, wilson

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of

SPACING = 1000
HALF = 2  # neighbours on each side
SIZE = 2 * HALF + 1


@dataclass
class Groups:
    """One run read with D-023: the group centres and what the rules need."""

    run_id: str
    checkpoints: int
    centres: list[int]
    means: list[float]  # C_c, one per centre
    singles: list[float]  # W at each centre
    mem_at: int | None  # index into centres of the tau_mem bracket's end
    last: int  # index of the last centre before copying
    noise: float  # s
    pooled: int  # groups pooled for s
    tol: float

    def gen_at(self, t: float) -> int | None:
        """Index of tau_gen with tolerance t: a centre passes if its C is within
        t of the mean C of the later centres before copying; the last such
        centre and later ones cannot."""
        passes: list[bool | None] = []
        for i, v in enumerate(self.means):
            rest = self.means[i + 1 : self.last + 1]
            passes.append(bool(rest) and v <= statistics_mean(rest) + t)
        return first_held(passes)


def read_groups(config_path: Path, seed: int, results: Path) -> Groups:
    config = load_config(config_path)
    m = experiment_of(config).samples
    run_id = config.run_id(seed)
    by_step = {
        r.step: r
        for r in read_table(results, SampleMetricRow)
        if r.run_id == run_id and r.sliced_wasserstein is not None
    }
    if not by_step:
        raise SystemExit(f"no stored sample_metrics for {run_id}")

    centres = [c for c in sorted(by_step) if all(s in by_step for s in members(c))]
    if len(centres) < 3:
        raise SystemExit("fewer than three groups stored")
    w = {s: float(by_step[s].sliced_wasserstein or 0.0) for s in by_step}
    means = [statistics_mean([w[s] for s in members(c)]) for c in centres]

    mem: list[bool | None] = []
    for c in centres:
        r = by_step[c]
        if r.copy_share is None or r.copy_baseline is None:
            mem.append(None)
        else:
            mem.append(wilson(r.copy_share, m)[0] > wilson(r.copy_baseline, m)[1])
    mem_at = first_held(mem)
    last = mem_at - 1 if mem_at is not None else len(centres) - 1
    if last < 0:
        raise SystemExit("copying starts at the first group; no groups before it")

    # Pooled within-group noise, straight line removed, non-overlapping groups.
    chosen: list[int] = []
    for c in centres[: last + 1]:
        if not chosen or c - chosen[-1] >= SIZE * SPACING:
            chosen.append(c)
    leftover = 0.0
    for c in chosen:
        x = np.array(members(c), dtype=float)
        y = np.array([w[s] for s in members(c)])
        fit = np.polyval(np.polyfit(x, y, 1), x)
        leftover += float(((y - fit) ** 2).sum())
    s = math.sqrt(leftover / (3 * len(chosen)))
    tol = 2 * math.sqrt(2) * s / math.sqrt(SIZE)
    return Groups(
        run_id=run_id,
        checkpoints=len(by_step),
        centres=centres,
        means=means,
        singles=[w[c] for c in centres],
        mem_at=mem_at,
        last=last,
        noise=s,
        pooled=len(chosen),
        tol=tol,
    )


def members(c: int) -> list[int]:
    return [c + j * SPACING for j in range(-HALF, HALF + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    g = read_groups(args.config, args.seed, args.results)
    centres, last, tol = g.centres, g.last, g.tol
    _, delta = floor_spread(args.config, args.seed)
    w_min = min(g.singles[: last + 1])
    d022 = bracket(centres, first_held([v <= w_min + delta for v in g.singles]))
    best = min(range(len(g.means)), key=lambda i: g.means[i])

    print(f"run {g.run_id}; {g.checkpoints} checkpoints, {len(centres)} group centres")
    print(f"memorisation time (D-014, on group centres): {bracket(centres, g.mem_at)}")
    print(f"generalisation time (D-023):                 {bracket(centres, g.gen_at(tol))}")
    print(
        f"  {last + 1} group centres before copying; within-group noise {g.noise:.4f} "
        f"from {g.pooled} groups; tolerance {tol:.4f}"
    )
    print("reported beside them, not used for Gate G1:")
    print(f"  half the tolerance:  {bracket(centres, g.gen_at(tol / 2))}")
    print(f"  twice the tolerance: {bracket(centres, g.gen_at(2 * tol))}")
    print(f"  smallest group mean {g.means[best]:.4f}, centred at step {centres[best]:,}")
    print(f"  D-022 on single checkpoints at the centres: {d022}")


def statistics_mean(values: list[float]) -> float:
    return sum(values) / len(values)


if __name__ == "__main__":
    main()
