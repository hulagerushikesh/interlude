"""Read tau_gen from an early-only run plus its grouped run (proposed D-024).

The grouped runs (D-023) put tau_gen at or before their first group centre,
3,000 steps, at every n (R2_DESIGN.md, "Grouped seed 0, results"). The early
runs (`configs/r2_early_n*.yaml`) store a checkpoint every 200 steps from 200
to 6,000 with the same seed and settings, so they retrace the same training.
Fixed before any early run was read:

  centres   early-run groups of five checkpoints 200 steps apart (centre
            -400 to +400): centres 600 to 5,600; then the grouped run's centres
            after 5,600 (1,000 apart to 13,000, then the stage-2 grid)
  C_c       mean W of the group centred on c
  level     P = mean C over the grouped run's grid centres (20,126 on) before
            the tau_mem bracket: the quality the run settles at before copying.
            The grid centres are spaced out in time, so P does not lean on the
            many early groups (the D-023 reading's weakness at 3,000)
  tol       the grouped run's D-023 tolerance (2 * sqrt(2) * s / sqrt(5), s from
            its 1,000-apart groups), unchanged
  tau_gen   first centre with C_c <= P + tol, still true at the next two centres
  tau_mem   the grouped run's D-014 reading, unchanged

Reported beside it, not deciding Gate G1: half and twice the tolerance, the
D-023 reading on the merged centres, and the largest difference in W between
the two runs at their shared steps (1,000 to 6,000), which should be 0 if the
early run retraces the grouped run.

Without stored early-run rows it prints a preview on the grouped run's centres
alone. Exploratory; reads stored rows only, saves nothing, prints only.

    uv run python scripts/r2_read_early.py configs/r2_early_n256.yaml \\
        configs/r2_stage2g_n256.yaml --seed 0
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from r2_read_groups import Groups, read_groups, statistics_mean
from r2_read_times import bracket, first_held

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table

EARLY_SPACING = 200
HALF = 2
GRID_FROM = 20126
EARLY_END = 5600  # last early centre (5,200 to 6,000)


@dataclass
class Early:
    """One early run read against its grouped run (D-024)."""

    early_id: str
    g: Groups
    w: dict[int, float]
    grouped_w: dict[int, float]
    early: list[int]
    centres: list[int]
    means: list[float]
    grid: list[float]
    level: float

    def gen_at(self, t: float) -> int | None:
        """Index of the D-024 tau_gen centre at tolerance t (None if never held)."""
        return first_held([v <= self.level + t for v in self.means])

    def d023_at(self) -> int | None:
        passes: list[bool | None] = []
        for i, v in enumerate(self.means):
            rest = self.means[i + 1 :]
            passes.append(bool(rest) and v <= statistics_mean(rest) + self.g.tol)
        return first_held(passes)


def members(c: int) -> list[int]:
    return [c + j * EARLY_SPACING for j in range(-HALF, HALF + 1)]


def read_early(early_path: Path, grouped_path: Path, seed: int, results: Path) -> Early:
    g = read_groups(grouped_path, seed, results)
    early_id = load_config(early_path).run_id(seed)
    rows = read_table(results, SampleMetricRow)
    w = {
        r.step: float(r.sliced_wasserstein)
        for r in rows
        if r.run_id == early_id and r.sliced_wasserstein is not None
    }
    grouped_w = {
        r.step: float(r.sliced_wasserstein)
        for r in rows
        if r.run_id == g.run_id and r.sliced_wasserstein is not None
    }
    early = [c for c in sorted(w) if c <= EARLY_END and all(s in w for s in members(c))]
    cut = EARLY_END if early else 0
    centres = early + [c for c in g.centres[: g.last + 1] if c > cut]
    means = [statistics_mean([w[s] for s in members(c)]) for c in early] + [
        g.means[i] for i, c in enumerate(g.centres[: g.last + 1]) if c > cut
    ]
    grid = [g.means[i] for i, c in enumerate(g.centres[: g.last + 1]) if c >= GRID_FROM]
    if len(grid) < 2:
        raise SystemExit("fewer than two grid groups before copying; no level")
    return Early(early_id, g, w, grouped_w, early, centres, means, grid, statistics_mean(grid))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("early", type=Path)
    parser.add_argument("grouped", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    e = read_early(args.early, args.grouped, args.seed, args.results)
    g = e.g

    def reading(t: float) -> str:
        return bracket(e.centres, e.gen_at(t))

    print(f"early run {e.early_id}: {len(e.w)} checkpoints, {len(e.early)} group centres")
    if not e.early:
        print("  no early-run rows stored: PREVIEW on the grouped run's centres only")
    print(f"grouped run {g.run_id}: memorisation time (D-014) {bracket(g.centres, g.mem_at)}")
    print(f"level P {e.level:.4f} from {len(e.grid)} grid groups; tolerance {g.tol:.4f}")
    print(f"generalisation time (D-024): {reading(g.tol)}")
    print("reported beside it, not used for Gate G1:")
    print(f"  half the tolerance:  {reading(g.tol / 2)}")
    print(f"  twice the tolerance: {reading(2 * g.tol)}")
    print(f"  D-023 reading on the merged centres: {bracket(e.centres, e.d023_at())}")
    shared = sorted(set(e.w) & set(e.grouped_w))
    if shared:
        gap = max(abs(e.w[s] - e.grouped_w[s]) for s in shared)
        print(f"  largest W difference at {len(shared)} shared steps: {gap:.2e}")


if __name__ == "__main__":
    main()
