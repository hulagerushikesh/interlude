"""H3 step 1: when each noise level turns sample-specific, read from stored runs.

Implements H3_PLAN.md section 3 (approved 20 Dec 2026, D-032). Exploratory: these
runs were not made for H3. Trains nothing, saves nothing, prints only.

Per run (one n, one seed; a run and the runs that continue it are joined by step):
  rho        stored position between the true score (0) and the copying score (1),
             on noised fresh points, at 16 noise levels t from 0.001 to 3
  band       D-028, unchanged: levels whose median gap over checkpoints is at least
             0.1 of the run's largest median gap. Shares 0.05 and 0.2 are shown
             beside it and decide nothing.
  crossing   per level, the first checkpoint with rho > 1/2, as the bracket
             (previous checkpoint, this checkpoint]; "not crossed" if never
  slope      straight line of log crossing time against log s_t over band levels
             that crossed, if at least 3; the crossing time is the bracket's
             geometric middle, and the slope is repeated with both bracket ends.
             s_t = sqrt(1 - exp(-2t)) (process/schedule.py).
             Negative slope: low noise crosses last (picture A).
             Positive slope: low noise crosses first (picture B).
  P3b        crossing time divided by n, per level, median over seeds, across n
  P3c        highest level (any of the 16) that ever crossed, against the collapse
             time t_C = 1/2 log(1 + sigma^2 / (n^(2/d) - 1)), C2 eq. 10 (cited,
             RELATED_WORK.md C2), sigma = 1 for the unit-variance blobs

    uv run python scripts/h3_read_stored.py               # every group
    uv run python scripts/h3_read_stored.py --only d8-n256 --seeds 0   # one run
    uv run python scripts/h3_read_stored.py --outside-band

--outside-band (added after the step 1 read, which found no crossing inside the
band in any run; exploratory, decides nothing): per run, the levels with
OUTSIDE_LOW < t < OUTSIDE_HIGH that crossed, and whether their crossing times
(bracket middles) never decrease as the noise level falls.
"""

import argparse
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from interlude.config import load_config
from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table

RESULTS = Path("results")
GAP_SHARE = 0.1
SIDE_SHARES = (0.05, 0.2)
MIN_LEVELS = 3
OUTSIDE_LOW, OUTSIDE_HIGH = 0.04, 0.7  # above the band, below where the gap is about 0

# (label, configs joined by step, seeds). Continuations (h2_more_*) extend the
# stored run they name in `source`; early runs (r2_early_*) cover its first steps.
GROUPS: list[tuple[str, list[str], list[int]]] = [
    ("d8-n256", ["r2_early_n256", "r2_stage2g_n256", "h2_more_n256"], [0, 1, 2, 3, 4]),
    ("d8-n512", ["r2_early_n512", "r2_stage2g_n512"], [0, 1, 2, 3, 4]),
    ("d8-n1024", ["r2_early_n1024", "r2_stage2g_n1024"], [0, 1, 2, 3, 4]),
    ("d8-n2048", ["r2_early_n2048", "r2_stage2g_n2048"], [0, 1, 2, 3, 4]),
    ("d16-n192", ["c1_d16_n192", "h2_more_d16_n192"], [10, 11, 12, 13, 14]),
    ("d16-n384", ["c1_d16_n384"], [10, 11, 12, 13, 14]),
    ("d16-n768", ["c1_d16_n768"], [10, 11, 12, 13, 14]),
    ("d16-n1536", ["c1_d16_n1536"], [10, 11, 12, 13, 14]),
    ("d16-n192-cellA", ["h2_conf_d16_n192"], [20, 21, 22, 23, 24]),
    ("d24-n160-cellB", ["h2_conf_d24_n160"], [20, 21, 22, 23, 24]),
]


def s_of(t: float) -> float:
    """Noise scale s_t = sqrt(1 - exp(-2t)) of the OU schedule (process/schedule.py)."""
    return math.sqrt(-math.expm1(-2.0 * t))


def collapse_time(n: int, d: int, sigma2: float = 1.0) -> float:
    """t_C = 1/2 log(1 + sigma^2 / (n^(2/d) - 1)), C2 eq. 10 (RELATED_WORK.md C2)."""
    return 0.5 * math.log(1.0 + sigma2 / (n ** (2.0 / d) - 1.0))


def band(gaps: dict[float, float], share: float) -> list[float]:
    """D-028: levels whose median gap is at least `share` of the largest median gap."""
    top = max(gaps.values())
    return sorted(t for t, g in gaps.items() if g >= share * top)


def crossing(rho: dict[int, float]) -> tuple[int | None, int] | None:
    """First checkpoint with rho > 1/2, as (previous checkpoint or None, this one)."""
    steps = sorted(rho)
    for i, step in enumerate(steps):
        if rho[step] > 0.5:
            return (steps[i - 1] if i > 0 else None, step)
    return None


def slope(points: list[tuple[float, float]]) -> float:
    """Least-squares slope of log y against log x."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )


@dataclass
class Run:
    label: str
    seed: int
    n: int
    d: int
    rho: dict[float, dict[int, float]]  # level -> step -> rho
    gaps: dict[float, float]  # level -> median gap over checkpoints


def load_run(label: str, configs: list[str], seed: int, rows: list[ScoreErrorRow]) -> Run:
    cfgs = [load_config(Path("configs") / f"{c}.yaml") for c in configs]
    ns = {c.data.n for c in cfgs}
    ds = {c.data.mixture.dimension for c in cfgs}
    if len(ns) != 1 or len(ds) != 1:
        raise ValueError(f"{label}: joined configs disagree on n or d")
    ids = {c.run_id(seed) for c in cfgs}
    found = [r for r in rows if r.run_id in ids and r.eval_set == "fresh"]
    if {r.run_id for r in found} != ids:
        raise SystemExit(f"{label} seed {seed}: missing {sorted(ids - {r.run_id for r in found})}")
    rho: dict[float, dict[int, float]] = defaultdict(dict)
    gap: dict[float, dict[int, float]] = defaultdict(dict)
    for r in found:
        if r.rho is None or r.gap is None:
            raise ValueError(f"{r.run_id} step {r.step}: rho or gap missing")
        old = rho[r.noise_level].get(r.step)
        if old is not None and old != r.rho:
            raise ValueError(f"{label} seed {seed} step {r.step}: two different rho values")
        rho[r.noise_level][r.step] = r.rho
        gap[r.noise_level][r.step] = r.gap
    if len(rho) != 16 or len({len(v) for v in rho.values()}) != 1:
        raise ValueError(f"{label} seed {seed}: levels or checkpoints uneven")
    gaps = {t: statistics.median(v.values()) for t, v in gap.items()}
    return Run(label, seed, ns.pop(), ds.pop(), dict(rho), gaps)


def middle(bracket: tuple[int | None, int]) -> float:
    low, high = bracket
    return math.sqrt(low * high) if low is not None else float(high)


def run_slopes(run: Run, levels: list[float]) -> tuple[float, float, float] | None:
    """Slope at the bracket middle, lower end and upper end, or None if under 3 levels."""
    crossed = [(t, c) for t in levels if (c := crossing(run.rho[t])) is not None]
    if len(crossed) < MIN_LEVELS:
        return None
    mid = slope([(s_of(t), middle(c)) for t, c in crossed])
    lo = slope([(s_of(t), float(c[0] if c[0] is not None else c[1])) for t, c in crossed])
    hi = slope([(s_of(t), float(c[1])) for t, c in crossed])
    return mid, lo, hi


def show_run(run: Run) -> None:
    main = band(run.gaps, GAP_SHARE)
    print(f"\n  seed {run.seed}: band {len(main)} levels, t {main[0]:.4g} to {main[-1]:.4g}")
    for t in sorted(run.rho):
        c = crossing(run.rho[t])
        mark = "*" if t in main else " "
        top = max(run.rho[t].values())
        where = (
            f"crosses in ({c[0] if c[0] is not None else 'start'}, {c[1]:,}]"
            if c is not None
            else f"not crossed, largest rho {top:.2f}"
        )
        print(f"   {mark} t {t:<7.4g} s_t {s_of(t):.3f}  median gap {run.gaps[t]:.4f}  {where}")
    for share in (GAP_SHARE, *SIDE_SHARES):
        levels = band(run.gaps, share)
        got = run_slopes(run, levels)
        tag = "D-028" if share == GAP_SHARE else "side, decides nothing"
        if got is None:
            print(f"    slope, share {share} ({tag}): fewer than {MIN_LEVELS} crossed band levels")
        else:
            mid, lo, hi = got
            print(
                f"    slope, share {share} ({tag}): {mid:+.2f}"
                f" (lower ends {lo:+.2f}, upper ends {hi:+.2f}), {len(levels)} band levels"
            )


def summarise(label: str, runs: list[Run]) -> None:
    n, d = runs[0].n, runs[0].d
    tc = collapse_time(n, d)
    slopes = [s[0] for r in runs if (s := run_slopes(r, band(r.gaps, GAP_SHARE))) is not None]
    print(f"\n  {label} summary (d {d}, n {n}):")
    if slopes:
        signs = f"{sum(s < 0 for s in slopes)} negative, {sum(s > 0 for s in slopes)} positive"
        print(
            f"    slope: median {statistics.median(slopes):+.2f}, range {min(slopes):+.2f} to"
            f" {max(slopes):+.2f}, {len(slopes)} of {len(runs)} runs fitted; {signs}"
        )
    else:
        print(f"    slope: no run had {MIN_LEVELS} crossed band levels")
    highest = []
    for r in runs:
        crossed = [t for t in r.rho if crossing(r.rho[t]) is not None]
        highest.append(max(crossed) if crossed else None)
    shown = ", ".join(f"{h:.4g}" if h is not None else "none" for h in highest)
    within = sum(h is not None and tc / 2 <= h <= 2 * tc for h in highest)
    print(
        f"    P3c: highest crossed t per seed {shown}; t_C {tc:.4g};"
        f" within a factor of two in {within} of {len(runs)}"
    )


def p3b(groups: dict[str, list[Run]]) -> None:
    """Median over seeds of crossing time / n at each level, one row per group."""
    levels = sorted(next(iter(groups.values()))[0].rho)
    print("\nP3b: crossing time / n (bracket middle), median over seeds that crossed; '-' none")
    print("  t       " + "".join(f"{k:>16}" for k in groups))
    for t in levels:
        cells = []
        for runs in groups.values():
            vals = [middle(c) / r.n for r in runs if (c := crossing(r.rho[t])) is not None]
            cells.append(
                f"{statistics.median(vals):>12.1f} ({len(vals)})" if vals else f"{'-':>16}"
            )
        print(f"  {t:<8.4g}" + "".join(cells))


def outside(groups: dict[str, list[Run]]) -> None:
    """Order of crossing among the crossed levels between OUTSIDE_LOW and OUTSIDE_HIGH."""
    print(f"Levels {OUTSIDE_LOW} < t < {OUTSIDE_HIGH} that crossed (exploratory, outside the band)")
    fitted = ordered = 0
    for label, runs in groups.items():
        for r in runs:
            pts = [
                (t, middle(c))
                for t in sorted(r.rho)
                if OUTSIDE_LOW < t < OUTSIDE_HIGH and (c := crossing(r.rho[t])) is not None
            ]
            if len(pts) < 2:
                print(f"  {label} seed {r.seed}: {len(pts)} level(s), order not read")
                continue
            fitted += 1
            later = all(a[1] >= b[1] for a, b in zip(pts, pts[1:], strict=False))
            ordered += later
            times = ", ".join(f"t {t:.3g}: {m:,.0f}" for t, m in pts)
            print(
                f"  {label} seed {r.seed}: lower noise later: {'yes' if later else 'no'} ({times})"
            )
    print(f"\nRuns with at least 2 such levels: {fitted}; lower noise crosses later in {ordered}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--only", help="one group label")
    parser.add_argument("--seeds", type=int, nargs="+", help="with --only: these seeds")
    parser.add_argument("--outside-band", action="store_true", help="only the outside-band order")
    args = parser.parse_args()
    rows = read_table(RESULTS, ScoreErrorRow)
    if not args.outside_band:
        print("H3 step 1, stored runs, exploratory. '*' marks the D-028 band.")
    groups: dict[str, list[Run]] = {}
    for label, configs, seeds in GROUPS:
        if args.only and label != args.only:
            continue
        chosen = args.seeds if args.seeds else seeds
        runs = [load_run(label, configs, s, rows) for s in chosen]
        groups[label] = runs
        if args.outside_band:
            continue
        print(f"\n{label}: {' + '.join(configs)}")
        for run in runs:
            show_run(run)
        summarise(label, runs)
    if not groups:
        raise SystemExit(f"no group named {args.only}")
    if args.outside_band:
        outside(groups)
        return
    p3b(groups)


if __name__ == "__main__":
    main()
