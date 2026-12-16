"""Read all four H1 families beside the baseline, for the H1 stop condition.

Exploratory. Same runs, windows, band (D-028) and averages as
`h1_read_stage1.py`, on noised fresh points, with families 2 (`h1_family2.py`)
and 3 (`h1_family3.py`) added.

The stop condition (HYPOTHESES.md, H1): if across at least three n and five
seeds no family beats the baseline on noised fresh points in the band, H1 is
not supported. This prints, per n and family, the mean over seeds of the mean
unexplained share u (0 explains all, 1 nothing), the seeds below the baseline,
the same for medians, and the share of checkpoint-level cells below it.
It prints the counts; it does not call the verdict.

    uv run python scripts/h1_read_stop.py --seeds 0 1 2 3 4
"""

import argparse
import csv
import math
import statistics
from collections.abc import Callable
from pathlib import Path

from h1_read_stage1 import NS, Run, load

from interlude.config import load_config

FAMILIES = {
    "blur": "1 blur",
    "smoothed": "2 smoothed copying score",
    "tempered": "3 tempered weights",
    "best K": "4 fitted mixture",
}


def add_families(run: Run, tables: Path) -> dict[str, list[float]]:
    """Put families 2 and 3 into run.u; return their fitted knobs inside the window."""
    run_id = load_config(Path(f"configs/r2_stage2g_n{run.n}.yaml")).run_id(run.seed)
    window, knobs = set(run.window()), {"smoothed": [], "tempered": []}
    with (tables / "family3" / f"{run_id}.csv").open() as handle:
        for r in csv.DictReader(handle):
            step, t = int(r["step"]), float(r["noise_level"])
            run.u["tempered", "fresh", step, t] = float(r["u_best"])
            if step in window:
                knobs["tempered"].append(float(r["t_best"]))
    best: dict[tuple[int, float], tuple[float, float]] = {}
    with (tables / "family2" / f"{run_id}.csv").open() as handle:
        for r in csv.DictReader(handle):
            cell = int(r["step"]), float(r["noise_level"])
            best[cell] = min(best.get(cell, (math.inf, 0.0)), (float(r["u"]), float(r["h"])))
    for (step, t), (u, h) in best.items():
        run.u["smoothed", "fresh", step, t] = u
        if step in window:
            knobs["smoothed"].append(h)
    return knobs


def cells(run: Run, family: str, share: float) -> list[float]:
    return [v for row in run.shares(family, "fresh", share) for v in row]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--tables", type=Path, default=Path("results/tables/h1"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = {n: [load(n, s, args.tables, args.results) for s in args.seeds] for n in NS}
    knobs = {n: [add_families(r, args.tables) for r in rs] for n, rs in runs.items()}

    print(f"H1, all four families, seeds {' '.join(map(str, args.seeds))}. Exploratory.")
    averages: list[tuple[str, float, Callable[[list[float]], float]]] = [
        ("mean, band share 0.1 (MAIN)", 0.1, statistics.fmean),
        ("median, band share 0.1", 0.1, statistics.median),
        ("mean, band share 0.2", 0.2, statistics.fmean),
    ]
    for title, share, average in averages:
        print(f"\n{title}: u averaged over seeds (seeds below the baseline)")
        for n, rs in runs.items():
            base = [average(cells(r, "baseline", share)) for r in rs]
            print(f"  n {n:5d}  baseline {statistics.fmean(base):.3f}")
            for f, name in FAMILIES.items():
                u = [average(cells(r, f, share)) for r in rs]
                wins = sum(a < b for a, b in zip(u, base, strict=True))
                print(
                    f"           {name:25} {statistics.fmean(u):11.3f}  ({wins} of {len(rs)})"
                    f"   smallest seed {min(u):.3f}"
                )

    print("\nsingle checkpoint-level cells in the window below the baseline")
    for n, rs in runs.items():
        base = [v for r in rs for v in cells(r, "baseline", 0.1)]
        line = []
        for f in FAMILIES:
            mine = [v for r in rs for v in cells(r, f, 0.1)]
            line.append(f"{f} {sum(a < b for a, b in zip(mine, base, strict=True))}")
        print(f"  n {n:5d}: of {len(base)}: " + ", ".join(line))

    print("\nmedian fitted knob in the window (smallest to largest)")
    for n, ks in knobs.items():
        line = []
        for f, symbol in (("smoothed", "h"), ("tempered", "T")):
            v = [x for k in ks for x in k[f]]
            line.append(f"{f} {symbol} {statistics.median(v):.3g} ({min(v):.3g} to {max(v):.3g})")
        print(f"  n {n:5d}: " + "; ".join(line))


if __name__ == "__main__":
    main()
