"""Read H1 stage 1 across seeds against P1a, P1b, P1c (H1_PLAN.md, section 4, step 3).

Exploratory. The rules below were written before this script was first run, but
after the per-seed block medians (`h1_read_pilot.py`, `h1_read_family4.py`) had
been seen for all five seeds, so this reading cannot confirm anything. It covers
families 1 (blur) and 4 (fitted K-mixture). Family 2 has not been run; family 3
is a rescaled blur for T >= 1 (D-027) and was not fitted separately.

  points   noised fresh points decide (the H1 stop condition); training and path
           points are printed beside them
  band     D-028: noise levels whose median gap on fresh points is at least 0.1
           of the run's largest; 0.05 and 0.2 are printed beside it, as D-028 asks
  window   per run, from the end of its tau_gen bracket (D-024) to the start of
           its tau_mem bracket (D-014), both read from stored rows

  P1a      u = unexplained share. Per run: mean of u over the window's
           checkpoints and the band. Holds at one n if the mean over seeds is
           below the baseline's for the best family. Beside it: medians, and a
           mean in which each checkpoint counts by the stretch of log step it
           stands for (most stored checkpoints are early in the window)
  P1b      the fitted parameter at one checkpoint is the mean over the band of
           log2 h or log2 K. Change in the window: the end-to-end change of a
           straight line fitted against log step. Spread: largest minus smallest
           window mean over the seeds at that n. Holds at one n if the mean
           absolute change is below the spread. Also printed: the signed change,
           and the window mean by n (blur theory: h falls with n; K should rise)
  P1c      floor: the median parameter over the window. The parameter leaves it
           at the first checkpoint from the window's start on where log2 h is
           below the floor by 1 or more, or log2 K above it by 1 or more (a
           factor of 2), still true at the next two checkpoints. Holds if
           step / n, averaged over seeds on a log scale, differs across n by a
           smaller factor than the widest factor between seeds at one n. Margins
           of 0.5 and 2 are printed beside it. A run that never leaves is "none"

Reads stored tables only, trains nothing, saves nothing.

    uv run python scripts/h1_read_stage1.py --seeds 0 1 2 3 4
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from r2_read_early import read_early

from interlude.config import load_config

NS = [256, 512, 1024, 2048]
FAMILIES = ("baseline", "blur", "best K")
SHARES = (0.1, 0.05, 0.2)
MARGINS = (1.0, 0.5, 2.0)
GUARD = 2


@dataclass
class Run:
    n: int
    seed: int
    start: int
    end: int
    gap: dict[float, float]
    u: dict[tuple[str, str, int, float], float]  # (family, set, step, level)
    knob: dict[tuple[str, int, float], float]  # (family, step, level), fresh, log2
    steps: list[int]

    def band(self, share: float) -> list[float]:
        top = max(self.gap.values())
        return [t for t, g in self.gap.items() if g >= share * top]

    def window(self) -> list[int]:
        return [s for s in self.steps if self.start <= s <= self.end]

    def weights(self) -> list[float]:
        """Stretch of log step nearest to each window checkpoint."""
        logs = [math.log(s) for s in self.window()]
        mids = [logs[0]] + [(a + b) / 2 for a, b in zip(logs, logs[1:], strict=False)] + [logs[-1]]
        return [b - a for a, b in zip(mids, mids[1:], strict=False)]

    def shares(self, family: str, points: str, share: float = 0.1) -> list[list[float]]:
        band = self.band(share)
        return [[self.u[family, points, s, t] for t in band] for s in self.window()]

    def path(self, family: str) -> dict[int, float]:
        band = self.band(0.1)
        return {s: statistics.fmean(self.knob[family, s, t] for t in band) for s in self.steps}


def load(n: int, seed: int, tables: Path, results: Path) -> Run:
    grouped = Path(f"configs/r2_stage2g_n{n}.yaml")
    run_id = load_config(grouped).run_id(seed)
    e = read_early(Path(f"configs/r2_early_n{n}.yaml"), grouped, seed, results)
    gen_at = e.gen_at(e.g.tol)
    if gen_at is None or e.g.mem_at is None:
        raise SystemExit(f"{run_id}: no window (tau_gen or tau_mem not read)")
    u: dict[tuple[str, str, int, float], float] = {}
    knob: dict[tuple[str, int, float], float] = {}
    gaps: dict[float, list[float]] = defaultdict(list)
    for table in ("pilot", "family4"):
        with (tables / table / f"{run_id}.csv").open() as handle:
            for r in csv.DictReader(handle):
                step, t, points = int(r["step"]), float(r["noise_level"]), r["eval_set"]
                if table == "pilot":
                    # A missing baseline means no copying-versus-true gap: never in the band.
                    u["baseline", points, step, t] = float(r["u_baseline"] or "nan")
                    u["blur", points, step, t] = float(r["u_blur"] or "nan")
                    if points == "fresh":
                        knob["blur", step, t] = math.log2(float(r["h_blur"]))
                        gaps[t].append(float(r["gap"]))
                else:
                    u["best K", points, step, t] = float(r["u_best"] or "nan")
                    if points == "fresh":
                        knob["best K", step, t] = math.log2(int(r["k_best"]))
    gap = {t: statistics.median(g) for t, g in gaps.items()}
    steps = sorted({k[1] for k in knob})
    start, end = e.centres[gen_at], e.g.centres[e.g.last]
    return Run(n, seed, start, end, gap, u, knob, steps)


def flat(rows: list[list[float]]) -> list[float]:
    return [v for row in rows for v in row]


def read_p1a(runs: dict[int, list[Run]]) -> None:
    print("\nP1a. Mean unexplained share in the window and band (0 explains all, 1 nothing)")
    print("  fresh points, per seed: baseline / blur / best K")
    for n, rs in runs.items():
        cells = []
        for r in rs:
            m = [statistics.fmean(flat(r.shares(f, "fresh"))) for f in FAMILIES]
            cells.append("/".join(f"{v:.3f}" for v in m))
        print(f"  n {n:5d}: " + "  ".join(cells))

    def table(title: str, value: Callable[[Run, str], float]) -> None:
        print(f"  {title}: mean over seeds, and seeds below the baseline")
        for n, rs in runs.items():
            per = {f: [value(r, f) for r in rs] for f in FAMILIES}
            base = per["baseline"]
            line = f"    n {n:5d}: baseline {statistics.fmean(base):.3f}"
            for f in FAMILIES[1:]:
                wins = sum(a < b for a, b in zip(per[f], base, strict=True))
                line += f"   {f} {statistics.fmean(per[f]):.3f} ({wins} of {len(rs)})"
            best = min(FAMILIES[1:], key=lambda f: statistics.fmean(per[f]))
            holds = statistics.fmean(per[best]) < statistics.fmean(base)
            print(line + f"   best family {best}: {'below' if holds else 'not below'} baseline")

    table("MAIN, fresh, plain mean", lambda r, f: statistics.fmean(flat(r.shares(f, "fresh"))))
    table("fresh, median", lambda r, f: statistics.median(flat(r.shares(f, "fresh"))))
    table(
        "fresh, weighted by log step",
        lambda r, f: float(
            np.average(
                [statistics.fmean(v) for v in r.shares(f, "fresh")],
                weights=r.weights(),
            )
        ),
    )
    for share in SHARES[1:]:
        table(
            f"fresh, plain mean, band share {share}",
            lambda r, f, share=share: statistics.fmean(flat(r.shares(f, "fresh", share))),
        )
    for points in ("train", "path"):
        table(
            f"{points} points, plain mean",
            lambda r, f, points=points: statistics.fmean(flat(r.shares(f, points))),
        )


def read_p1b(runs: dict[int, list[Run]]) -> None:
    print("\nP1b. Fitted parameter in the window, log2 (a change of 1 is a factor of 2)")
    for f in FAMILIES[1:]:
        print(f"  {f}")
        for n, rs in runs.items():
            levels, changes = [], []
            for r in rs:
                path = r.path(f)
                x = np.array([math.log(s) for s in r.window()])
                y = np.array([path[s] for s in r.window()])
                changes.append(float(np.polyfit(x, y, 1)[0] * (x[-1] - x[0])))
                levels.append(float(y.mean()))
            spread = max(levels) - min(levels)
            size = statistics.fmean(abs(c) for c in changes)
            print(
                f"    n {n:5d}: window mean {statistics.fmean(levels):+.3f}"
                f" (seeds {' '.join(f'{v:+.3f}' for v in levels)}), spread {spread:.3f};"
                f" change {' '.join(f'{c:+.3f}' for c in changes)}, mean size {size:.3f}:"
                f" {'below' if size < spread else 'not below'} spread"
            )


def leaves(r: Run, family: str, margin: float) -> int | None:
    path = r.path(family)
    floor = statistics.median(path[s] for s in r.window())
    sign = -1 if family == "blur" else 1
    later = [s for s in r.steps if s >= r.start]
    for i in range(len(later) - GUARD):
        if all(sign * (path[later[i + j]] - floor) >= margin for j in range(GUARD + 1)):
            return later[i]
    return None


def read_p1c(runs: dict[int, list[Run]]) -> None:
    print("\nP1c. Step at which the parameter leaves its floor, per seed, and step / n")
    for f in FAMILIES[1:]:
        for margin in MARGINS:
            print(f"  {f}, margin {margin} in log2{' (MAIN)' if margin == 1 else ''}")
            centre, factors, complete = [], [], True
            for n, rs in runs.items():
                found = [leaves(r, f, margin) for r in rs]
                got = [s / n for s in found if s is not None]
                cells = " ".join(f"{s:,}" if s else "none" for s in found)
                before = sum(s is not None and s <= r.end for s, r in zip(found, rs, strict=True))
                line = f"    n {n:5d}: {cells}; {before} of {len(rs)} inside the window"
                if len(got) < len(rs):
                    complete = False
                if got:
                    centre.append(statistics.geometric_mean(got))
                    factors.append(max(got) / min(got))
                    line += f"; step / n about {centre[-1]:.0f}, seeds differ x{factors[-1]:.2f}"
                print(line)
            if complete:
                across, within = max(centre) / min(centre), max(factors)
                verdict = "holds" if across < within else "does not hold"
                print(f"    across n x{across:.2f}, widest between seeds x{within:.2f}: {verdict}")
            else:
                print("    not read: some run never leaves its floor")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--tables", type=Path, default=Path("results/tables/h1"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = {n: [load(n, s, args.tables, args.results) for s in args.seeds] for n in NS}

    print(
        f"H1 stage 1, seeds {' '.join(map(str, args.seeds))}. Exploratory. Families 1 and 4 only."
    )
    print("windows (steps), checkpoints inside, noise levels in the band at shares 0.1, 0.05, 0.2")
    for n, rs in runs.items():
        for r in rs:
            sizes = ", ".join(str(len(r.band(s))) for s in SHARES)
            print(
                f"  n {n:5d} seed {r.seed}: {r.start:,} to {r.end:,};"
                f" {len(r.window())} checkpoints; band {sizes}"
            )
    read_p1a(runs)
    read_p1b(runs)
    read_p1c(runs)


if __name__ == "__main__":
    main()
