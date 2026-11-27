"""Read confirmation C1 and apply its pass conditions (ANALYSIS_PLAN.md, sections 4 to 6).

Fixed before seed 10 starts; not changed afterwards (ANALYSIS_PLAN.md, section 7).
Reads stored rows only, saves nothing, prints only. Its output, unedited, goes
into FINDINGS.md.

Per run (one per n and seed):
  centres   groups of five checkpoints 1,000 apart (D-023), at R2's centres only:
            3,000 to 13,000 every 1,000, then the R2 grid from 20,126 on. The C1
            runs' dense early checkpoints also complete groups centred 2,200 to
            4,000 every 200; they are not centres here, so groups match R2's
  tau_mem   D-014 on those centres: first centre whose copy share is clearly
            above chance, still so at the next two; a bracket
  P         mean group W over the grid centres before the tau_mem bracket
            (at least two, else tau_gen is undefined)
  S         W at step 200
  tau_gen   primary, "three quarters of the fall": threshold
            exp(log P + 1/4 (log S - log P)); the first single checkpoint up to
            6,000 at or below it and still so at the next two, placed by
            straight-line interpolation of log W (`crossing`, r2_drop_time.py)

Over all runs: least-squares slope of log tau against log n (tau_mem through
bracket middles sqrt(low * high)), 95% ranges from 1,000 resamples of whole seeds
(generator seed 0); the tau_mem - tau_gen difference uses the same resamples.
C1 confirms the claim in kind if (1) the tau_mem range lies above 0.5, (2) the
tau_gen range lies inside -0.5 to 0.5, (3) the difference's range lies above 0.5.
An open bracket or undefined tau_gen anywhere: that slope is not fitted and C1
does not confirm. The verdict is given only for seeds 10 to 14 with all 20 runs.

Reported beside it, not deciding: half the fall and S/4 (slopes), the D-024
tolerance reading and tau_mem / tau_gen (per run), whether the tau_gen range lies
inside -0.25 to 0.25 and whether it contains 0.

--check-r2 reads the exploratory R2 runs (d = 8, seeds 0 to 4, early run plus
grouped run) the same way; it must give the r2_drop_time.py numbers (three
quarters 0.15, 0.04 to 0.29; half 0.05, 0.02 to 0.07; S/4 -0.05, -0.09 to -0.01)
before anything new is read.

    uv run python scripts/c1_read.py --check-r2
    uv run python scripts/c1_read.py --seeds 10 11 12 13 14
"""

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from r2_drop_time import crossing
from r2_read_times import bracket, first_held, wilson

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of

C1_NS = [192, 384, 768, 1536]
C1_SEEDS = [10, 11, 12, 13, 14]
R2_NS = [256, 512, 1024, 2048]
R2_SEEDS = [0, 1, 2, 3, 4]
GRID_FROM = 20126
EARLY_END = 6000
D024_END = 5600  # last 200-apart early group centre (5,200 to 6,000)
DRAWS = 1000
BOUND = 0.5
STRICT = 0.25


def r2_centres() -> set[int]:
    grid = {round(1000 * 300 ** (k / 19)) for k in range(10, 40)}
    return set(range(3000, 13001, 1000)) | grid


def group(c: int, spacing: int) -> list[int]:
    return [c + j * spacing for j in range(-2, 3)]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


@dataclass
class Run:
    """One run read by section 4."""

    label: str
    centres: list[int]
    mem_at: int | None
    s: float
    p: float | None
    gen: dict[str, float | None]  # threshold name -> time
    d024: str

    def mem_ends(self) -> tuple[float, float] | None:
        """(low, high) of a closed tau_mem bracket, else None."""
        if self.mem_at is None or self.mem_at == 0:
            return None
        return float(self.centres[self.mem_at - 1]), float(self.centres[self.mem_at])


def read_run(
    grouped_path: Path, early_path: Path, seed: int, rows: list[SampleMetricRow]
) -> Run | None:
    grouped, early = load_config(grouped_path), load_config(early_path)
    m = experiment_of(grouped).samples
    gid, eid = grouped.run_id(seed), early.run_id(seed)
    by_step = {r.step: r for r in rows if r.run_id == gid and r.sliced_wasserstein is not None}
    w_early = {
        r.step: float(r.sliced_wasserstein)
        for r in rows
        if r.run_id == eid and r.sliced_wasserstein is not None and r.step <= EARLY_END
    }
    if not by_step or not w_early:
        return None
    w = {t: float(r.sliced_wasserstein or 0.0) for t, r in by_step.items()}
    allowed = r2_centres()
    centres = [
        c for c in sorted(by_step) if c in allowed and all(t in by_step for t in group(c, 1000))
    ]
    means = [mean([w[t] for t in group(c, 1000)]) for c in centres]

    mem: list[bool | None] = []
    for c in centres:
        r = by_step[c]
        if r.copy_share is None or r.copy_baseline is None:
            mem.append(None)
        else:
            mem.append(wilson(r.copy_share, m)[0] > wilson(r.copy_baseline, m)[1])
    mem_at = first_held(mem)
    last = mem_at - 1 if mem_at is not None else len(centres) - 1
    grid = [
        v for c, v in zip(centres[: last + 1], means[: last + 1], strict=True) if c >= GRID_FROM
    ]
    p = mean(grid) if len(grid) >= 2 else None

    steps = sorted(w_early)
    s = w_early[200]
    gen: dict[str, float | None] = {"three quarters": None, "half": None, "S/4": None}
    thresholds = {"S/4": s / 4}
    if p is not None:
        thresholds["three quarters"] = math.exp(math.log(p) + 0.25 * (math.log(s) - math.log(p)))
        thresholds["half"] = math.exp(math.log(p) + 0.5 * (math.log(s) - math.log(p)))
    for name, thr in thresholds.items():
        gen[name] = crossing(steps, [w_early[t] for t in steps], thr)

    # D-024 beside it: early groups of five 200 apart to 5,600, then the centres
    # above; tolerance 2 sqrt(2) s / sqrt(5) from non-overlapping 1,000-apart groups.
    d024 = "undefined (no level)"
    if p is not None and last >= 0:
        chosen: list[int] = []
        for c in centres[: last + 1]:
            if not chosen or c - chosen[-1] >= 5000:
                chosen.append(c)
        leftover = 0.0
        for c in chosen:
            x = np.array(group(c, 1000), dtype=float)
            y = np.array([w[t] for t in group(c, 1000)])
            leftover += float(((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2).sum())
        tol = 2 * math.sqrt(2) * math.sqrt(leftover / (3 * len(chosen))) / math.sqrt(5)
        e_centres = [
            c
            for c in sorted(w_early)
            if c <= D024_END and c % 200 == 0 and all(t in w_early for t in group(c, 200))
        ]
        merged = e_centres + [c for c in centres[: last + 1] if c > D024_END]
        merged_means = [mean([w_early[t] for t in group(c, 200)]) for c in e_centres] + [
            v for c, v in zip(centres[: last + 1], means[: last + 1], strict=True) if c > D024_END
        ]
        d024 = bracket(merged, first_held([v <= p + tol for v in merged_means]))
    return Run(gid, centres, mem_at, s, p, gen, d024)


def slope(ns: list[int], taus: list[float]) -> float:
    return float(np.polyfit(np.log(ns), np.log(taus), 1)[0])


def fit(
    ns: list[int], per_seed: list[list[float]], picks: list[list[int]]
) -> tuple[float, list[float]]:
    b = slope(ns * len(per_seed), [t for ts in per_seed for t in ts])
    draws = [slope(ns * len(pick), [t for i in pick for t in per_seed[i]]) for pick in picks]
    return b, draws


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--check-r2", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.check_r2 == bool(args.seeds):
        raise SystemExit("give exactly one of --check-r2 or --seeds")

    if args.check_r2:
        ns, seeds = R2_NS, R2_SEEDS
        paths = {
            n: (Path(f"configs/r2_stage2g_n{n}.yaml"), Path(f"configs/r2_early_n{n}.yaml"))
            for n in ns
        }
        print("CHECK on the exploratory R2 runs (d = 8); not part of C1")
    else:
        ns, seeds = C1_NS, args.seeds
        paths = {
            n: (Path(f"configs/c1_d16_n{n}.yaml"), Path(f"configs/c1_d16_n{n}.yaml")) for n in ns
        }

    rows = list(read_table(args.results, SampleMetricRow))
    runs: dict[int, list[Run | None]] = {
        seed: [read_run(paths[n][0], paths[n][1], seed, rows) for n in ns] for seed in seeds
    }

    print(f"runs: n = {', '.join(map(str, ns))}; seeds {', '.join(map(str, seeds))}")
    complete = True
    for seed, rs in runs.items():
        for n, r in zip(ns, rs, strict=True):
            if r is None:
                complete = False
                print(f"  seed {seed:>2} n {n:>5}: no stored rows (missing or failed)")
                continue
            ends = r.mem_ends()
            mid = math.sqrt(ends[0] * ends[1]) if ends else None
            g = r.gen["three quarters"]
            p = f"{r.p:.4f}" if r.p is not None else "undefined"
            gtxt = f"{g:,.0f}" if g is not None else "undefined"
            ratio = f"{mid / g:.0f}" if mid and g else "-"
            side = "  ".join(
                f"{k} {v:,.0f}" if v is not None else f"{k} never held"
                for k, v in r.gen.items()
                if k != "three quarters"
            )
            print(
                f"  seed {seed:>2} n {n:>5}: tau_mem {bracket(r.centres, r.mem_at)}  "
                f"tau_gen {gtxt}  (S {r.s:.3f}, P {p})  tau_mem/tau_gen {ratio}"
            )
            print(f"      beside: {side}  D-024 {r.d024}")

    rng = np.random.default_rng(0)
    picks = [list(rng.integers(0, len(seeds), len(seeds))) for _ in range(DRAWS)]
    one_seed = len(seeds) < 2

    def series(get: Callable[[Run], float | None]) -> list[list[float]] | None:
        out: list[list[float]] = []
        for rs in runs.values():
            vals: list[float] = []
            for r in rs:
                v = get(r) if r is not None else None
                if v is None:
                    return None
                vals.append(float(v))
            out.append(vals)
        return out

    def mem_mid(r: Run) -> float | None:
        e = r.mem_ends()
        return math.sqrt(e[0] * e[1]) if e else None

    results: dict[str, tuple[float, list[float]] | None] = {}
    named = {
        "tau_mem": mem_mid,
        "tau_gen (three quarters)": lambda r: r.gen["three quarters"],
        "half the fall": lambda r: r.gen["half"],
        "S/4": lambda r: r.gen["S/4"],
    }
    print("slopes of log tau against log n" + (" (one seed: no range)" if one_seed else ""))
    for name, get in named.items():
        data = series(get)
        if data is None:
            results[name] = None
            print(f"  {name:<26} not fitted (missing run, open bracket or undefined)")
            continue
        b, draws = fit(ns, data, picks)
        results[name] = (b, draws)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {name:<26} {b:.2f}" + ("" if one_seed else f"   95% range {lo:.2f} to {hi:.2f}"))

    mem_r, gen_r = results["tau_mem"], results["tau_gen (three quarters)"]
    diff = None
    if mem_r and gen_r:
        diff = (mem_r[0] - gen_r[0], [a - b for a, b in zip(mem_r[1], gen_r[1], strict=True)])
        lo, hi = np.percentile(diff[1], [2.5, 97.5])
        print(
            f"  {'tau_mem - tau_gen':<26} {diff[0]:.2f}"
            + ("" if one_seed else f"   95% range {lo:.2f} to {hi:.2f}")
        )

    if args.check_r2:
        return
    if sorted(seeds) != C1_SEEDS or not complete:
        print("verdict: none (needs seeds 10 to 14 with all 20 runs)")
        return
    print("pass conditions (ANALYSIS_PLAN.md, section 5)")

    def rng95(r: tuple[float, list[float]] | None) -> tuple[float, float] | None:
        if r is None:
            return None
        lo, hi = np.percentile(r[1], [2.5, 97.5])
        return float(lo), float(hi)

    m95, g95, d95 = rng95(mem_r), rng95(gen_r), rng95(diff)
    c1 = m95 is not None and m95[0] > BOUND
    c2 = g95 is not None and -BOUND < g95[0] and g95[1] < BOUND
    c3 = d95 is not None and d95[0] > BOUND
    print(f"  1. tau_mem range above 0.5:              {'PASS' if c1 else 'FAIL'}")
    print(f"  2. tau_gen range inside -0.5 to 0.5:     {'PASS' if c2 else 'FAIL'}")
    print(f"  3. difference range above 0.5:           {'PASS' if c3 else 'FAIL'}")
    print(f"  C1 {'CONFIRMS' if c1 and c2 and c3 else 'DOES NOT CONFIRM'} the claim in kind")
    if g95 is not None:
        print("reported, not deciding:")
        strict = -STRICT < g95[0] and g95[1] < STRICT
        print(f"  tau_gen range inside -0.25 to 0.25: {'yes' if strict else 'no'}")
        print(f"  tau_gen range contains 0: {'yes' if g95[0] <= 0 <= g95[1] else 'no'}")


if __name__ == "__main__":
    main()
