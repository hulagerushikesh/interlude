"""Read the C1 pilot (d = 16, n = 384, seed 100) and apply the pilot rules.

Exploratory; never part of the confirmation reading (ANALYSIS_PLAN.md, section 2).
Reads stored rows only, saves nothing, prints only.

  tau_mem   D-014 on group centres, as `r2_read_groups.py` (D-023 groups of five
            checkpoints 1,000 apart; centres 3,000 to 13,000 and the grid)
  P         mean group W over the grid centres from 20,126 on, before the
            tau_mem bracket (D-024)
  S         W at step 200
  tau_gen   fall-to-P 0.75 (ANALYSIS_PLAN.md, section 4), `crossing` from
            `r2_drop_time.py`, read on the single checkpoints up to 6,000.
            Reported on all of them (100 apart to 3,000, then 200 apart) and,
            beside it, on the 200-apart subset that the R2 early runs had

Then the pilot rules 2.1 to 2.3, mechanically:
  2.1  run length: the grid (centres about 1.35 apart) up to the first centre at or
       above 2.5 * m * n / 384, m the high end of the tau_mem bracket
  2.2  early spacing: multiply every early step by ceil(c / 1,500) if c > 1,500
  2.3  stop if no copying by 300,000 or tau_gen undefined

    uv run python scripts/c1_read_pilot.py
"""

import argparse
import math
from pathlib import Path

from r2_drop_time import crossing, readings
from r2_read_groups import read_groups, statistics_mean
from r2_read_times import bracket

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table

CONFIG = Path("configs/c1_pilot_d16_n384.yaml")
SEED = 100
GRID_FROM = 20126
EARLY_END = 6000
NS = [192, 384, 768, 1536]


def grid_to(target: float) -> list[int]:
    """R2 grid centres up to the first one at or above target.

    The R2 grid is 20 log-spaced steps from 1,000 to 300,000, rounded:
    round(1,000 * 300^(k/19)), so centres about 1.35 apart. From k = 10 this gives
    20,126, 27,172, ..., 300,000, 405,038, 546,853, 738,322 exactly as in the R2
    and pilot configs; here it is simply continued."""
    out, k = [], 10
    while True:
        c = round(1000 * 300 ** (k / 19))
        out.append(c)
        if c >= target:
            return out
        k += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    g = read_groups(CONFIG, SEED, args.results)
    centres = g.centres
    print(f"run {g.run_id}; {g.checkpoints} checkpoints, {len(centres)} group centres")
    print(f"tau_mem (D-014, group centres): {bracket(centres, g.mem_at)}")
    for c, v in zip(centres, g.means, strict=True):
        print(f"  centre {c:>7,}  mean W {v:.4f}")

    grid = [
        v
        for c, v in zip(centres[: g.last + 1], g.means[: g.last + 1], strict=True)
        if c >= GRID_FROM
    ]
    stop = []
    if g.mem_at is None:
        stop.append("no copying by the last centre")
    if len(grid) < 2:
        stop.append(f"only {len(grid)} grid groups before copying; P undefined")
    p = statistics_mean(grid) if grid else float("nan")
    print(f"P = {p:.4f} from {len(grid)} grid groups before copying")

    config = load_config(CONFIG)
    run_id = config.run_id(SEED)
    w = {
        r.step: float(r.sliced_wasserstein)
        for r in read_table(args.results, SampleMetricRow)
        if r.run_id == run_id and r.sliced_wasserstein is not None and r.step <= EARLY_END
    }
    steps = sorted(w)
    s = w[200]
    print(f"S = W at 200 = {s:.4f}")
    print("early W: " + ", ".join(f"{t}:{w[t]:.3f}" for t in steps))
    c = None
    for label, sub in (
        ("all early checkpoints", steps),
        ("200-apart subset", [t for t in steps if t % 200 == 0]),
    ):
        print(label)
        for name, thr in readings(s, p).items():
            t = crossing(sub, [w[x] for x in sub], thr)
            print(
                f"  {name:<14} threshold {thr:.4f}  time {t:,.0f}"
                if t
                else f"  {name:<14} threshold {thr:.4f}  never held"
            )
            if label == "all early checkpoints" and name == "fall-to-P 0.75":
                c = t
    if c is None:
        stop.append("primary tau_gen undefined")

    print("pilot rules")
    if stop or c is None or g.mem_at is None:
        print("  2.3 STOP: " + "; ".join(stop))
        return
    m = centres[g.mem_at]
    print(f"  2.3 passes: copying by {m:,} ({bracket(centres, g.mem_at)}); tau_gen {c:,.0f}")
    print(f"  2.1 m = {m:,}")
    for n in NS:
        target = 2.5 * m * n / 384
        gr = grid_to(target)
        print(
            f"    n = {n:>5}: target {target:>10,.0f}; last centre {gr[-1]:>9,} "
            f"({len(gr)} grid centres)"
        )
    k = math.ceil(c / 1500) if c > 1500 else 1
    print(f"  2.2 c = {c:,.0f}: early steps multiplied by {k}")


if __name__ == "__main__":
    main()
