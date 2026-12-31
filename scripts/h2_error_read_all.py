"""Print the score-error numbers of F-024 and F-025 that the two plan scripts do not.

Reads stored tables only; prints only; about a minute and 1 GB (the tables are loaded
once). Adapted from the sceptic pass's scratch scripts (`docs/research/sceptic-F-024-F-025.md`);
everything here was read after the fact and decides nothing.

    uv run python scripts/h2_error_read_all.py

Centres, C, min and peak are the frozen reader's (checked against `choose_centres`), the
fall centre is the first centre after the peak with copy share at least 0.5, and E_t(c) is
err_true at level t averaged over the five member checkpoints, as in `h2_error_rule.py`.

What it prints:
- cells A and B, per level: median over seeds of the rank correlation of E_t with time and
  of the change in rho from min to peak (read from the step-1 CSVs);
- per cell, fresh points: in how many seed-levels "up" and "down" share a sign (a level
  like that cannot follow the dip), and the fall centre's copy share;
- the chance that one level follows the dip in 4 or more of 5 seeds at a per-seed rate of
  0.2 and of 1/3;
- per level, in how many of the 15 seeds E_t(peak) lies above the straight line (in steps)
  from E_t(min) to E_t(fall);
- per cell and level, on the path set: in how many seeds the level follows the dip.
"""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from h2_cause_mean import choose_centres
from h2_confirm_read import find_dip, on_grid
from h2_read_stored import RESULTS, members, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

TABLES = Path("results/tables/h2")
FALL_COPY = 0.5
CELLS = {
    "A": ("configs/h2_conf_d16_n192.yaml", [20, 21, 22, 23, 24], "d16_n192"),
    "B": ("configs/h2_conf_d24_n160.yaml", [20, 21, 22, 23, 24], "d24_n160"),
    "D": ("configs/h2_wide_d32_n128_s33_more.yaml", [30, 31, 32, 33, 34], "d32_n128"),
}


def at_least(k: int, n: int, p: float) -> float:
    """P(at least k successes of n) for a per-trial chance p."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def step1_medians() -> None:
    print("=== cells A and B, per level: median time correlation and median change in rho")
    for cell in ("A", "B"):
        with (TABLES / f"error_track_{CELLS[cell][2]}.csv").open() as f:
            rows = list(csv.DictReader(f))
        print(f"cell {cell}")
        for t in sorted({float(r["noise_level"]) for r in rows}):
            rs = [r for r in rows if float(r["noise_level"]) == t]
            time = [float(r["kappa_time"]) for r in rs]
            rho = [float(r["d_rho"]) for r in rs if r["d_rho"] != ""]
            print(
                f"  t {t:<8.4g} time {statistics.median(time):+.2f} (lowest {min(time):+.2f});"
                f" d_rho {statistics.median(rho):+.3f}"
            )


def main() -> None:
    step1_medians()
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    above: dict[float, int] = defaultdict(int)
    seen = 0
    for cell, (cfg, seeds, _) in CELLS.items():
        path = Path(cfg)
        config = load_config(path)
        joined = config.source is not None and config.source.kind == "continue"
        shape = config.source.config if config.source is not None else path
        check = choose_centres(path, seeds)
        curves, rowsets = [], []
        for seed in seeds:
            ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
            rows = {r.step: r for r in samples if r.run_id in ids}
            errs = [r for r in errors if r.run_id in ids]
            curves.append(on_grid(read_curve(shape, seed, list(rows.values()), errs)))
            rowsets.append(errs)
        spread = statistics.median(
            max(v) - min(v) for v in zip(*(c.quality for c in curves), strict=True)
        )
        same_sign = total = 0
        path_follows: dict[float, int] = defaultdict(int)
        copy_at_fall = []
        for curve, errs in zip(curves, rowsets, strict=True):
            _, peak = find_dip(curve, spread)
            low, top = peak.low, peak.top
            if (curve.centres[low], curve.centres[top]) != check[curve.seed]:
                raise SystemExit(f"cell {cell} seed {curve.seed}: centres differ; nothing read")
            fall = next(
                (i for i in range(top + 1, len(curve.centres)) if curve.copies[i] >= FALL_COPY),
                len(curve.centres) - 1,
            )
            copy_at_fall.append(curve.copies[fall])
            cmin, cpk, cfall = curve.centres[low], curve.centres[top], curve.centres[fall]
            by = {(r.eval_set, r.step, r.noise_level): r.err_true for r in errs}
            levels = sorted({t for (_, _, t) in by})

            def e(ev: str, c: int, t: float, by: dict = by) -> float:
                return statistics.fmean(float(by[(ev, s, t)]) for s in members(c))

            seen += 1
            for t in levels:
                lo, hi, end = e("fresh", cmin, t), e("fresh", cpk, t), e("fresh", cfall, t)
                up, down = hi - lo, end - hi
                total += 1
                same_sign += (up > 0) == (down > 0)
                line = lo + (end - lo) * (cpk - cmin) / (cfall - cmin)
                above[t] += hi > line
                plo, phi, pend = e("path", cmin, t), e("path", cpk, t), e("path", cfall, t)
                path_follows[t] += phi - plo > 0 and pend - phi < 0
        print(f"\n=== cell {cell}")
        print(f"fresh: up and down share a sign in {same_sign} of {total} seed-levels")
        print(f"copy share at the fall centre {min(copy_at_fall):.2f} to {max(copy_at_fall):.2f}")
        print(
            "path set, seeds following the dip per level: "
            + ", ".join(f"{t:.4g}: {k}" for t, k in sorted(path_follows.items()))
        )
    print("\n=== chance one level follows the dip in 4 or more of 5 seeds")
    print(f"per-seed rate 0.2: {at_least(4, 5, 0.2):.3f}; rate 1/3: {at_least(4, 5, 1 / 3):.3f}")
    print(f"\n=== E_t(peak) above the straight line from min to fall, of {seen} seeds")
    print(", ".join(f"{t:.4g}: {k}" for t, k in sorted(above.items())))


if __name__ == "__main__":
    main()
