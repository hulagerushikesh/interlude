"""H2 half learning rate, step 2 under D-056: named category, side and chances of passing anyway.

D-056 reads the ratios at each run's own min and peak whatever the dip rule says. From the
step-1 tables (no redraw): the half-rate W from the stored rows, its c from
`h2_lr_read.py`'s table; the partner's W from the stored rows, its c from its trace table.
Per seed, rise and squeeze ratios with delta-method standard errors from the five members;
the squeeze ratio's median names the category and the side of 1. Chances that a cell of
five passes (median in the category and at least 4 of 5 on the side): (a) five seeds drawn
with replacement, ratios exact; (b) the same with each drawn ratio redrawn from a normal
with its standard error (seed 20270102). Reads only; writes nothing.

    uv run python scripts/h2_lr_prior.py
"""

import csv
import random
import statistics
from pathlib import Path

from h2_cause_mean import run_ids
from h2_dense_read import read_cell
from h2_lr_read import CENTRES, PRIOR_SEED, TRIALS, category, diff_se, passes, ratio_se
from h2_read_stored import RESULTS, members

from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table

HALF = Path("configs/h2_lr_half_d16_n192.yaml")
PARTNER = Path("configs/h2_conf_d16_n192.yaml")
TRACE = Path("results/tables/h2/trace_d16_n192.csv")
TABLE = Path("results/tables/h2/lr_half_d16_n192.csv")
SEEDS = [20, 21, 22, 23, 24]


def main() -> None:
    _, half = read_cell(HALF, SEEDS, CENTRES)
    _, partner = read_cell(PARTNER, SEEDS, CENTRES)
    c_half: dict[tuple[int, int], float] = {}
    with TABLE.open() as f:
        for row in csv.DictReader(f):
            c_half[(int(row["seed"]), int(row["step"]))] = float(row["c_not_copies"])
    c_part: dict[tuple[int, int], float] = {}
    with TRACE.open() as f:
        for row in csv.DictReader(f):
            if row["point"] == "end":
                c_part[(int(row["seed"]), int(row["step"]))] = float(row["c_not_copies"])
    samples = read_table(RESULTS, SampleMetricRow)
    ratios: dict[str, dict[int, tuple[float, float]]] = {"rise": {}, "squeeze": {}}
    for (ch, _, ph), (_, _, pp) in zip(half, partner, strict=True):
        seed = ch.seed
        out: dict[str, tuple[float, float]] = {}
        for label, cfg, peak, table in (
            ("half", HALF, ph, c_half),
            ("partner", PARTNER, pp, c_part),
        ):
            ids = run_ids(cfg, seed)[1]
            rows = {r.step: r for r in samples if r.run_id in ids}

            def w_of(centre: int, rows: dict[int, SampleMetricRow] = rows) -> list[float]:
                v = [rows[s].sliced_wasserstein for s in members(centre)]
                return [x for x in v if x is not None]

            def c_of(
                centre: int, table: dict[tuple[int, int], float] = table, seed: int = seed
            ) -> list[float]:
                return [table[(seed, s)] for s in members(centre)]

            w_lo, w_top = w_of(CENTRES[peak.low]), w_of(CENTRES[peak.top])
            c_lo, c_top = c_of(CENTRES[peak.low]), c_of(CENTRES[peak.top])
            out[f"{label}_rise"] = (
                statistics.fmean(w_top) - statistics.fmean(w_lo),
                diff_se(w_top, w_lo),
            )
            out[f"{label}_squeeze"] = (
                statistics.fmean(c_lo) - statistics.fmean(c_top),
                diff_se(c_lo, c_top),
            )
        for k in ("rise", "squeeze"):
            (a, sa), (b, sb) = out[f"half_{k}"], out[f"partner_{k}"]
            ratios[k][seed] = (a / b, ratio_se(a, sa, b, sb))
        print(
            f"seed {seed}: rise ratio {ratios['rise'][seed][0]:.2f}"
            f" ± {ratios['rise'][seed][1]:.2f}, squeeze ratio"
            f" {ratios['squeeze'][seed][0]:.2f} ± {ratios['squeeze'][seed][1]:.2f}"
        )
    rng = random.Random(PRIOR_SEED)
    for k in ("rise", "squeeze"):
        r = ratios[k]
        med = statistics.median(v for v, _ in r.values())
        cat, side = category(med), ("below" if med < 1 else "above")
        on_side = sum((v < 1) if side == "below" else (v > 1) for v, _ in r.values())
        a = b = 0
        for _ in range(TRIALS):
            pick = [rng.choice(SEEDS) for _ in range(5)]
            a += passes([r[s][0] for s in pick], cat, side)
            b += passes([rng.gauss(r[s][0], r[s][1]) for s in pick], cat, side)
        print(
            f"{k}: median {med:.2f}, category {cat}, {side} 1 in {on_side} of 5;"
            f" chance of passing anyway (a) {a / TRIALS:.3f} (b) {b / TRIALS:.3f}"
        )


if __name__ == "__main__":
    main()
