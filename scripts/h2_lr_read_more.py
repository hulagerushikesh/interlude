"""H2 half learning rate: what the plan's zeroing hides (reported after the fact, decides nothing).

`h2_lr_read.py` sets a seed's ratios to 0 when the half-rate run has no dip by the frozen
rule (`H2_LR_PLAN.md` section 3). This prints, from the stored rows and the reader's own
table, what lies under that: each run's W and copy share on the centres 20,126 to 405,038,
the frozen rule's pieces (rise, fall after the peak, noise spread, tolerance), and the rise
and squeeze ratios computed at each run's own min and peak without the zeroing.

Reads only; writes nothing.

    uv run python scripts/h2_lr_read_more.py
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

from h2_cause_mean import run_ids
from h2_dense_read import read_cell
from h2_lr_read import CENTRES, FALL_COPY
from h2_read_stored import RESULTS, members, noise_tolerance

from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table

HALF = Path("configs/h2_lr_half_d16_n192.yaml")
PARTNER = Path("configs/h2_conf_d16_n192.yaml")
TRACE = Path("results/tables/h2/trace_d16_n192.csv")
TABLE = Path("results/tables/h2/lr_half_d16_n192.csv")
SEEDS = [20, 21, 22, 23, 24]


def main() -> None:
    spread_h, half = read_cell(HALF, SEEDS, CENTRES)
    spread_p, partner = read_cell(PARTNER, SEEDS, CENTRES)
    print(f"noise spread S on these centres: half rate {spread_h:.4f}, partner {spread_p:.4f}")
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
    rises, squeezes = [], []
    for (ch, dip_h, ph), (cp, dip_p, pp) in zip(half, partner, strict=True):
        seed = ch.seed
        print(f"seed {seed}")
        for name, c in (("half", ch), ("partner", cp)):
            print(
                f"  {name:>7} W:   "
                + " ".join(f"{q:.3f}" for q in c.quality)
                + f"\n  {name:>7} copy: "
                + " ".join(f"{v:.2f}" for v in c.copies)
            )
        top_copy = ch.copies[ph.top]
        print(
            f"  half: dip {dip_h}; min {CENTRES[ph.low]:,} peak {CENTRES[ph.top]:,} rise"
            f" {ph.rise:+.4f} fall after peak {ph.fall:+.4f} (needs > max(S, tol) ="
            f" {max(spread_h, ch.tol):.4f}); copy share at peak {top_copy:.2f};"
            f" lowest W after the peak {min(ch.quality[ph.top :]):.3f} at"
            f" {CENTRES[ph.top + ch.quality[ph.top :].index(min(ch.quality[ph.top :]))]:,}"
        )
        print(
            f"  partner: dip {dip_p}; min {CENTRES[pp.low]:,} peak {CENTRES[pp.top]:,} rise"
            f" {pp.rise:+.4f} fall after peak {pp.fall:+.4f} (needs > max(S, tol) ="
            f" {max(spread_p, cp.tol):.4f}); tol half {ch.tol:.4f}, partner {cp.tol:.4f}"
        )
        ids_h, ids_p = run_ids(HALF, seed)[1], run_ids(PARTNER, seed)[1]

        def w_mean(ids: set[str], centre: int) -> float:
            rows = {r.step: r for r in samples if r.run_id in ids}
            values = [rows[s].sliced_wasserstein for s in members(centre)]
            return statistics.fmean(v for v in values if v is not None)

        rows_p = {r.step: r for r in samples if r.run_id in ids_p}
        w_p = {
            k: r.sliced_wasserstein for k, r in rows_p.items() if r.sliced_wasserstein is not None
        }
        short = [
            c
            for c in sorted(w_p)
            if ((3000 <= c <= 13000 and c % 1000 == 0) or c >= 20126)
            and c <= 405038
            and all(m in w_p for m in members(c))
        ]
        print(
            "  partner tol on its own checkpoints up to 405,038 only:"
            f" {noise_tolerance(short, w_p):.4f}"
        )
        rise_h = w_mean(ids_h, CENTRES[ph.top]) - w_mean(ids_h, CENTRES[ph.low])
        rise_p = w_mean(ids_p, CENTRES[pp.top]) - w_mean(ids_p, CENTRES[pp.low])

        def c_mean(table: dict[tuple[int, int], float], centre: int, seed: int = seed) -> float:
            return statistics.fmean(table[(seed, s)] for s in members(centre))

        sq_h = c_mean(c_half, CENTRES[ph.low]) - c_mean(c_half, CENTRES[ph.top])
        sq_p = c_mean(c_part, CENTRES[pp.low]) - c_mean(c_part, CENTRES[pp.top])
        rises.append(rise_h / rise_p)
        squeezes.append(sq_h / sq_p)
        fall_h = next(i for i, v in enumerate(ch.copies) if i > ph.top and v >= FALL_COPY)
        print(
            f"  without the zeroing: rise ratio {rise_h / rise_p:.2f}"
            f" ({rise_h:+.4f} / {rise_p:+.4f}); squeeze ratio {sq_h / sq_p:.2f}"
            f" ({sq_h:+.3f} / {sq_p:+.3f}); half-rate fall {CENTRES[fall_h]:,}"
        )
    print(
        f"without the zeroing: rise ratio median {statistics.median(rises):.2f}"
        f" (above 1 in {sum(r > 1 for r in rises)} of 5); squeeze ratio median"
        f" {statistics.median(squeezes):.2f} (above 1 in {sum(s > 1 for s in squeezes)} of 5)"
    )
    by: dict[str, int] = defaultdict(int)
    for _c, dip, _ in half:
        by["dip" if dip else "no dip"] += 1
    print(f"half-rate runs by the frozen rule: {dict(by)}")


if __name__ == "__main__":
    main()
