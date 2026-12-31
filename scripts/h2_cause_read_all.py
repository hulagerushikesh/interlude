"""Print every H2-cause number that no other committed script prints (F-019 to F-022).

Reads the stored cause tables only; trains and samples nothing; about 20 seconds and
1 GB. Adapted from the sceptic pass's check scripts (`docs/research/sceptic-F-019-F-022.md`).

    uv run python scripts/h2_cause_read_all.py

Words: W is the sliced Wasserstein distance to the true distribution (lower is better).
For the five-member tables (`H2_CAUSE_PLAN_2.md`), R_k is the summed drop in W over
five checkpoint pairs when band k uses the pre-rise network, divided by five times the
frozen reader's rise (C_peak - C_min). For the single-checkpoint tables
(`H2_CAUSE_PLAN.md`), R_k is the same ratio at one checkpoint pair.

What it prints:
- per cell: R per band and seed, band-6 per-pair values, the + blob shares, band counts;
- the cell D rule of `H2_CAUSE_PLAN_2.md` section 6, again;
- pooled counts over the three cells and the cell A versus cell B rank test;
- cell D: leave-one-pair-out outcomes and a rough no-effect model for the rule;
- single-checkpoint tables: R, true-score R, three-start standard deviation and range,
  blob shares, W of non-copies, the F-020 rule count, and true-score swaps in bands 3-5.
"""

import csv
import itertools
import math
import statistics as st
from dataclasses import dataclass
from pathlib import Path

from h2_confirm_read import find_dip, on_grid
from h2_read_stored import RESULTS, members, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

TABLES = Path("results/tables/h2")
BANDS = 7
HIGH = 6
THETA = 0.10
NEEDED = 4
CELLS = {
    "A": ("d16_n192", "configs/h2_conf_d16_n192.yaml", [20, 21, 22, 23, 24]),
    "B": ("d24_n160", "configs/h2_conf_d24_n160.yaml", [20, 21, 22, 23, 24]),
    "D": ("d32_n128", "configs/h2_wide_d32_n128_s33_more.yaml", [30, 31, 32, 33, 34]),
}


@dataclass
class Centres:
    """The frozen reader's choice for one seed."""

    dip: bool
    low: int
    top: int
    rise: float
    rows: dict[int, SampleMetricRow]


@dataclass
class Seed:
    """Five-member R for one seed."""

    r: list[float]
    per: list[list[float]]
    true6: float


def frozen(config_path: str, seeds: list[int]) -> tuple[float, dict[int, Centres]]:
    """Exactly the frozen reader's centre choice (as in `h2_confirm_read.main`)."""
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    config = load_config(Path(config_path))
    joined = config.source is not None and config.source.kind == "continue"
    shape = config.source.config if config.source is not None else Path(config_path)
    curves, rowsets = [], []
    for seed in seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        steps = [r.step for r in samples if r.run_id in ids]
        if len(steps) != len(set(steps)):
            raise SystemExit(f"seed {seed}: a step appears twice across joined runs")
        rows = {r.step: r for r in samples if r.run_id in ids}
        whole = read_curve(shape, seed, list(rows.values()), [r for r in errors if r.run_id in ids])
        curves.append(on_grid(whole))
        rowsets.append(rows)
    spread = st.median(max(v) - min(v) for v in zip(*(c.quality for c in curves), strict=True))
    out = {}
    for curve, rows in zip(curves, rowsets, strict=True):
        dip, p = find_dip(curve, spread)
        out[curve.seed] = Centres(dip, curve.centres[p.low], curve.centres[p.top], p.rise, rows)
    return spread, out


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def five_member(name: str) -> dict[int, Seed]:
    stem, config, seeds = CELLS[name]
    rows = read_csv(TABLES / f"cause_mean_{stem}.csv")
    spread, centres = frozen(config, seeds)
    print(f"\n=== cell {name} ({stem}), five-member R; S = {spread:.4f}")
    table: dict[int, Seed] = {}
    for seed in seeds:
        c = centres[seed]
        rs = [r for r in rows if int(r["seed"]) == seed]
        net = {int(r["step"]): float(r["w"]) for r in rs if r["swap"] == "network"}
        mins, tops = members(c.low), members(c.top)
        if sorted(net) != sorted(mins + tops):
            raise SystemExit(f"seed {seed}: CSV members differ from the frozen centres")
        for r in rs:
            if (
                r["swap"] == "network"
                and float(r["w"]) != c.rows[int(r["step"])].sliced_wasserstein
            ):
                raise SystemExit(f"seed {seed} step {r['step']}: no-swap W differs from stored row")
        denom = sum(net[p] - net[m] for m, p in zip(mins, tops, strict=True))
        if abs(denom - 5 * c.rise) > 1e-12:
            raise SystemExit(f"seed {seed}: denominator differs from five times the frozen rise")
        rise = denom / 5
        r_k, per = [], []
        for k in range(BANDS):
            e = {
                int(r["pair"]): float(r["w"])
                for r in rs
                if r["swap"] == "earlier" and int(r["band"]) == k
            }
            per.append([(net[tops[j]] - e[j]) / rise for j in range(5)])
            r_k.append(sum(net[tops[j]] - e[j] for j in range(5)) / denom)
        tr = {int(r["pair"]): float(r["w"]) for r in rs if r["swap"] == "true"}
        true6 = sum(net[tops[j]] - tr[j] for j in range(5)) / denom
        table[seed] = Seed(r_k, per, true6)
        r6 = per[HIGH]
        z = st.fmean(r6) / (st.stdev(r6) / math.sqrt(5))
        blob = {int(r["step"]): float(r["plus_blob_share"]) for r in rs if r["swap"] == "network"}
        blob6 = [
            float(r["plus_blob_share"])
            for r in rs
            if r["swap"] == "earlier" and int(r["band"]) == HIGH
        ]
        print(
            f"seed {seed}: P2a {'yes' if c.dip else 'no '} min {c.low:,} peak {c.top:,} rise"
            f" {rise:.4f}"
            f" | R "
            + " ".join(f"{v:+.2f}" for v in r_k)
            + f" | sum {sum(r_k):+.2f} | true6 {true6:+.2f}"
        )
        print(
            "   band-6 per pair "
            + " ".join(f"{v:+.2f}" for v in r6)
            + f" | mean / standard error {z:+.2f}"
            f" | + blob share min {st.fmean(blob[s] for s in mins):.3f}"
            f" peak {st.fmean(blob[s] for s in tops):.3f} peak with band 6 swapped"
            f" {st.fmean(blob6):.3f}"
        )
    for k in range(BANDS):
        col = [table[s].r[k] for s in seeds]
        largest = sum(max(table[s].r) == table[s].r[k] for s in seeds)
        print(
            f"band {k}: median {st.median(col):+.3f}; > 0 in {sum(v > 0 for v in col)};"
            f" largest in {largest}; min {min(col):+.2f} max {max(col):+.2f}"
        )
    return table


def passes(r: list[float]) -> bool:
    """`H2_CAUSE_PLAN_2.md` section 6 for one seed: R6 >= theta and no other band larger."""
    return r[HIGH] >= THETA and all(r[k] <= r[HIGH] for k in range(HIGH))


def cell_d_extras(d: dict[int, Seed]) -> None:
    print("\n=== cell D: rule of plan section 6 (band 6, theta 0.10, 4 of 5)")
    count = sum(passes(v.r) for v in d.values())
    for s, v in d.items():
        print(f"seed {s}: {'pass' if passes(v.r) else 'miss'}")
    print(f"{count} of 5 -> {'holds' if count >= NEEDED else 'does not hold'}")

    # Leave one checkpoint pair out of a seed; R over the other four pairs.
    def outcome(v: Seed, drop: int) -> bool:
        keep = [j for j in range(5) if j != drop]
        return passes([st.fmean(v.per[k][j] for j in keep) for k in range(BANDS)])

    print("\nleave-one-pair-out (pass with pair 0..4 left out):")
    table = {s: [outcome(v, j) for j in range(5)] for s, v in d.items()}
    for s, row in table.items():
        print(f"seed {s}: full {'pass' if passes(d[s].r) else 'miss'} -> {row}")
    combos = [
        sum(table[s][c[i]] for i, s in enumerate(table))
        for c in itertools.product(range(5), repeat=len(table))
    ]
    share = sum(x >= NEEDED for x in combos) / len(combos)
    print(
        f"over all {len(combos)} choices: from {min(combos)} to {max(combos)}; at least 4 in"
        f" {share:.2f}"
    )

    # Rough no-effect model: each seed's R6 normal, mean 0, its own pair-to-pair standard error.
    def phi(z: float) -> float:
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    ps = []
    for v in d.values():
        se = st.stdev(v.per[HIGH]) / math.sqrt(5)
        bar = max(THETA, max(v.r[:HIGH]))
        ps.append(1 - phi(bar / se))
    null = sum(
        math.prod(p if x else 1 - p for p, x in zip(ps, c, strict=True))
        for c in itertools.product([0, 1], repeat=len(ps))
        if sum(c) >= NEEDED
    )
    print(
        f"rough no-effect model passes the rule with chance {null:.3f}; 5 of 5 R6 > 0 by"
        f" chance {1 / 32:.3f}"
    )


def pooled(a: dict[int, Seed], b: dict[int, Seed], d: dict[int, Seed]) -> None:
    every = list(a.values()) + list(b.values()) + list(d.values())
    print("\n=== pooled over the three cells")
    print(
        f"band 6 largest in {sum(max(v.r) == v.r[HIGH] for v in every)} of {len(every)};"
        f" R6 > 0 in {sum(v.r[HIGH] > 0 for v in every)}; R6 from"
        f" {min(v.r[HIGH] for v in every):.2f}"
        f" to {max(v.r[HIGH] for v in every):.2f}"
    )
    ab = list(a.values()) + list(b.values())
    others = [v.r[k] for v in ab for k in range(HIGH)]
    mid = [v.r[k] for v in ab for k in (3, 4, 5)]
    band1 = sum(v.r[1] > 0 for v in ab)
    print(
        f"cells A and B: other bands at most {max(others):+.3f}; band 1 > 0 in {band1} of 10;"
        f" bands 3-5 negative in {sum(x < 0 for x in mid)} of {len(mid)}, low {min(mid):+.3f}"
    )
    for name, t in (("A", a), ("B", b), ("D", d)):
        print(
            f"cell {name}: true6 {min(v.true6 for v in t.values()):+.2f} to"
            f" {max(v.true6 for v in t.values()):+.2f};"
            f" band-6 per pair {min(min(v.per[HIGH]) for v in t.values()):+.2f}"
            f" to {max(max(v.per[HIGH]) for v in t.values()):+.2f}"
        )
    print(
        f"cell D: band 5 negative in {sum(v.r[5] < 0 for v in d.values())}, low"
        f" {min(v.r[5] for v in d.values()):+.2f}"
    )
    d13 = [d[s].r[k] for s in (30, 34) for k in (1, 2, 3)]
    print(f"cell D seeds 30 and 34, bands 1-3: {min(d13):+.2f} to {max(d13):+.2f}")
    ra = [v.r[HIGH] for v in a.values()]
    rb = [v.r[HIGH] for v in b.values()]
    u = sum(x < y for x, y in itertools.product(ra, rb))
    pool = ra + rb
    as_low = sum(
        1
        for c in itertools.combinations(range(10), 5)
        if sum(pool[i] < pool[j] for i in c for j in range(10) if j not in c) <= u
    )
    print(f"cell A below cell B in {u} of 25 seed pairs; exact one-sided rank test {as_low}/252")


def single(name: str) -> None:
    stem, config, seeds = CELLS[name]
    rows = read_csv(TABLES / f"cause_{stem}.csv")
    spread, centres = frozen(config, seeds)
    print(f"\n=== cell {name} ({stem}), single checkpoints; S = {spread:.4f}")

    def w(rs: list[dict[str, str]], ck: str, swap: str, band: int | None = None) -> dict[str, str]:
        return next(
            r
            for r in rs
            if r["checkpoint"] == ck
            and r["swap"] == swap
            and (band is None or r["band"] == str(band))
        )

    out = {}
    worse = 0
    worst = 0.0
    sds, ranges = [], []
    for seed in seeds:
        rs = [r for r in rows if int(r["seed"]) == seed]
        lo, pk = w(rs, "min", "network"), w(rs, "peak", "network")
        if (int(lo["step"]), int(pk["step"])) != (centres[seed].low, centres[seed].top):
            raise SystemExit(f"seed {seed}: single-checkpoint steps differ from the frozen centres")
        rise = float(pk["w"]) - float(lo["w"])
        earl = [
            (float(pk["w"]) - float(w(rs, "peak", "earlier", k)["w"])) / rise for k in range(BANDS)
        ]
        true = [
            (float(pk["w"]) - float(w(rs, "peak", "true", k)["w"])) / rise for k in range(BANDS)
        ]
        for k in (3, 4, 5):
            gap = float(w(rs, "peak", "true", k)["w"]) - float(pk["w"])
            worse += gap > 0
            worst = max(worst, gap)
        starts = [
            float(r["w"])
            for r in rs
            if r["checkpoint"] == "peak" and r["swap"].startswith("network")
        ]
        sds.append(st.pstdev(starts))
        ranges.append(max(starts) - min(starts))
        b6 = w(rs, "peak", "earlier", HIGH)
        print(
            f"seed {seed}: rise {rise:+.4f} (five-checkpoint {centres[seed].rise:.4f}) | R "
            + " ".join(f"{v:+.2f}" for v in earl)
            + " | true R "
            + " ".join(f"{v:+.2f}" for v in true)
        )
        print(
            f"   + blob share min {float(lo['plus_blob_share']):.3f} peak"
            f" {float(pk['plus_blob_share']):.3f}"
            f" peak with band 6 swapped {float(b6['plus_blob_share']):.3f};"
            f" W of non-copies min {float(lo['w_not_copies']):.3f} peak"
            f" {float(pk['w_not_copies']):.3f}"
        )
        out[seed] = earl
    others = [out[s][k] for s in seeds for k in range(HIGH)]
    band1 = sum(out[s][1] > 0 for s in seeds)
    print(
        f"bands 0-5: max {max(others):+.2f}, min {min(others):+.2f}, negative in"
        f" {sum(v < 0 for v in others)} of 30;"
        f" band 1 > 0 in {band1} of 5"
    )
    print(
        f"three starts at the peak: standard deviation {min(sds):.4f} to {max(sds):.4f};"
        f" largest minus smallest {min(ranges):.4f} to {max(ranges):.4f}"
    )
    rule = [
        s for s in seeds if out[s][HIGH] >= 0.5 and all(v <= out[s][HIGH] for v in out[s][:HIGH])
    ]
    print(f"first plan's rule (R6 >= 0.5, no band larger): seeds {rule} pass, {len(rule)} of 5")
    print(
        f"exact true score in bands 3-5 at the peak makes W worse in {worse} of 15 (by up to"
        f" {worst:.3f})"
    )


def main() -> None:
    a, b, d = (five_member(n) for n in ("A", "B", "D"))
    cell_d_extras(d)
    pooled(a, b, d)
    single("A")
    single("B")


if __name__ == "__main__":
    main()
