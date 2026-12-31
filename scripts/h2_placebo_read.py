"""Print the placebo numbers the sceptic pass found after the run (F-023; exploratory).

Reads the two stored cell D CSVs only; prints only; a few seconds. Adapted from the
sceptic pass's scratch scripts (`docs/research/sceptic-F-023.md`).

    uv run python scripts/h2_placebo_read.py

What it prints, none of it deciding anything:
- per band, how much of the donor's W a swap hands over: the drop in W regressed on
  W(own) - W(donor) over the 25 peak members, for the earlier network and the placebo;
- per seed, the part of P6 the partner rule does not cancel, which equals
  [W(-2,000 member) - W(centre member)] / rise, next to P6;
- per seed, the standard error of R6 and P6 (per-member spread / sqrt(5));
- leaving out one member per seed, how often `H2_PLACEBO_PLAN.md` section 5 would hold.
"""

import csv
import itertools
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

TABLES = Path("results/tables/h2")
EARLIER = TABLES / "cause_mean_d32_n128.csv"
PLACEBO = TABLES / "cause_placebo_d32_n128.csv"
BANDS, HIGH, MARGIN, NEEDED = 7, 6, 0.10, 4


def read(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    earlier, placebo = read(EARLIER), read(PLACEBO)
    w = {(int(r["seed"]), int(r["step"])): float(r["w"]) for r in earlier if r["swap"] == "network"}
    steps: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in earlier:
        if r["swap"] == "network":
            steps[int(r["seed"])][int(r["pair"])].append(int(r["step"]))
    seeds = sorted(steps)
    low = {(s, j): min(v) for s in seeds for j, v in steps[s].items()}
    top = {(s, j): max(v) for s in seeds for j, v in steps[s].items()}

    def swapped_w(rows: list[dict[str, str]], kind: str) -> dict[tuple[int, int, int], float]:
        return {
            (int(r["seed"]), int(r["band"]), int(r["pair"])): float(r["w"])
            for r in rows
            if r["swap"] == kind
        }

    ear, pla = swapped_w(earlier, "earlier"), swapped_w(placebo, "placebo")
    donor = {
        (int(r["seed"]), int(r["pair"])): int(r["partner_step"])
        for r in placebo
        if r["swap"] == "placebo"
    }

    print("=== how much of the donor's W a swap hands over (25 peak members per band)")
    for k in range(BANDS):
        parts = []
        for name, table, give in (
            ("earlier", ear, lambda s, j: low[(s, j)]),
            ("placebo", pla, lambda s, j: donor[(s, j)]),
        ):
            xs, ys = [], []
            for s in seeds:
                for j in range(5):
                    own = w[(s, top[(s, j)])]
                    xs.append(own - w[(s, give(s, j))])
                    ys.append(own - table[(s, k, j)])
            slope, _ = st.linear_regression(xs, ys)
            parts.append(f"{name} slope {slope:+.2f} r {st.correlation(xs, ys):+.2f}")
        print(f"band {k}: " + " | ".join(parts))

    print("\n=== per seed: rise, the part the partner rule leaves, P6, R6, standard errors")
    per: dict[int, tuple[list[float], list[float], float]] = {}
    for s in seeds:
        tops = sorted(top[(s, j)] for j in range(5))
        rise = st.fmean(w[(s, top[(s, j)])] - w[(s, low[(s, j)])] for j in range(5))
        r6 = [(w[(s, top[(s, j)])] - ear[(s, HIGH, j)]) / rise for j in range(5)]
        p6 = [(w[(s, top[(s, j)])] - pla[(s, HIGH, j)]) / rise for j in range(5)]
        left = (w[(s, tops[0])] - w[(s, tops[2])]) / (5 * rise)
        per[s] = (r6, p6, rise)
        print(
            f"seed {s}: left over {left:+.2f} | P6 {st.fmean(p6):+.2f} R6 {st.fmean(r6):+.2f}"
            f" | standard error P6 {st.stdev(p6) / math.sqrt(5):.2f}"
            f" R6 {st.stdev(r6) / math.sqrt(5):.2f}"
        )

    print("\n=== leaving out one member per seed (section 5 rule)")
    holds = 0
    counts: dict[int, int] = defaultdict(int)
    choices = list(itertools.product(range(5), repeat=len(seeds)))
    for drop in choices:
        gaps = []
        for s, d in zip(seeds, drop, strict=True):
            keep = [j for j in range(5) if j != d]
            rise_keep = sum(w[(s, top[(s, j)])] - w[(s, low[(s, j)])] for j in keep)
            r = sum(w[(s, top[(s, j)])] - ear[(s, HIGH, j)] for j in keep) / rise_keep
            p = sum(w[(s, top[(s, j)])] - pla[(s, HIGH, j)] for j in keep) / rise_keep
            gaps.append(r - p)
        beaten = sum(g > 0 for g in gaps)
        counts[beaten] += 1
        holds += st.median(gaps) >= MARGIN and beaten >= NEEDED
    print(f"rule holds in {holds} of {len(choices)} choices ({holds / len(choices):.0%})")
    print("seeds with R6 > P6: " + ", ".join(f"{c}: {counts[c]}" for c in range(len(seeds) + 1)))


if __name__ == "__main__":
    main()
