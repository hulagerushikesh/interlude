"""Apply the prediction of `H2_PLACEBO_PLAN.md` section 5 to the stored CSVs.

Band 6's effect is more than the cost of swapping if (a) the median over the seeds of
R6 - P6 is at least 0.10 and (b) R6 > P6 in at least 4 of 5 seeds. R_k is recomputed
from the earlier-network CSV of `h2_cause_mean.py`, P_k from the placebo CSV of
`h2_cause_placebo.py`; both use the same bottom line, the sum over the five member pairs
of W(peak_j) - W(min_j). Also prints, deciding nothing, R_k, P_k and R_k - P_k for every
band. Reads only; prints only.

    uv run python scripts/h2_cause_placebo_rule.py results/tables/h2/cause_mean_d32_n128.csv \
        results/tables/h2/cause_placebo_d32_n128.csv
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

BAND, MARGIN, NEEDED, BANDS = 6, 0.10, 4, 7
HALF = 0.5


def shares(path: Path, kind: str) -> dict[str, list[float]]:
    """Per seed, the summed drop in W for each band over the rise (R_k or P_k)."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_seed: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    out = {}
    for seed, rs in by_seed.items():
        net: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for r in rs:
            if r["swap"] == "network":
                net[int(r["pair"])].append((int(r["step"]), float(r["w"])))
        low = {j: min(v)[1] for j, v in net.items()}
        top = {j: max(v)[1] for j, v in net.items()}
        rise = sum(top[j] - low[j] for j in net)
        drop: dict[int, float] = defaultdict(float)
        for r in rs:
            if r["swap"] == kind:
                drop[int(r["band"])] += top[int(r["pair"])] - float(r["w"])
        out[seed] = [drop[k] / rise for k in range(BANDS)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("earlier_csv", type=Path)
    parser.add_argument("placebo_csv", type=Path)
    args = parser.parse_args()
    r_all = shares(args.earlier_csv, "earlier")
    p_all = shares(args.placebo_csv, "placebo")
    if sorted(r_all) != sorted(p_all):
        raise SystemExit("the two CSVs hold different seeds")
    gaps, beaten = [], 0
    for seed in sorted(r_all):
        r, p = r_all[seed], p_all[seed]
        gap = r[BAND] - p[BAND]
        gaps.append(gap)
        beaten += gap > 0
        print(f"seed {seed}: R " + " ".join(f"{v:+.2f}" for v in r))
        print("         P " + " ".join(f"{v:+.2f}" for v in p))
        print("       R-P " + " ".join(f"{a - b:+.2f}" for a, b in zip(r, p, strict=True)))
    med_gap = statistics.median(gaps)
    a = med_gap >= MARGIN
    b = beaten >= NEEDED
    print(f"\n(a) median R6 - P6 = {med_gap:+.3f} (needs >= {MARGIN}): {'yes' if a else 'no'}")
    print(f"(b) R6 > P6 in {beaten} of {len(gaps)} seeds (needs {NEEDED}): {'yes' if b else 'no'}")
    med_r = statistics.median(v[BAND] for v in r_all.values())
    med_p = statistics.median(v[BAND] for v in p_all.values())
    if a and b:
        verdict = "holds: band 6's effect is more than the cost of swapping"
    elif med_p >= HALF * med_r:
        verdict = "fails, and the median P6 is at least half the median R6"
    else:
        verdict = "fails otherwise: inconclusive"
    print(f"median R6 {med_r:+.3f}, median P6 {med_p:+.3f}")
    print(f"the prediction {verdict}")
    for k in range(BANDS):
        col = [p_all[s][k] for s in sorted(p_all)]
        print(
            f"band {k}: median P {statistics.median(col):+.2f}; P < 0 in {sum(v < 0 for v in col)}"
        )


if __name__ == "__main__":
    main()
