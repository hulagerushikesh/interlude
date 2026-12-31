"""Apply the confirmation rule of `H2_CAUSE_PLAN_2.md` sections 4 and 6 to a stored CSV.

The prediction holds if, in at least 4 of 5 seeds, (a) band 6's R >= 0.10 and (b) no
other band's R is larger than band 6's. R_k is recomputed from the CSV written by
`h2_cause_mean.py` (its no-swap rows hold W(min_j) and W(peak_j); its "earlier" rows
hold W(peak_j, band k from min_j)). Reads only; prints only.

    uv run python scripts/h2_cause_mean_rule.py results/tables/h2/cause_mean_d32_n128.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

BAND, THETA, NEEDED, BANDS = 6, 0.10, 4, 7


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open() as f:
        rows = list(csv.DictReader(f))
    by_seed: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    passed = 0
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
            if r["swap"] == "earlier":
                drop[int(r["band"])] += top[int(r["pair"])] - float(r["w"])
        values = [drop[k] / rise for k in range(BANDS)]
        a = values[BAND] >= THETA
        b = all(values[k] <= values[BAND] for k in range(BANDS) if k != BAND)
        passed += a and b
        print(
            f"seed {seed}: R "
            + " ".join(f"{v:+.2f}" for v in values)
            + f"; (a) {'yes' if a else 'no'}, (b) {'yes' if b else 'no'}"
        )
    verdict = "holds" if passed >= NEEDED else "does not hold"
    print(f"{passed} of {len(by_seed)} seeds pass both; the prediction {verdict}")


if __name__ == "__main__":
    main()
