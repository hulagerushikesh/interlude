"""H2 trace, step 2: the named band and two chances of passing anyway (`H2_TRACE_PLAN.md` §4).

Reads the step-1 tables written by `h2_trace.py` (cells A and B). For each seed the onset
band is recomputed from the stored per-member spreads (non-copies), and must match the
table's text. The band holding the most onsets is named; if the two bands holding the most
are next to each other and within 2 seeds, both are named. Two chances that a cell of five
seeds passes (onset in the named band(s) in at least 4 of 5):

  (a) five seeds drawn with replacement from the ten step-1 bands, taken as exact;
  (b) the same, with each drawn seed's band redrawn from its member-level uncertainty
      (min and peak members each resampled with replacement, 2000 draws per seed).

Both by seeded simulation (seed 20270101). Reads only; writes nothing.
Also prints, per seed, how much of the final extra squeeze is present at the end
of the high band, added in the middle band and after.

    uv run python scripts/h2_trace_prior.py results/tables/h2/trace_d16_n192.csv \
        results/tables/h2/trace_d24_n160.csv
"""

import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

from h2_trace import BANDS, END, band, onset

SEED = 20270101
DRAWS = 2000
TRIALS = 200_000
NEEDED = 4


def parse_point(text: str) -> float | str:
    return END if text == END else float(text.removeprefix("t="))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("tables", type=Path, nargs="+")
    args = parser.parse_args()
    rng = random.Random(SEED)
    seeds: list[tuple[str, int]] = []
    exact: dict[tuple[str, int], str] = {}
    member_p: dict[tuple[str, int], dict[str, float]] = {}
    for table in args.tables:
        # c[(seed, centre)][step] = list of c in path order
        c: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        points: dict[int, list[float | str]] = defaultdict(list)
        with table.open() as f:
            for row in csv.DictReader(f):
                seed, centre, step = int(row["seed"]), row["centre"], int(row["step"])
                c[(seed, centre)][step].append(float(row["c_not_copies"]))
                if centre == "min" and len(c[(seed, centre)]) == 1:
                    points[seed].append(parse_point(row["point"]))
        for seed in sorted(points):
            key = (table.stem, seed)
            seeds.append(key)
            mins = list(c[(seed, "min")].values())
            peaks = list(c[(seed, "peak")].values())

            def g_of(ms: list[list[float]], ps: list[list[float]]) -> list[float]:
                cm = [statistics.fmean(col) for col in zip(*ms, strict=True)]
                cp = [statistics.fmean(col) for col in zip(*ps, strict=True)]
                return [a - b for a, b in zip(cm, cp, strict=True)]

            g = g_of(mins, peaks)
            on = onset(points[seed], g)
            pts = points[seed]
            last_high = max(i for i, q in enumerate(pts) if band(q) == "high")
            last_mid = max(i for i, q in enumerate(pts) if band(q) == "middle")
            built = (g[last_high] / g[-1], (g[last_mid] - g[last_high]) / g[-1])
            cmin = [statistics.fmean(col) for col in zip(*mins, strict=True)]
            print(
                f"{table.stem} seed {seed}: share of final extra squeeze present at end of high"
                f" band {built[0]:+.2f}, added in middle band {built[1]:+.2f}, added after"
                f" {1 - built[0] - built[1]:+.2f}; largest c at the min on the path"
                f" {max(cmin):.3f}"
            )
            exact[key] = "none" if on is None else band(on)
            tally: dict[str, int] = defaultdict(int)
            for _ in range(DRAWS):
                ms = [rng.choice(mins) for _ in mins]
                ps = [rng.choice(peaks) for _ in peaks]
                o = onset(points[seed], g_of(ms, ps))
                tally["none" if o is None else band(o)] += 1
            member_p[key] = {b: tally[b] / DRAWS for b in (*BANDS, "none")}
            print(
                f"{table.stem} seed {seed}: onset {on} ({exact[key]}); member redraws "
                + " ".join(f"{b} {member_p[key][b]:.2f}" for b in (*BANDS, "none"))
            )
    counts = {b: sum(v == b for v in exact.values()) for b in BANDS}
    print("onset bands over step 1: " + ", ".join(f"{b} {counts[b]}" for b in BANDS))
    ranked = sorted(BANDS, key=lambda b: -counts[b])
    first, second = ranked[0], ranked[1]
    adjacent = abs(BANDS.index(first) - BANDS.index(second)) == 1
    named = [first, second] if adjacent and counts[first] - counts[second] <= 2 else [first]
    print(f"named: {' or '.join(named)}")
    hit_exact = [exact[k] in named for k in seeds]
    hit_p = [sum(member_p[k][b] for b in named) for k in seeds]
    pass_a = pass_b = 0
    for _ in range(TRIALS):
        pick = [rng.randrange(len(seeds)) for _ in range(5)]
        pass_a += sum(hit_exact[i] for i in pick) >= NEEDED
        pass_b += sum(rng.random() < hit_p[i] for i in pick) >= NEEDED
    print(f"chance of passing anyway: (a) {pass_a / TRIALS:.3f}  (b) {pass_b / TRIALS:.3f}")


if __name__ == "__main__":
    main()
