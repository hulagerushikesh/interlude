"""Extra readings for the sceptic notes on F-002 (confirmation C1). Not deciding.

Written 27 Nov 2026, after the C1 verdict, at the owner's request to tighten
F-002's wording. It does not change or replace the frozen `c1_read.py`; it reads
that script's saved, unedited output and prints three things:

  per-seed slopes  least-squares slope of log tau against log n within each
                   seed (tau_mem through bracket middles sqrt(low * high))
  tau_gen by n     the mean tau_gen over the five seeds at each n, and the ratio
                   of the largest n's mean to the smallest n's
  bracket width    the pooled tau_mem slope over all 20 runs when each true time
                   may sit anywhere in its bracket. A least-squares slope is
                   linear in the log tau values, with weight (log n - mean log n)
                   on each, so its lowest value puts every tau_mem at the high
                   end of its bracket where that weight is negative and at the
                   low end where it is positive; the highest value does the
                   opposite.

    uv run python scripts/c1_sceptic_checks.py results/tables/c1/c1_read_seeds10-14.txt
"""

import argparse
import math
import re
from pathlib import Path

RUN_LINE = re.compile(r"seed (\d+) n\s+(\d+): tau_mem \(([\d,]+), ([\d,]+)\]\s+tau_gen ([\d,]+)")


def number(text: str) -> float:
    """Parse a number printed with thousands commas."""
    return float(text.replace(",", ""))


def slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of ys against xs."""
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="saved output of c1_read.py")
    args = parser.parse_args()

    runs: list[tuple[int, int, float, float, float]] = []
    for line in args.output.read_text().splitlines():
        m = RUN_LINE.search(line)
        if m:
            seed, n = int(m[1]), int(m[2])
            runs.append((seed, n, number(m[3]), number(m[4]), number(m[5])))
    seeds = sorted({r[0] for r in runs})
    ns = sorted({r[1] for r in runs})
    print(f"runs read: {len(runs)} (seeds {seeds}, n {ns})")

    print("per-seed slopes of log tau against log n")
    for seed in seeds:
        mine = [r for r in runs if r[0] == seed]
        logn = [math.log(r[1]) for r in mine]
        mem = slope(logn, [0.5 * (math.log(r[2]) + math.log(r[3])) for r in mine])
        gen = slope(logn, [math.log(r[4]) for r in mine])
        rising = all(a[4] < b[4] for a, b in zip(mine, mine[1:], strict=False))
        print(
            f"  seed {seed}: tau_mem {mem:.2f}  tau_gen {gen:.2f}"
            f"  tau_gen rises at every step in n: {'yes' if rising else 'no'}"
        )

    print("tau_gen, mean over seeds, by n")
    means = {n: sum(r[4] for r in runs if r[1] == n) / len(seeds) for n in ns}
    for n in ns:
        print(f"  n {n:5d}: {means[n]:,.0f} steps")
    print(f"  ratio, n {ns[-1]} to n {ns[0]}: {means[ns[-1]] / means[ns[0]]:.2f}")

    logn = [math.log(r[1]) for r in runs]
    centre = sum(logn) / len(logn)
    low = [
        math.log(r[3]) if x < centre else math.log(r[2]) for r, x in zip(runs, logn, strict=True)
    ]
    high = [
        math.log(r[2]) if x < centre else math.log(r[3]) for r, x in zip(runs, logn, strict=True)
    ]
    print("pooled tau_mem slope with each time anywhere in its bracket")
    print(f"  lowest {slope(logn, low):.2f}  highest {slope(logn, high):.2f}")


if __name__ == "__main__":
    main()
