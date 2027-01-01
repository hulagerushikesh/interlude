"""H2 trace: every figure F-032 and F-033 cite that no other script prints (sceptic pass).

Reads the trace tables written by `h2_trace.py` (`sceptic-F-032-F-033.md`, section 7). Per
seed, on the samples that are not copies at the end (five-member means):

  - g_end, the onset (at half the final gap) and its band, onsets at one third and two thirds;
  - where g is first held at 10%, 50% and 75% of g_end, as a noise size s_t, linear between
    the kept point where it is first held and the one before;
  - the min's and the peak's largest spread c on the path and where; the first t from which
    the peak's c stays below 1;
  - c at the end for min, peak and fall; where g is largest and g_end over that largest;
  - whether the fall's squeeze is as large (within 0.002) or larger than the peak's.

Per table, the counts used in the findings. Reads only; writes nothing.

    uv run python scripts/h2_trace_read_all.py results/tables/h2/trace_d16_n192.csv \
        results/tables/h2/trace_d24_n160.csv results/tables/h2/trace_d32_n128.csv
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from h2_trace import END, band, onset

FRACTIONS = (0.1, 0.5, 0.75)
WITHIN = 0.002


def held_from(g: list[float], f: float) -> int:
    """First index from which g >= f * g_end at every later point."""
    return next(i for i in range(len(g)) if all(v >= f * g[-1] for v in g[i:]))


def crossing(g: list[float], s: list[float], f: float) -> float:
    """Noise size where g first reaches f * g_end for good, linear between kept points."""
    i = held_from(g, f)
    if i == 0:
        return s[0]
    target = f * g[-1]
    frac = (target - g[i - 1]) / (g[i] - g[i - 1])
    return s[i - 1] + frac * (s[i] - s[i - 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("tables", type=Path, nargs="+")
    args = parser.parse_args()
    for table in args.tables:
        c: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        pts: dict[int, list[float | str]] = defaultdict(list)
        ts: dict[int, list[float]] = defaultdict(list)
        ss: dict[int, list[float]] = defaultdict(list)
        with table.open() as f:
            for row in csv.DictReader(f):
                seed, centre, step = int(row["seed"]), row["centre"], int(row["step"])
                c[(seed, centre)][step].append(float(row["c_not_copies"]))
                if centre == "min" and len(c[(seed, centre)]) == 1:
                    p = row["point"]
                    pts[seed].append(END if p == END else float(p.removeprefix("t=")))
                    ts[seed].append(float(row["t"]))
                    ss[seed].append(float(row["s_t"]))
        print(f"== {table.stem}")
        tenth_high = fall_ge = 0
        seeds = sorted(pts)
        for seed in seeds:
            mean = {
                k: [statistics.fmean(col) for col in zip(*c[(seed, k)].values(), strict=True)]
                for k in ("min", "peak", "fall")
            }
            g = [a - b for a, b in zip(mean["min"], mean["peak"], strict=True)]
            s, t = ss[seed], ts[seed]
            half = onset(pts[seed], g)
            bands = {}
            for f in (1 / 3, 0.5, 2 / 3):
                bands[f] = band(pts[seed][held_from(g, f)])
            cross = [crossing(g, s, f) for f in FRACTIONS]
            tenth_high += cross[0] >= 0.8
            big = max(range(len(g)), key=lambda i: g[i])
            im, ip = (max(range(len(g)), key=lambda i: mean[k][i]) for k in ("min", "peak"))
            below = next(i for i in range(len(g)) if all(v < 1 for v in mean["peak"][i:]))
            fall_more = mean["fall"][-1] <= mean["peak"][-1] + WITHIN
            fall_ge += fall_more
            print(
                f"seed {seed}: g_end {g[-1]:+.4f}; onset {half} ({bands[0.5]});"
                f" at 1/3 {bands[1 / 3]}, at 2/3 {bands[2 / 3]};"
                f" s_t at 10/50/75%: {cross[0]:.2f} {cross[1]:.2f} {cross[2]:.2f}"
            )
            print(
                f"  largest c: min {mean['min'][im]:.3f} at t={t[im]:.4g}, peak"
                f" {mean['peak'][ip]:.3f} at t={t[ip]:.4g}; peak below 1 from t={t[below]:.4g};"
                f" end c min {mean['min'][-1]:.3f} peak {mean['peak'][-1]:.3f} fall"
                f" {mean['fall'][-1]:.3f}; g largest at t={t[big]:.4g}, end/largest"
                f" {g[-1] / g[big]:.3f}; fall squeeze >= peak's (within {WITHIN}): {fall_more}"
            )
        n = len(seeds)
        print(f"10% of the gap held from s_t >= 0.8: {tenth_high} of {n} seeds")
        print(f"fall squeeze as large (within {WITHIN}) or larger than peak's: {fall_ge} of {n}")


if __name__ == "__main__":
    main()
