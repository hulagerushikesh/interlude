"""Print the breakdown numbers of F-030 and F-031 that `h2_breakdown.py` does not.

Reads the three stored breakdown CSVs (and, for F-028's stretch, the two undo CSVs) only;
redraws nothing; prints only; a few seconds. Written for the sceptic pass
(`docs/research/sceptic-F-030-F-031.md`, section 5); everything here was read after the fact
and decides nothing.

    uv run python scripts/h2_breakdown_read_all.py

Each share times the rise r is a fixed weighted sum of the 16 five-member rises
D(S) = mean W_S(peak) - mean W_S(min), so its standard error follows from the spread of the
five members at the min and at the peak (members independent between centres; the 16 values
of one member are paired). Share SEs do not include the error in r itself. P(A largest) is a
member bootstrap (members resampled with replacement at each centre, 2,000 times, fixed
seed) of the sign of A - Q.
"""

import csv
import math
import random
import statistics
from pathlib import Path

from h2_breakdown import FIXES, SUBSETS

TABLES = Path("results/tables/h2")
CELLS = {
    "A": ("breakdown_d16_n192.csv", "undo_d16_n192.csv"),
    "B": ("breakdown_d24_n160.csv", "undo_d24_n160.csv"),
    "G": ("breakdown_w256_dense.csv", None),
}
BOOT = 2000


def key(s: str) -> str:
    return f"w_{s or 'none'}"


def coefficients() -> dict[str, dict[str, float]]:
    """For each fix k (and 'left'), the weight of each D(S) in share_k * r."""
    out: dict[str, dict[str, float]] = {}
    for k in FIXES:
        c = dict.fromkeys(SUBSETS, 0.0)
        for s in SUBSETS:
            if k in s:
                continue
            with_k = "".join(f for f in FIXES if f in s or f == k)
            weight = math.factorial(len(s)) * math.factorial(3 - len(s)) / math.factorial(4)
            c[s] += weight
            c[with_k] -= weight
        out[k] = c
    out["left"] = {s: float(s == "QPAL") for s in SUBSETS}
    return out


def combo(rows: list[dict[str, str]], c: dict[str, float]) -> list[float]:
    """Per member: sum over S of c[S] * W_S."""
    return [sum(w * float(r[key(s)]) for s, w in c.items() if w) for r in rows]


def value_se(mins: list[dict[str, str]], peaks: list[dict[str, str]], c: dict[str, float]):
    a, b = combo(peaks, c), combo(mins, c)
    value = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return value, se


def beta_binomial_at_least(k: int, n: int, a: float, b: float) -> float:
    def lbeta(x: float, y: float) -> float:
        return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)

    return sum(
        math.comb(n, i) * math.exp(lbeta(i + a, n - i + b) - lbeta(a, b)) for i in range(k, n + 1)
    )


def binomial_at_least(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def undo_across(name: str | None) -> dict[int, float]:
    if name is None:
        return {}
    with (TABLES / name).open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for seed in sorted({int(r["seed"]) for r in rows}):
        m = {
            (c, k): statistics.fmean(
                float(r[k]) for r in rows if int(r["seed"]) == seed and r["centre"] == c
            )
            for c in ("min", "peak")
            for k in ("w", "w_across")
        }
        rise = m[("peak", "w")] - m[("min", "w")]
        out[seed] = (rise - (m[("peak", "w_across")] - m[("min", "w_across")])) / rise
    return out


def main() -> None:
    coef = coefficients()
    rng = random.Random(20270101)
    pooled: dict[str, list[float]] = {k: [] for k in (*FIXES, "left")}
    neg_p = total = 0
    for cell, (name, undo_name) in CELLS.items():
        with (TABLES / name).open() as f:
            rows = list(csv.DictReader(f))
        f028 = undo_across(undo_name)
        shares: dict[str, list[float]] = {k: [] for k in (*FIXES, "left")}
        largest: list[str] = []
        print(f"=== cell {cell} ({name})")
        for seed in sorted({int(r["seed"]) for r in rows}):
            by = {
                c: [r for r in rows if int(r["seed"]) == seed and r["centre"] == c]
                for c in ("min", "peak", "fall")
            }
            if any(len(v) != 5 for v in by.values()):
                raise SystemExit(f"cell {cell} seed {seed}: not five members per centre")
            r, r_se = value_se(by["min"], by["peak"], {"": 1.0})
            out = {}
            for k, c in coef.items():
                v, se = value_se(by["min"], by["peak"], c)
                out[k] = (v / r, se / r)
                shares[k].append(v / r)
            top = max(FIXES, key=lambda k: out[k][0])
            largest.append(top)
            diff_c = {s: coef["A"][s] - coef["Q"][s] for s in SUBSETS}
            diff, diff_se = value_se(by["min"], by["peak"], diff_c)
            wins = 0
            for _ in range(BOOT):
                mn = [rng.choice(by["min"]) for _ in range(5)]
                pk = [rng.choice(by["peak"]) for _ in range(5)]
                wins += statistics.fmean(combo(pk, diff_c)) > statistics.fmean(combo(mn, diff_c))
            p_gain = {
                c: statistics.fmean(float(x["w_none"]) - float(x["w_P"]) for x in by[c])
                for c in ("min", "peak")
            }
            a_alone, _ = value_se(by["min"], by["peak"], {"": 1.0, "A": -1.0})
            plus = {c: [float(x["plus_share"]) for x in by[c]] for c in ("min", "peak", "fall")}
            copy = {c: [float(x["copy_share"]) for x in by[c]] for c in ("min", "peak")}
            print(
                f"seed {seed}: r {r:.4f} (se {r_se:.4f}); "
                + " ".join(f"{k} {out[k][0]:+.3f}±{out[k][1]:.2f}" for k in (*FIXES, "left"))
                + f"; largest {top}; A-Q {diff:+.4f}±{diff_se:.4f} z {diff / diff_se:+.2f},"
                f" P(A largest) {wins / BOOT:.2f}"
            )
            print(
                f"  peak copy share {statistics.fmean(copy['peak']):.3f}"
                f" (members up to {max(copy['peak']):.3f}; min up to {max(copy['min']):.4f});"
                f" P alone W gain min {p_gain['min']:.4f} peak {p_gain['peak']:.4f};"
                f" A alone share {a_alone / r:+.3f}"
                + (f" (F-028 across {f028[seed]:+.3f})" if seed in f028 else "")
                + "; plus share range "
                + " / ".join(f"{min(v):.3f}-{max(v):.3f}" for v in plus.values())
            )
            if max(copy["peak"]) > 0.5 or max(copy["min"]) > 0.5:
                print("  copy share above 0.5 at the min or peak: Q's pool not guaranteed here")
        print(
            "medians and ranges: "
            + "; ".join(
                f"{k} {statistics.median(v):+.3f} ({min(v):+.3f} to {max(v):+.3f})"
                for k, v in shares.items()
            )
        )
        print(
            "largest: "
            + ", ".join(f"{k} {largest.count(k)}" for k in FIXES)
            + f"; P negative in {sum(v < 0 for v in shares['P'])} of {len(largest)}\n"
        )
        neg_p += sum(v < 0 for v in shares["P"])
        total += len(largest)
        if cell in ("A", "B"):
            for k, v in shares.items():
                pooled[k].extend(v)
    print("=== cells A and B pooled")
    print(
        "; ".join(
            f"{k} median {statistics.median(v):+.3f} ({min(v):+.3f} to {max(v):+.3f})"
            for k, v in pooled.items()
        )
    )
    print(f"P negative over all cells: {neg_p} of {total}")
    print("\n=== chance the cell G rule passes (A largest in at least 4 of 5)")
    print(f"as stated, rate 0.9: {binomial_at_least(4, 5, 0.9):.4f}")
    print(f"cell A only, rate 0.8: {binomial_at_least(4, 5, 0.8):.4f}")
    print(f"pooled, uniform prior on the rate (9 of 10): {beta_binomial_at_least(4, 5, 10, 2):.4f}")
    print(f"cell A only, uniform prior (4 of 5): {beta_binomial_at_least(4, 5, 5, 2):.4f}")


if __name__ == "__main__":
    main()
