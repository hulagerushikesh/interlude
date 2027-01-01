"""Print the undo-the-shrinking numbers of F-028 and F-029 that `h2_shape_undo.py` does not.

Reads the three stored undo CSVs only (no set is redrawn); prints only; a few seconds.
Written for the sceptic pass (`docs/research/sceptic-F-028-F-029.md`, section 5); everything
here was read after the fact and decides nothing.

    uv run python scripts/h2_undo_read_all.py

Per cell and seed, with five-member means: the share of W's rise left, L_k =
[W_k(peak) - W_k(min)] / [W(peak) - W(min)], for k = across, along, both; the share of the
fall left; the change of W at the min and peak under "both"; the copy share per centre; the
rise's standard error and L_both's, by the delta method from the five members at each centre
(W and W_both are paired within a member; the min and peak members are independent); and
the share left with the min unstretched, [W_both(peak) - W(min)] / [W(peak) - W(min)].
Then per cell and pooled: medians, categories, counts below 0.5, ranges; and the chance of
the cell D prediction passing from the step-1 values, by exact enumeration of five draws
with replacement.
"""

import csv
import itertools
import statistics
from pathlib import Path

TABLES = Path("results/tables/h2")
CELLS = {"A": "undo_d16_n192.csv", "B": "undo_d24_n160.csv", "D": "undo_d32_n128.csv"}
KINDS = ("across", "along", "both")
CENTRES = ("min", "peak", "fall")


def category(median: float) -> str:
    if median <= 0.25:
        return "most"
    if median >= 0.75:
        return "little"
    return "part"


def cov(x: list[float], y: list[float]) -> float:
    mx, my = statistics.fmean(x), statistics.fmean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (len(x) - 1)


def prior(values: list[float]) -> tuple[float, dict[str, float]]:
    """Chance, over five draws with replacement, that the cell D rule passes; and the
    chance of each median category."""
    hit = total = 0
    cats: dict[str, int] = dict.fromkeys(("most", "part", "little"), 0)
    for draw in itertools.product(values, repeat=5):
        total += 1
        c = category(statistics.median(draw))
        cats[c] += 1
        hit += c == "part" and sum(v < 0.5 for v in draw) >= 4
    return hit / total, {k: v / total for k, v in cats.items()}


def rng(values: list[float]) -> str:
    return f"{min(values):+.3f} to {max(values):+.3f}"


def main() -> None:
    per_cell: dict[str, dict[str, list[float]]] = {}
    for cell, name in CELLS.items():
        with (TABLES / name).open() as f:
            rows = list(csv.DictReader(f))
        got: dict[str, list[float]] = {
            k: []
            for k in (
                *(f"L_{k}" for k in KINDS),
                *(f"fall_{k}" for k in KINDS),
                "dmin",
                "dpeak",
                "rise_se",
                "L_se",
                "L_min_unstretched",
                "copy_peak",
            )
        }
        print(f"=== cell {cell} ({name})")
        for seed in sorted({int(r["seed"]) for r in rows}):
            col: dict[tuple[str, str], list[float]] = {}
            share: dict[str, float] = {}
            for c in CENTRES:
                rs = [r for r in rows if int(r["seed"]) == seed and r["centre"] == c]
                if len(rs) != 5:
                    raise SystemExit(f"cell {cell} seed {seed} {c}: {len(rs)} members, not 5")
                for k in ("w", *(f"w_{k}" for k in KINDS)):
                    col[(c, k)] = [float(r[k]) for r in rs]
                share[c] = statistics.fmean(float(r["copy_share"]) for r in rs)
            m = {key: statistics.fmean(v) for key, v in col.items()}
            rise = m[("peak", "w")] - m[("min", "w")]
            drop = m[("peak", "w")] - m[("fall", "w")]
            for k in KINDS:
                got[f"L_{k}"].append((m[("peak", f"w_{k}")] - m[("min", f"w_{k}")]) / rise)
                got[f"fall_{k}"].append((m[("peak", f"w_{k}")] - m[("fall", f"w_{k}")]) / drop)
            lb = got["L_both"][-1]
            var_n = var_d = cov_nd = 0.0
            for c in ("min", "peak"):
                a, b = col[(c, "w_both")], col[(c, "w")]
                var_n += statistics.variance(a) / 5
                var_d += statistics.variance(b) / 5
                cov_nd += cov(a, b) / 5
            got["rise_se"].append(var_d**0.5)
            got["L_se"].append(max(var_n - 2 * lb * cov_nd + lb**2 * var_d, 0) ** 0.5 / rise)
            got["dmin"].append(m[("min", "w")] - m[("min", "w_both")])
            got["dpeak"].append(m[("peak", "w")] - m[("peak", "w_both")])
            got["L_min_unstretched"].append((m[("peak", "w_both")] - m[("min", "w")]) / rise)
            got["copy_peak"].append(share["peak"])
            print(
                f"seed {seed}: rise {rise:.4f} (se {got['rise_se'][-1]:.4f});"
                + "".join(f" L_{k} {got[f'L_{k}'][-1]:+.3f}" for k in KINDS)
                + f" (se {got['L_se'][-1]:.2f});"
                + "".join(f" fall_{k} {got[f'fall_{k}'][-1]:+.3f}" for k in KINDS)
                + f"; W change min {got['dmin'][-1]:.4f} peak {got['dpeak'][-1]:.4f};"
                f" L with min unstretched {got['L_min_unstretched'][-1]:+.3f};"
                " copy share " + " / ".join(f"{share[c]:.3f}" for c in CENTRES)
            )
        med = statistics.median(got["L_both"])
        print(
            f"median L_both {med:+.3f} ({category(med)}), below 0.5 in"
            f" {sum(v < 0.5 for v in got['L_both'])} of {len(got['L_both'])};"
            f" L_across {rng(got['L_across'])}; L_along {rng(got['L_along'])};"
            f" W change min {rng(got['dmin'])}, peak {rng(got['dpeak'])};"
            f" rise se {rng(got['rise_se'])}; L_both se {rng(got['L_se'])};"
            f" L with min unstretched {rng(got['L_min_unstretched'])}"
            f" ({sum(v < 0 for v in got['L_min_unstretched'])} below 0)\n"
        )
        per_cell[cell] = got
    ab = {k: per_cell["A"][k] + per_cell["B"][k] for k in per_cell["A"]}
    print("=== cells A and B pooled")
    print(
        f"median L_both {statistics.median(ab['L_both']):+.3f},"
        f" below 0.5 in {sum(v < 0.5 for v in ab['L_both'])} of 10;"
        f" L_across {rng(ab['L_across'])}; L_along {rng(ab['L_along'])};"
        f" fall_both {rng(ab['fall_both'])}, median {statistics.median(ab['fall_both']):+.3f}"
    )
    every = ab["L_both"] + per_cell["D"]["L_both"]
    print(f"all 15 seeds: median L_both {statistics.median(every):+.3f}")
    print("\n=== chance the cell D rule passes, five draws with replacement from step 1")
    for label, values in (
        ("A and B", ab["L_both"]),
        ("A", per_cell["A"]["L_both"]),
        ("B", per_cell["B"]["L_both"]),
    ):
        p, cats = prior(values)
        print(
            f"{label}: pass {p:.3f}; median category "
            + ", ".join(f"{k} {v:.2f}" for k, v in cats.items())
        )


if __name__ == "__main__":
    main()
