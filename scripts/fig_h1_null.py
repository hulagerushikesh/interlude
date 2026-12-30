"""Figure 4 of PHASE4_PLAN.md: the H1 null (F-003), every seed.

For each n and seed: the mean unexplained share u (0 explains all, 1 nothing) of the
network's difference from the true score, on noised fresh points in the D-028 band inside
the window, for the baseline (a fitted mix of the true and copying scores) and the four
smoothing families. Logarithmic scale, because families 2 and 3 leave thousands. This is
the main average of `h1_read_stop.py` (mean, band share 0.1), computed with its own code,
and the script refuses to draw unless the means over seeds match F-003's stored read.
Writes one PNG and prints the numbers drawn.

    uv run python scripts/fig_h1_null.py
"""

import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_h2_curves import OUT
from h1_read_stage1 import NS, load
from h1_read_stop import FAMILIES, add_families, cells

SEEDS = [0, 1, 2, 3, 4]
TABLES, RESULTS = Path("results/tables/h1"), Path("results")
SHARE = 0.1
# F-003, from `results/tables/h1/stop_read_seeds0-4.txt` (mean, band share 0.1)
RECORDED = {
    "baseline": [0.826, 0.866, 0.889, 0.901],
    "blur": [1.419, 1.815, 2.253, 2.768],
    "best K": [0.793, 0.870, 0.910, 0.933],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {n: [load(n, s, TABLES, RESULTS) for s in SEEDS] for n in NS}
    for rs in runs.values():
        for r in rs:
            add_families(r, TABLES)
    names = {"baseline": "baseline: true + copying mix", **FAMILIES}
    markers = dict(zip(names, "ovs^D", strict=True))
    u = {
        f: {n: [statistics.fmean(cells(r, f, SHARE)) for r in rs] for n, rs in runs.items()}
        for f in names
    }
    for f, want in RECORDED.items():
        got = [round(statistics.fmean(u[f][n]), 3) for n in NS]
        if got != want:
            raise SystemExit(f"{f}: means {got} differ from F-003's {want}")

    fig, ax = plt.subplots(figsize=(7, 5))
    for k, (f, name) in enumerate(names.items()):
        shift = 1 + 0.04 * (k - 2)
        for n in NS:
            ax.plot([n * shift] * len(SEEDS), u[f][n], markers[f], color=f"C{k}", ms=4, alpha=0.7)
        means = [statistics.fmean(u[f][n]) for n in NS]
        ax.plot([n * shift for n in NS], means, "-", color=f"C{k}", lw=1, label=name)
        print(f"{name:30} " + "  ".join(f"n {n}: {m:.3f}" for n, m in zip(NS, means, strict=True)))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.set_xlabel("training set size n")
    ax.set_ylabel("unexplained share (lower is better; 1 explains nothing)")
    ax.set_title(
        "H1 (F-003): no family beats the baseline, except narrowly at n = 256", fontsize=10
    )
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_h1_null.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'fig4_h1_null.png'}")


if __name__ == "__main__":
    main()
