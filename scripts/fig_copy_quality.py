"""Figure 3 of PHASE4_PLAN.md: quality against copying for cell A (F-004), every seed.

Each seed is one path through training: across, the share of samples that are copies at a
grid centre; up, C there (mean sliced Wasserstein over five checkpoints 1,000 apart). Points
are joined in training order, the first centre is a square, the peak the frozen rule picks a
ring. The copying floor and the level perfect samples reach are drawn as lines. The figure
shows the distance rising from where the copy share is still zero, peaking at copy shares from
0.015 to 0.433 depending on the seed, and falling back as copying grows; it decides nothing
beyond F-004.

Uses `fig_h2_curves.load`, which runs the frozen reader's code and refuses to draw if S or
the P2a count differs from F-004's stored read. Writes one PNG and prints the numbers drawn.

    uv run python scripts/fig_copy_quality.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_h2_curves import CELL_A, OUT, load


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spread, drawn = load(CELL_A)
    print(f"{CELL_A.label} ({CELL_A.finding}): S {spread:.4f}; copy share and C at grid centres")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colours = plt.get_cmap("viridis")([i / 4 for i in range(5)])
    for d, colour in zip(drawn, colours, strict=True):
        j = d.judged
        ax.plot(j.copies, j.quality, "o-", color=colour, ms=3, lw=1, label=f"seed {d.whole.seed}")
        ax.plot(j.copies[0], j.quality[0], "s", color=colour, ms=6)
        ax.plot(j.copies[d.top], j.quality[d.top], "o", mfc="none", mec=colour, ms=10, mew=1.5)
        print(
            f"  seed {d.whole.seed}: first centre {j.centres[0]:,} copy {j.copies[0]:.3f}"
            f" C {j.quality[0]:.3f}; peak {j.centres[d.top]:,} copy {j.copies[d.top]:.3f}"
            f" C {j.quality[d.top]:.3f}; last {j.centres[-1]:,} copy {j.copies[-1]:.3f}"
            f" C {j.quality[-1]:.3f}"
        )
    floor = sum(d.whole.floor for d in drawn) / len(drawn)
    perfect = sum(d.whole.sw_floor for d in drawn) / len(drawn)
    ax.axhline(floor, color="black", ls="--", lw=1, label="copying floor (mean of seeds)")
    ax.axhline(perfect, color="grey", ls=":", lw=1, label="perfect samples")
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("share of samples that are copies")
    ax.set_ylabel("distance to true distribution")
    ax.set_title("Cell A (F-004): distance to the true distribution against copying")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_copy_quality.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'fig3_copy_quality.png'}")


if __name__ == "__main__":
    main()
