"""Figures 1 and 2 of PHASE4_PLAN.md: the H2 quality curves, every seed shown.

Figure 1, cell A (F-004): top, C (mean sliced Wasserstein over five checkpoints 1,000 apart)
at the centres the frozen rule judges, for all five seeds, with the copying floor and the level
perfect samples reach; the peak each seed's dip test picks is a ring (dip) or a cross (no dip).
Bottom, the copy share at the same centres, with the 0.9 line where copying counts as
saturated.

Figure 2, the other confirmed settings: cell B (F-005), cell D (F-015) and the width-256
denser test (F-018), one panel each, drawn the same way.

The judged centres, S and P2a come from the frozen readers' own code (`h2_confirm_read.py`
for cells A, B and D; `h2_dense_read.py` for the denser test), and the script refuses to draw
if S or the P2a count differs from what the findings record. Reads stored rows only; writes
two PNG files and prints the numbers drawn.

    uv run python scripts/fig_h2_curves.py
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from h2_confirm_read import on_grid
from h2_dense_read import DENSE_CENTRES, read_cell
from h2_read_stored import RESULTS, Curve, read_curve
from matplotlib.axes import Axes

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

OUT = Path("results/figures")
SATURATED = 0.9


@dataclass
class Cell:
    label: str
    finding: str
    config: Path
    seeds: list[int]
    dense: bool  # judged on the denser test's centres
    spread: float  # S as the finding's stored reader output records it
    dipped: int  # P2a count as the finding records it


CELL_A = Cell(
    "Cell A: d 16, n 192", "F-004", Path("configs/h2_conf_d16_n192.yaml"),
    [20, 21, 22, 23, 24], False, 0.0268, 5,
)  # fmt: skip
OTHERS = [
    Cell(
        "Cell B: d 24, n 160", "F-005", Path("configs/h2_conf_d24_n160.yaml"),
        [20, 21, 22, 23, 24], False, 0.0228, 5,
    ),
    Cell(
        "Cell D: d 32, n 128", "F-015", Path("configs/h2_wide_d32_n128_s33_more.yaml"),
        [30, 31, 32, 33, 34], False, 0.0342, 4,
    ),
    Cell(
        "Width 256, denser centres", "F-018", Path("configs/h2_dense_w256_d16_n192.yaml"),
        [40, 41, 42, 43, 44], True, 0.0595, 4,
    ),
]  # fmt: skip


@dataclass
class Drawn:
    whole: Curve  # the run read by read_curve: floors, seed and copy share over training
    judged: Curve  # the centres the rule judges
    dip: bool
    top: int  # index into judged


def load(cell: Cell) -> tuple[float, list[Drawn]]:
    config = load_config(cell.config)
    joined = config.source is not None and config.source.kind == "continue"
    shape = config.source.config if config.source is not None else cell.config
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    wholes = []
    for seed in cell.seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        rows = [r for r in samples if r.run_id in ids]
        wholes.append(read_curve(shape, seed, rows, [r for r in errors if r.run_id in ids]))
    centres = DENSE_CENTRES if cell.dense else on_grid(wholes[0]).centres
    spread, results = read_cell(cell.config, cell.seeds, centres)
    drawn = [Drawn(w, c, dip, peak.top) for w, (c, dip, peak) in zip(wholes, results, strict=True)]
    dipped = sum(d.dip for d in drawn)
    if dipped != cell.dipped or round(spread, 4) != cell.spread:
        raise SystemExit(f"{cell.label}: S {spread:.4f}, P2a {dipped}; {cell.finding} differs")
    return spread, drawn


def panel(ax: Axes, cell: Cell, spread: float, drawn: list[Drawn]) -> None:
    colours = plt.get_cmap("viridis")([i / 4 for i in range(5)])
    for d, colour in zip(drawn, colours, strict=True):
        ax.plot(d.judged.centres, d.judged.quality, "o-", color=colour, ms=3, lw=1, alpha=0.8)
        mark = "o" if d.dip else "x"
        ax.plot(
            d.judged.centres[d.top], d.judged.quality[d.top], mark, mfc="none",
            mec=colour, ms=9, mew=1.5, label=f"seed {d.whole.seed}: dip {'yes' if d.dip else 'no'}",
        )  # fmt: skip
    floor = sum(d.whole.floor for d in drawn) / len(drawn)
    perfect = sum(d.whole.sw_floor for d in drawn) / len(drawn)
    ax.axhline(floor, color="black", ls="--", lw=1, label="copying floor (mean of seeds)")
    ax.axhline(perfect, color="grey", ls=":", lw=1, label="perfect samples")
    dipped = sum(d.dip for d in drawn)
    ax.set_title(f"{cell.label} ({cell.finding}): dip in {dipped} of 5, S {spread:.3f}")
    ax.set_xscale("log")
    ax.set_ylabel("distance to true distribution")
    ax.legend(fontsize=6, loc="lower left", ncol=2)


def copies(ax: Axes, drawn: list[Drawn]) -> None:
    colours = plt.get_cmap("viridis")([i / 4 for i in range(5)])
    for d, colour in zip(drawn, colours, strict=True):
        ax.plot(d.whole.centres, d.whole.copies, color=colour, lw=1)
    ax.axhline(SATURATED, color="black", ls="--", lw=1, label="copying saturated (0.9)")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("training steps")
    ax.set_ylabel("share of samples that are copies")
    ax.legend(fontsize=6, loc="upper left")


def report(cell: Cell, spread: float, drawn: list[Drawn]) -> None:
    print(f"{cell.label} ({cell.finding}), {cell.config.name}: S {spread:.4f}")
    for d in drawn:
        j = d.judged
        print(
            f"  seed {d.whole.seed}: dip {'yes' if d.dip else 'no'}, peak {j.quality[d.top]:.3f}"
            f" at {j.centres[d.top]:,}; copying floor {d.whole.floor:.3f}, perfect"
            f" {d.whole.sw_floor:.3f}; last copy share {d.whole.copies[-1]:.3f}"
            f" at {d.whole.centres[-1]:,}"
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spread, drawn = load(CELL_A)
    report(CELL_A, spread, drawn)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    panel(top, CELL_A, spread, drawn)
    copies(bottom, drawn)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_h2_cell_a.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(OTHERS), 1, figsize=(7, 3.2 * len(OTHERS)))
    for ax, cell in zip(axes, OTHERS, strict=True):
        spread, drawn = load(cell)
        report(cell, spread, drawn)
        panel(ax, cell, spread, drawn)
    axes[-1].set_xlabel("training steps")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_h2_settings.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'fig1_h2_cell_a.png'} and {OUT / 'fig2_h2_settings.png'}")


if __name__ == "__main__":
    main()
