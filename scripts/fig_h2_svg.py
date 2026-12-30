"""The site's SVG versions of the three H2 figures, in the site's own style (R-012).

Draws the same numbers as `fig_h2_curves.py` (figures 1 and 2 of PHASE4_PLAN.md) and
`fig_copy_quality.py` (figure 3), read by the same `fig_h2_curves.load`, which runs the
frozen readers' code and refuses to draw if S or the P2a count differs from what F-004,
F-005, F-015 and F-018 record. Nothing is computed here beyond means of the floors, which the
PNG scripts also draw.

Style (docs/DESIGN.md sections 4 and 6, through the classes in `svg_figure.py`): every line
that is the trained network is the accent colour, solid, with dots at the judged centres;
the copying floor is dashed in the copy colour; the level perfect samples reach is dotted
ink; the 0.9 copy share is a dash-dot soft-ink line. Every seed is drawn; rings mark the peak
each seed's dip test picks, crosses a seed with no dip, squares the first centre. Lines are
labelled directly. Shapes and dash patterns, not colour, tell the series apart, so the
figures read in black and white.

Each figure is written twice, about 720 and 360 user units wide: the site shows the narrow
one on phones so the text stays legible. Writes six SVG files to results/figures/ and prints
the numbers drawn. Reads stored rows only; about a minute and 1.2 GB of memory.

    uv run python scripts/fig_h2_svg.py
"""

from collections.abc import Sequence
from dataclasses import dataclass

from fig_h2_curves import CELL_A, OTHERS, OUT, Cell, Drawn, load
from svg_figure import (
    LABEL_FONT,
    Panel,
    linear_ticks,
    log_ticks,
    minor_log_ticks,
    svg,
)

STEPS = (2_000.0, 3_000_000.0)  # x range of every training-steps axis, log
DISTANCE = (0.0, 0.35)  # y range of every distance axis
SATURATED = 0.9
TITLES = {
    "F-004": "16 dimensions, 192 training points",
    "F-005": "24 dimensions, 160 training points",
    "F-015": "32 dimensions, 128 training points",
    "F-018": "Network twice as wide, denser checkpoints",
}


@dataclass
class Size:
    name: str  # "" for the wide file, ".narrow" for the phone one
    width: float
    left: float
    right: float
    tall: float  # height of a distance panel
    short: float  # height of the copy-share panel


SIZES = [Size("", 720, 56, 14, 260, 150), Size(".narrow", 360, 50, 10, 200, 130)]


def floors(drawn: Sequence[Drawn]) -> tuple[float, float]:
    """Mean over seeds of the copying floor and of what perfect samples score."""
    n = len(drawn)
    return sum(d.whole.floor for d in drawn) / n, sum(d.whole.sw_floor for d in drawn) / n


def step_axes(p: Panel, named: bool, labelled: bool) -> None:
    """Training steps across (tick labels left off when the panel below carries them)."""
    ticks = [(v, s if labelled else "") for v, s in log_ticks(*STEPS)]
    p.axes(
        ticks + minor_log_ticks(*STEPS),
        linear_ticks(0.0, 0.3, 0.1, 1),
        "training steps (log scale)" if named else None,
        "distance to true distribution",
    )


def distance_panel(p: Panel, drawn: Sequence[Drawn], named: bool, labelled: bool) -> None:
    """Every seed's C at its judged centres, its peak, and the two levels."""
    p.set_scales(*STEPS, *DISTANCE, x_log=True)
    floor, perfect = floors(drawn)
    p.level(perfect, "true", "perfect samples")
    p.level(floor, "copy", "copying floor", above=False, at="start")
    for d in drawn:
        j = d.judged
        xs = [float(c) for c in j.centres]
        p.line(xs, j.quality, "learned")
        p.dots(xs, j.quality, "learned-dot")
        mark = p.ring if d.dip else p.cross
        mark(xs[d.top], j.quality[d.top], "peak" if d.dip else "no-dip")
    p.text(p.right - 4, p.top + LABEL_FONT, "trained network, 5 runs", "series-label learned-label",
           anchor="end")  # fmt: skip
    step_axes(p, named, labelled)


def copies_panel(p: Panel, drawn: Sequence[Drawn]) -> None:
    p.set_scales(*STEPS, 0.0, 1.0, x_log=True)
    p.level(SATURATED, "threshold", "0.9: copying counts as saturated", above=False, at="start")
    for d in drawn:
        p.line([float(c) for c in d.whole.centres], d.whole.copies, "learned")
    # Lower right is empty: the copy share is near 0.9 there by the end of training.
    p.text(p.right - 4, p.y(0.15), "trained network, 5 runs", "series-label learned-label",
           anchor="end")  # fmt: skip
    p.axes(
        log_ticks(*STEPS) + minor_log_ticks(*STEPS),
        linear_ticks(0.0, 1.0, 0.5, 1),
        "training steps (log scale)",
        "share of samples that are copies",
    )


def figure_1(size: Size, drawn: Sequence[Drawn]) -> str:
    """Cell A: distance over training above, copy share below, on one x axis."""
    w = size.width - size.left - size.right
    top = Panel(size.left, 28, w, size.tall)
    distance_panel(top, drawn, named=False, labelled=False)
    bottom = Panel(size.left, top.bottom + 52, w, size.short)
    copies_panel(bottom, drawn)
    return svg(size.width, bottom.bottom + 56, [top, bottom])


def figure_settings(size: Size, cells: Sequence[tuple[Cell, Sequence[Drawn]]]) -> str:
    """The other three settings, one panel each, on shared axes."""
    w = size.width - size.left - size.right
    panels, y = [], 0.0
    for i, (cell, drawn) in enumerate(cells):
        title = TITLES[cell.finding]
        dipped = f"dip found in {sum(d.dip for d in drawn)} of 5 runs"
        lines = [f"{title} · {dipped}"] if size.name == "" else [title, dipped]
        y += 22 * len(lines) + 30
        p = Panel(size.left, y, w, size.tall * 0.8)
        for k, line in enumerate(lines):
            p.text(0, y - 30 - 22 * (len(lines) - 1 - k), line, "panel-title")
        distance_panel(p, drawn, named=i == len(cells) - 1, labelled=True)
        panels.append(p)
        y = p.bottom + 40
    return svg(size.width, y + 16, panels)


def figure_copy_quality(size: Size, drawn: Sequence[Drawn]) -> str:
    """Cell A: distance at each judged centre against the copy share there."""
    w = size.width - size.left - size.right
    p = Panel(size.left, 28, w, size.tall * 1.2)
    p.set_scales(0.0, 1.0, *DISTANCE, x_log=False)
    floor, perfect = floors(drawn)
    p.level(perfect, "true", "perfect samples")
    p.level(floor, "copy", "copying floor", above=False, at="start")
    for d in drawn:
        j = d.judged
        p.line(j.copies, j.quality, "learned")
        p.dots(j.copies, j.quality, "learned-dot")
        p.square(j.copies[0], j.quality[0], "start")
        p.ring(j.copies[d.top], j.quality[d.top], "peak")
    p.text(p.right - 4, p.top + LABEL_FONT, "trained network, 5 runs", "series-label learned-label",
           anchor="end")  # fmt: skip
    p.axes(
        linear_ticks(0.0, 1.0, 0.2, 1),
        linear_ticks(0.0, 0.3, 0.1, 1),
        "share of samples that are copies",
        "distance to true distribution",
    )
    return svg(size.width, p.bottom + 56, [p])


def report(cell: Cell, spread: float, drawn: Sequence[Drawn]) -> None:
    floor, perfect = floors(drawn)
    print(f"{cell.label} ({cell.finding}): S {spread:.4f}; mean copying floor {floor:.4f},"
          f" mean perfect {perfect:.4f}")  # fmt: skip
    for d in drawn:
        j = d.judged
        print(
            f"  seed {d.whole.seed}: dip {'yes' if d.dip else 'no'}, peak {j.quality[d.top]:.3f}"
            f" at {j.centres[d.top]:,} (copy share {j.copies[d.top]:.3f}); first centre"
            f" {j.centres[0]:,} C {j.quality[0]:.3f}; last copy share {d.whole.copies[-1]:.3f}"
        )


def write(name: str, text: str) -> None:
    path = OUT / name
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path} ({len(text.encode()):,} bytes)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spread, cell_a = load(CELL_A)
    report(CELL_A, spread, cell_a)
    others = []
    for cell in OTHERS:
        spread, drawn = load(cell)
        report(cell, spread, drawn)
        others.append((cell, drawn))
    for size in SIZES:
        write(f"fig1_h2_cell_a{size.name}.svg", figure_1(size, cell_a))
        write(f"fig2_h2_settings{size.name}.svg", figure_settings(size, others))
        write(f"fig3_copy_quality{size.name}.svg", figure_copy_quality(size, cell_a))


if __name__ == "__main__":
    main()
