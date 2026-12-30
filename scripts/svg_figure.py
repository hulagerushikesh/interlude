"""A small SVG writer for the site's figures (docs/DESIGN.md sections 4 and 6).

The SVG carries no colours, fonts or line styles of its own. Every mark has a class, and
`web/src/styles/base.css` gives each class its colour and dash pattern from the site's tokens,
so a figure follows the page into the dark theme and into print, and the four series meanings
are the same in every figure:

    learned    the trained network: accent colour, solid line, dot markers
    true       the true distribution: ink, dotted
    copy       the copying (training-set) solution: copy colour, dashed
    threshold  a level a rule uses (not a series): soft ink, dash-dot

The figure is inlined into the page by `web/src/lib/remark-figures.mjs`, which accepts only
the plain elements written here (no ids, no scripts, no styles).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

TICK_FONT = 13  # user units; the wide figures are drawn about the size they are shown
LABEL_FONT = 14


def num(value: float) -> str:
    """A coordinate rounded to 0.1 user units, without a trailing ".0"."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def attrs(**values: str | float) -> str:
    """Attributes in the order given; `cls` becomes `class`, `_` becomes `-`."""
    parts = []
    for key, value in values.items():
        name = "class" if key == "cls" else key.replace("_", "-")
        text = num(value) if isinstance(value, float | int) else escape(value, {'"': "&quot;"})
        parts.append(f'{name}="{text}"')
    return " ".join(parts)


@dataclass
class Scale:
    """Maps data values to user units, linearly or on a base-10 log scale."""

    lo: float
    hi: float
    start: float  # user units at lo
    end: float  # user units at hi
    log: bool = False

    def __call__(self, value: float) -> float:
        f = math.log10 if self.log else float
        share = (f(value) - f(self.lo)) / (f(self.hi) - f(self.lo))
        return self.start + share * (self.end - self.start)


@dataclass
class Panel:
    """One set of axes: a box in user units, an x and a y scale, and the marks drawn in it."""

    left: float
    top: float
    width: float
    height: float
    x: Scale = field(init=False)
    y: Scale = field(init=False)
    marks: list[str] = field(default_factory=list)

    def set_scales(self, x_lo: float, x_hi: float, y_lo: float, y_hi: float, x_log: bool) -> None:
        self.x = Scale(x_lo, x_hi, self.left, self.left + self.width, x_log)
        self.y = Scale(y_lo, y_hi, self.top + self.height, self.top)

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    def line(self, xs: Sequence[float], ys: Sequence[float], cls: str) -> None:
        points = " ".join(f"{num(self.x(a))},{num(self.y(b))}" for a, b in zip(xs, ys, strict=True))
        self.marks.append(f"<polyline {attrs(cls=cls, points=points)}/>")

    def level(
        self, value: float, cls: str, label: str, above: bool = True, at: str = "end"
    ) -> None:
        """A horizontal line across the panel, labelled above or below one of its ends."""
        y = self.y(value)
        self.marks.append(f"<line {attrs(cls=cls, x1=self.left, y1=y, x2=self.right, y2=y)}/>")
        ty = y - 5 if above else y + LABEL_FONT + 2
        tx = self.right - 4 if at == "end" else self.left + 6
        self.text(tx, ty, label, f"series-label {cls}-label", anchor=at)

    def dots(self, xs: Sequence[float], ys: Sequence[float], cls: str, r: float = 2.2) -> None:
        for a, b in zip(xs, ys, strict=True):
            self.marks.append(f"<circle {attrs(cls=cls, cx=self.x(a), cy=self.y(b), r=r)}/>")

    def ring(self, a: float, b: float, cls: str, r: float = 6.5) -> None:
        self.marks.append(f"<circle {attrs(cls=cls, cx=self.x(a), cy=self.y(b), r=r)}/>")

    def cross(self, a: float, b: float, cls: str, size: float = 6.0) -> None:
        cx, cy = self.x(a), self.y(b)
        d = (
            f"M{num(cx - size)},{num(cy - size)}L{num(cx + size)},{num(cy + size)}"
            f"M{num(cx - size)},{num(cy + size)}L{num(cx + size)},{num(cy - size)}"
        )
        self.marks.append(f"<path {attrs(cls=cls, d=d)}/>")

    def square(self, a: float, b: float, cls: str, size: float = 4.5) -> None:
        x, y = self.x(a) - size, self.y(b) - size
        self.marks.append(f"<rect {attrs(cls=cls, x=x, y=y, width=2 * size, height=2 * size)}/>")

    def text(self, x: float, y: float, words: str, cls: str, anchor: str = "start") -> None:
        cls = f"{cls} anchor-{anchor}"
        self.marks.append(f"<text {attrs(cls=cls, x=x, y=y)}>{escape(words)}</text>")

    def axes(
        self,
        x_ticks: Sequence[tuple[float, str]],
        y_ticks: Sequence[tuple[float, str]],
        x_name: str | None,
        y_name: str,
    ) -> None:
        """Left and bottom axis lines, ticks with mono labels, and the axis names."""
        frame = f"M{num(self.left)},{num(self.top)}V{num(self.bottom)}H{num(self.right)}"
        self.marks.append(f"<path {attrs(cls='axis', d=frame)}/>")
        for value, label in x_ticks:
            x = self.x(value)
            d = f"M{num(x)},{num(self.bottom)}v5"
            self.marks.append(f"<path {attrs(cls='axis', d=d)}/>")
            if label:
                self.text(x, self.bottom + 7 + TICK_FONT, label, "tick", anchor="middle")
        for value, label in y_ticks:
            y = self.y(value)
            self.marks.append(f"<path {attrs(cls='axis', d=f'M{num(self.left)},{num(y)}h-5')}/>")
            self.text(self.left - 8, y + TICK_FONT * 0.35, label, "tick", anchor="end")
        if x_name:
            self.text(self.right, self.bottom + 14 + 2 * TICK_FONT, x_name, "axis-name", "end")
        self.text(self.left, self.top - 10, y_name, "axis-name")


def svg(width: float, height: float, panels: Sequence[Panel], extra: Sequence[str] = ()) -> str:
    """The whole figure. Its alt text is added by the site, which knows the note's words."""
    box = f"0 0 {num(width)} {num(height)}"
    head = f'<svg xmlns="http://www.w3.org/2000/svg" {attrs(viewBox=box)}>'
    body = [mark for panel in panels for mark in panel.marks] + list(extra)
    return "\n".join([head, *body, "</svg>"]) + "\n"


def log_ticks(lo: float, hi: float) -> list[tuple[float, str]]:
    """Powers of ten from lo to hi, labelled 10^k as plain text (10³ and so on)."""
    supers = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    first, last = math.ceil(math.log10(lo)), math.floor(math.log10(hi))
    return [(10.0**k, f"10{str(k).translate(supers)}") for k in range(first, last + 1)]


def minor_log_ticks(lo: float, hi: float) -> list[tuple[float, str]]:
    """Unlabelled ticks at 2 to 9 times each power of ten inside lo to hi."""
    out = []
    for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
        out += [(m * 10.0**k, "") for m in range(2, 10) if lo <= m * 10.0**k <= hi]
    return out


def linear_ticks(lo: float, hi: float, step: float, digits: int) -> list[tuple[float, str]]:
    count = round((hi - lo) / step)
    return [(lo + i * step, f"{lo + i * step:.{digits}f}") for i in range(count + 1)]
