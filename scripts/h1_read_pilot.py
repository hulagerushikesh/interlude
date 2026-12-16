"""Read the H1 pilot (H1_PLAN.md, section 4, step 1). Exploratory; decides nothing.

Reads the per-run CSVs written by `h1_pilot.py` and prints, for each run:

  by set     for each evaluation set (train, fresh, path), over all checkpoints
             and all 16 noise levels: the median unexplained share of the
             baseline (u_baseline) and of the blur family (u_blur), the share
             of rows where blur leaves less unexplained than the baseline, and
             how many fitted widths h sit at an end of their range
  by level   on noised fresh points, per noise level: the same medians over
             checkpoints, the median fitted h and the median gap (the
             copying-versus-true difference that will set the informative band)
  by time    on noised fresh points, the median fitted h over the noise levels
             whose median gap is at least a tenth of the run's largest (a
             stand-in for the informative band, which is not yet defined), in
             blocks of training steps; this is the shape P1b asks about

The informative band is undefined (H1_PLAN.md, section 3), so nothing here is
read against a prediction. Prints only; saves nothing.

    uv run python scripts/h1_read_pilot.py --seed 0
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

STEP_BLOCKS = [(0, 3_000), (3_000, 10_000), (10_000, 30_000), (30_000, 100_000), (100_000, 10**9)]
GAP_SHARE = 0.1


def number(value: str) -> float | None:
    return None if value in ("", "None") else float(value)


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def read_run(path: Path) -> None:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    print(f"\n{rows[0]['run_id']}  n = {rows[0]['n']}  ({len(rows)} rows)")

    print("  set     u_baseline  u_blur  blur better  h at edge")
    for name in ("train", "fresh", "path"):
        mine = [r for r in rows if r["eval_set"] == name]
        base = [v for r in mine if (v := number(r["u_baseline"])) is not None]
        blur = [v for r in mine if (v := number(r["u_blur"])) is not None]
        pairs = [
            (b, u)
            for r in mine
            if (b := number(r["u_baseline"])) is not None and (u := number(r["u_blur"])) is not None
        ]
        better = sum(u < b for b, u in pairs) / len(pairs) if pairs else float("nan")
        edge = sum(r["h_at_edge"] == "True" for r in mine)
        print(
            f"  {name:6}  {median(base):10.3f}  {median(blur):6.3f}  {better:11.0%}"
            f"  {edge:4d} of {len(mine)}"
        )

    fresh = [r for r in rows if r["eval_set"] == "fresh"]
    by_level: dict[float, list[dict[str, str]]] = defaultdict(list)
    for r in fresh:
        by_level[float(r["noise_level"])].append(r)
    gaps = {t: median([float(r["gap"]) for r in rs]) for t, rs in by_level.items()}
    top = max(gaps.values())
    band = [t for t, g in gaps.items() if g >= GAP_SHARE * top]

    print("  fresh points by noise level (medians over checkpoints)")
    print("  level     gap      u_baseline  u_blur  h")
    for t in sorted(by_level):
        rs = by_level[t]
        base = [v for r in rs if (v := number(r["u_baseline"])) is not None]
        blur = [v for r in rs if (v := number(r["u_blur"])) is not None]
        mark = " *" if t in band else ""
        print(
            f"  {t:7.4f}  {gaps[t]:7.4f}  {median(base):10.3f}  {median(blur):6.3f}"
            f"  {median([float(r['h_blur']) for r in rs]):.4f}{mark}"
        )
    print(f"  * gap at least {GAP_SHARE:.0%} of its largest ({len(band)} levels)")

    print("  fresh points, levels marked *, by training step")
    print("  steps              checkpoints  median h  median u_blur  median u_baseline")
    for low, high in STEP_BLOCKS:
        rs = [r for r in fresh if low <= int(r["step"]) < high and float(r["noise_level"]) in band]
        if not rs:
            continue
        steps = {int(r["step"]) for r in rs}
        base = [v for r in rs if (v := number(r["u_baseline"])) is not None]
        blur = [v for r in rs if (v := number(r["u_blur"])) is not None]
        label = f"{low:,} to {high:,}" if high < 10**9 else f"{low:,} on"
        print(
            f"  {label:19}  {len(steps):11d}  {median([float(r['h_blur']) for r in rs]):8.4f}"
            f"  {median(blur):13.3f}  {median(base):17.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tables", type=Path, default=Path("results/tables/h1/pilot"))
    args = parser.parse_args()
    paths = sorted(
        args.tables.glob(f"*-s{args.seed}.csv"),
        key=lambda p: int(p.name.split("-n")[1].split("-")[0]),
    )
    if not paths:
        raise FileNotFoundError(f"no pilot tables under {args.tables}")
    print(
        f"H1 pilot, seed {args.seed}, exploratory."
        " u: unexplained share (0 explains all, 1 nothing)."
    )
    for path in paths:
        read_run(path)


if __name__ == "__main__":
    main()
