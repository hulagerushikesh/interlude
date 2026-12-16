"""Read H1 family 4 beside the pilot (H1_PLAN.md, section 4). Exploratory; decides nothing.

Joins each run's family-4 table (`h1_family4.py`) with its pilot table
(`h1_pilot.py`) on step, noise level and evaluation set, and prints:

  by set     over all checkpoints and noise levels: median unexplained share of
             the baseline, the blur family and the best K, and the share of rows
             where the best K leaves less unexplained than the baseline
  by time    on noised fresh points, at the noise levels where the median
             copying-versus-true gap is at least a tenth of its largest (the
             same stand-in for the undefined informative band as
             `h1_read_pilot.py`), in blocks of training steps: medians of the
             three, and the most common best K
  by K       on the same points, steps 3,000 to 100,000 (the window, roughly):
             the median unexplained share at each K, the order B6 saw being
             one Gaussian, then a few components, then copying (K = n)

Prints only; saves nothing.

    uv run python scripts/h1_read_family4.py --seed 0
"""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

STEP_BLOCKS = [(0, 3_000), (3_000, 10_000), (10_000, 30_000), (30_000, 100_000), (100_000, 10**9)]
WINDOW = (3_000, 100_000)
GAP_SHARE = 0.1


def number(value: str) -> float | None:
    return None if value in ("", "None") else float(value)


def median(values: list[float | None]) -> float:
    kept = [v for v in values if v is not None]
    return statistics.median(kept) if kept else float("nan")


def key(row: dict[str, str]) -> tuple[int, str, str]:
    return int(row["step"]), row["noise_level"], row["eval_set"]


def read_run(family4: Path, pilot: Path) -> None:
    with family4.open() as handle:
        rows = list(csv.DictReader(handle))
    with pilot.open() as handle:
        base = {key(r): r for r in csv.DictReader(handle)}
    sizes = [c[3:] for c in rows[0] if c.startswith("u_k")]
    print(f"\n{rows[0]['run_id']}  n = {rows[0]['n']}  ({len(rows)} rows)")

    print("  set     u_baseline  u_blur  u_best_K  best K better")
    for name in ("train", "fresh", "path"):
        mine = [r for r in rows if r["eval_set"] == name]
        pairs = [
            (b, u)
            for r in mine
            if (b := number(base[key(r)]["u_baseline"])) is not None
            and (u := number(r["u_best"])) is not None
        ]
        better = sum(u < b for b, u in pairs) / len(pairs) if pairs else float("nan")
        print(
            f"  {name:6}  {median([number(base[key(r)]['u_baseline']) for r in mine]):10.3f}"
            f"  {median([number(base[key(r)]['u_blur']) for r in mine]):6.3f}"
            f"  {median([number(r['u_best']) for r in mine]):8.3f}  {better:13.0%}"
        )

    fresh = [r for r in rows if r["eval_set"] == "fresh"]
    gaps: dict[str, list[float]] = defaultdict(list)
    for r in fresh:
        gaps[r["noise_level"]].append(float(base[key(r)]["gap"]))
    gap = {t: statistics.median(g) for t, g in gaps.items()}
    band = {t for t, g in gap.items() if g >= GAP_SHARE * max(gap.values())}
    inside = [r for r in fresh if r["noise_level"] in band]

    print(f"  fresh points, {len(band)} noise levels with gap at least {GAP_SHARE:.0%} of largest")
    print("  steps              checkpoints  u_baseline  u_blur  u_best_K  most common best K")
    for low, high in STEP_BLOCKS:
        rs = [r for r in inside if low <= int(r["step"]) < high]
        if not rs:
            continue
        common, count = Counter(r["k_best"] for r in rs).most_common(1)[0]
        label = f"{low:,} to {high:,}" if high < 10**9 else f"{low:,} on"
        print(
            f"  {label:19}  {len({r['step'] for r in rs}):11d}"
            f"  {median([number(base[key(r)]['u_baseline']) for r in rs]):10.3f}"
            f"  {median([number(base[key(r)]['u_blur']) for r in rs]):6.3f}"
            f"  {median([number(r['u_best']) for r in rs]):8.3f}"
            f"  K = {common} ({count} of {len(rs)})"
        )

    window = [r for r in inside if WINDOW[0] <= int(r["step"]) < WINDOW[1]]
    print(f"  same points, steps {WINDOW[0]:,} to {WINDOW[1]:,}: median u at each K")
    print(
        "  "
        + "  ".join(f"K={k}: {median([number(r[f'u_k{k}']) for r in window]):.3f}" for k in sizes)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--family4", type=Path, default=Path("results/tables/h1/family4"))
    parser.add_argument("--pilot", type=Path, default=Path("results/tables/h1/pilot"))
    args = parser.parse_args()
    paths = sorted(
        args.family4.glob(f"*-s{args.seed}.csv"),
        key=lambda p: int(p.name.split("-n")[1].split("-")[0]),
    )
    if not paths:
        raise FileNotFoundError(f"no family-4 tables under {args.family4}")
    print(f"H1 family 4 beside the pilot, seed {args.seed}, exploratory. u: unexplained share.")
    for path in paths:
        read_run(path, args.pilot / path.name)


if __name__ == "__main__":
    main()
