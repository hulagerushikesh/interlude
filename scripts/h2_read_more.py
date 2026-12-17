"""H2: read a stored run joined to its continuation (H2_PLAN.md, sections 4 and 7).

Exploratory. Written while the first continuation was running and before any of
its results were read. One curve per seed: the stored run's checkpoints, then
the continued run's. Definitions (C, tol, S, saturation, dip, floor) are those
of `h2_read_stored.py`; S comes from the five stored seeds and does not change.

  dip        the rule of h2_read_stored.py on the joined curve
  late dip   the same rule using only the grid centres from 20,126 on, so that
             the early wobble seen in step 1 cannot answer for it
  P2b        settled: the mean C of the last two centres is within tol of the
             copying floor. It is a test of P2b only if copying has saturated
             (copy share at least 0.9); otherwise it is shown and not judged
  beside     at every grid centre: C, copy share, mean distance from a sample
             to its nearest training point, and rho on fresh points in the band

Reads stored rows only, saves nothing, prints only.

    uv run python scripts/h2_read_more.py configs/h2_more_n256.yaml --seeds 0
"""

import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from h2_read_stored import CELLS, GRID_FROM, RESULTS, Curve, peaks, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id


def late(curve: Curve) -> Curve:
    keep = [i for i, c in enumerate(curve.centres) if c >= GRID_FROM]
    return replace(
        curve,
        centres=[curve.centres[i] for i in keep],
        quality=[curve.quality[i] for i in keep],
        copies=[curve.copies[i] for i in keep],
    )


def report(title: str, c: Curve, spread: float) -> None:
    every = peaks(c)
    dips = [p for p in every if p.rise > spread and p.fall > c.tol]
    best = max(dips or every, key=lambda p: p.rise)
    print(
        f"  {title}: {'DIP' if dips else 'no dip'}; low {c.quality[best.low]:.3f} at"
        f" {c.centres[best.low]:,}, peak {c.quality[best.top]:.3f} at {c.centres[best.top]:,};"
        f" rise {best.rise:.3f} (S {spread:.3f}), fall {best.fall:.3f} (tol {c.tol:.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path, help="the continued run's config")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    if config.source is None or config.source.kind != "continue":
        raise SystemExit("this config does not continue a stored run")
    parent = config.source.config
    stored = load_config(parent)
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)

    def curve(seed: int, ids: set[str]) -> Curve:
        return read_curve(
            parent,
            seed,
            [r for r in samples if r.run_id in ids],
            [r for r in errors if r.run_id in ids],
        )

    stored_seeds = next((s for name, s in CELLS if Path(name) == parent), None)
    if stored_seeds is None:
        raise SystemExit(f"{parent} is not one of the cells of h2_read_stored.py")
    five = [curve(s, {stored.run_id(s)}).quality for s in stored_seeds]
    spread = statistics.median(max(v) - min(v) for v in zip(*five, strict=True))

    print(f"H2, {args.config.stem} joined to {parent.stem}. Exploratory.")
    for seed in args.seeds:
        ids = {source_run_id(config, seed), config.run_id(seed)}
        mine = {r.step: r for r in samples if r.run_id in ids}
        absent = [s for s in config.experiment.checkpoint_steps if s not in mine]
        if absent:
            raise SystemExit(f"seed {seed}: the continued run is not finished, missing {absent}")
        c = curve(seed, ids)
        print(f"\nseed {seed}: copying floor {c.floor:.3f}, perfect samples up to {c.sw_floor:.3f}")
        report("whole curve", c, spread)
        report("late dip   ", late(c), spread)
        at = c.saturated
        end = statistics.fmean(c.quality[-2:])
        print(
            f"  saturates: {f'{c.centres[at]:,}' if at is not None else 'never'};"
            f" last two centres: C {end:.3f}, {end - c.floor:+.3f} from the copying floor"
        )
        if at is None:
            print("  P2b: not testable, copying has not saturated")
        else:
            print(f"  P2b: {'settled at' if abs(end - c.floor) <= c.tol else 'not at'} the floor")
        print("      centre        C  copy share  to train   rho")
        for centre, quality, copies in zip(c.centres, c.quality, c.copies, strict=True):
            if centre >= GRID_FROM:
                print(
                    f"  {centre:10,}  {quality:7.3f}  {copies:10.3f}"
                    f"  {mine[centre].dist_to_train:8.3f}  {c.rho[centre]:4.2f}"
                )


if __name__ == "__main__":
    main()
