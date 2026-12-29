"""H2 denser width test: read P2a on the plan's denser centres (H2_DENSE_PLAN.md, section 4).

Written before any run of the test and frozen once its first run starts. Everything but the
list of centres is the frozen `h2_confirm_read.py`: C, tol, the peak search and the copy-share
cut-off come from `h2_read_stored.py`, and the dip rule is the same.

  centres  10,000 to 60,000 every 5,000, then 66,872, 90,286 and 121,898. Each centre's five
           checkpoints, 1,000 apart, belong to no other centre, so no two centres share data
  C        mean W over the five checkpoints of a centre
  tol      the D-023 formula of `h2_read_stored.py` over the whole run, as the frozen reader
  S        at each centre, largest minus smallest C over the five seeds; median over centres
  P2a, run a centre p, not after copying saturates (copy share 0.9), with
             rise = C_p - (smallest C before p) > S   and
             fall = C_p - (smallest C after p)  > the larger of S and tol
  cell     P2a holds if at least 4 of 5 runs meet it

P2b is not read: the runs stop at 123,898, before copying saturates (F-016 puts it near
222,201), and F-017 already found P2b in 5 of 5 at this width.

    uv run python scripts/h2_dense_read.py --self-check
    uv run python scripts/h2_dense_read.py configs/h2_dense_w256_d16_n192.yaml \
        --seeds 40 41 42 43 44

The self-check reads cell F (seeds 30 to 34, already read and reported in F-017) on cell F's
own grid through this script's code and requires exactly the frozen reader's S, rise, fall,
tol and P2a for every seed. It does not use the denser centres, so it shows nothing about them.
"""

import argparse
import statistics
from dataclasses import replace
from pathlib import Path

from h2_confirm_read import find_dip
from h2_read_stored import RESULTS, Curve, members, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

DENSE_CENTRES = [*range(10000, 60001, 5000), 66872, 90286, 121898]
NEEDED = 4
SEEDS = 5

# Cell F, as read by the frozen reader into results/tables/h2/wide_w256_d16_n192_seeds30-34.txt.
CHECK_CONFIG = Path("configs/h2_wide_w256_d16_n192_s30_more.yaml")
CHECK_CENTRES = [20126, 27172, 36686, 49530, 66872, 90286, 121898, 164578, 222201, 300000]
CHECK_S = 0.0353
CHECK_LINES = {
    30: (True, 0.036, 0.086, 0.050),
    31: (True, 0.053, 0.086, 0.030),
    32: (False, 0.007, 0.013, 0.038),
    33: (True, 0.050, 0.088, 0.043),
    34: (False, 0.012, 0.019, 0.060),
}


def on_centres(curve: Curve, rows: dict[int, SampleMetricRow], centres: list[int]) -> Curve:
    """The run's curve on a fixed list of centres; every centre needs all five checkpoints.

    tol is kept from `read_curve` (the whole run), exactly as the frozen reader keeps it."""
    w = {s: r.sliced_wasserstein for s, r in rows.items() if r.sliced_wasserstein is not None}
    missing = [c for c in centres if any(s not in w for s in members(c))]
    if missing:
        raise SystemExit(f"seed {curve.seed}: no five checkpoints around {missing}")
    copies = [rows[c].copy_share for c in centres]
    if any(v is None for v in copies):
        raise SystemExit(f"seed {curve.seed}: copy share missing at a centre")
    return replace(
        curve,
        centres=list(centres),
        quality=[statistics.fmean(w[s] for s in members(c)) for c in centres],
        copies=[v for v in copies if v is not None],
    )


def read_cell(config_path: Path, seeds: list[int], centres: list[int]) -> tuple[float, list]:
    config = load_config(config_path)
    joined = config.source is not None and config.source.kind == "continue"
    shape = config.source.config if config.source is not None else config_path
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    curves = []
    for seed in seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        rows = {r.step: r for r in samples if r.run_id in ids}
        absent = [s for s in config.experiment.checkpoint_steps if s not in rows]
        if absent:
            raise SystemExit(f"seed {seed}: not finished, {len(absent)} checkpoints missing")
        whole = read_curve(shape, seed, list(rows.values()), [r for r in errors if r.run_id in ids])
        curves.append(on_centres(whole, rows, centres))
    columns = zip(*(c.quality for c in curves), strict=True)
    spread = statistics.median(max(v) - min(v) for v in columns)
    return spread, [(c, *find_dip(c, spread)) for c in curves]


def self_check() -> None:
    spread, results = read_cell(CHECK_CONFIG, list(CHECK_LINES), CHECK_CENTRES)
    if round(spread, 4) != CHECK_S:
        raise SystemExit(f"self-check FAILED: S {spread:.4f}, frozen reader {CHECK_S}")
    for curve, dip, peak in results:
        got = (dip, round(peak.rise, 3), round(peak.fall, 3), round(curve.tol, 3))
        if got != CHECK_LINES[curve.seed]:
            raise SystemExit(f"self-check FAILED: seed {curve.seed} {got}")
    print("self-check passed: cell F on its own grid matches the frozen reader for all 5 seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.config is None or args.seeds is None or len(set(args.seeds)) != SEEDS:
        raise SystemExit(f"a cell is read once, with its config and all {SEEDS} seeds together")
    config = load_config(args.config)
    spread, results = read_cell(args.config, args.seeds, DENSE_CENTRES)
    d, n = config.data.mixture.dimension, config.data.n
    print(f"H2 dense, {args.config.stem}: d {d}, n {n}, {config.run_kind}. S = {spread:.4f}")
    dipped = 0
    for curve, dip, peak in results:
        dipped += dip
        at = curve.saturated
        print(f"\nseed {curve.seed}: P2a {'yes' if dip else 'no'}")
        print(
            f"  low {curve.quality[peak.low]:.3f} at {curve.centres[peak.low]:,}, peak"
            f" {curve.quality[peak.top]:.3f} at {curve.centres[peak.top]:,}; rise {peak.rise:.3f},"
            f" fall {peak.fall:.3f}, tol {curve.tol:.3f}"
        )
        print(
            f"  copy share {curve.copies[-1]:.3f} at {curve.centres[-1]:,};"
            f" saturates {f'at {curve.centres[at]:,}' if at is not None else 'not by the end'}"
        )
    verdict = "holds" if dipped >= NEEDED else "does not hold"
    print(f"\nP2a: {dipped} of {len(results)} runs; {verdict} on the denser centres")


if __name__ == "__main__":
    main()
