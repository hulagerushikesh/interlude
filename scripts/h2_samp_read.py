"""H2 sampler check: read one resampled cell by the frozen rules of h2_confirm_read.py.

Why this exists (D-031): the frozen reader takes rho from score errors stored under
the run's own id. A resampled run stores none, because rho belongs to the trained
model, which it shares with its source run. So the frozen reader stopped on the P2c
line. This script is the frozen reader's `main` with one change: score errors
(and only score errors) come from the source run as well. Samples, S, tol, the
copying floor, P2a, P2b and the verdict use the frozen functions unchanged.

For a config without a resample source it prints exactly what the frozen reader
prints; that is checked against the stored cell A and cell B reads.

After the verdict it adds one report-only section (H2_SAMPLER_PLAN.md section 4):
at each grid centre, C from the stochastic sampler minus C from the source run's
ODE sampler. Per seed: mean of |difference| over the centres, and how many centres
exceed S. A seed "differs" when that mean exceeds S. This decides nothing about
P2a or P2b.

    uv run python scripts/h2_samp_read.py configs/h2_samp_d16_n192.yaml --seeds 20 21 22 23 24
"""

import argparse
import statistics
from pathlib import Path

from h2_confirm_read import NEEDED, SEEDS, Run, excess, find_dip, on_grid, onset
from h2_read_stored import RESULTS, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != SEEDS:
        raise SystemExit(f"a cell is read once, with all {SEEDS} seeds together")

    config = load_config(args.config)
    joined = config.source is not None and config.source.kind == "continue"
    resampled = config.source is not None and config.source.kind == "resample"
    shape = config.source.config if config.source is not None else args.config
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)

    runs: list[Run] = []
    ode: list[list[float]] = []
    for seed in args.seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        # The one change from the frozen reader: rho is the trained model's, so a
        # resampled run takes its score errors from the source run.
        error_ids = ids | ({source_run_id(config, seed)} if resampled else set())
        rows = {r.step: r for r in samples if r.run_id in ids}
        absent = [s for s in config.experiment.checkpoint_steps if s not in rows]
        if absent:
            raise SystemExit(f"seed {seed}: not finished, {len(absent)} checkpoints missing")
        seed_errors = [r for r in errors if r.run_id in error_ids]
        whole = read_curve(shape, seed, list(rows.values()), seed_errors)
        runs.append(Run(on_grid(whole), rows, whole.rho))
        if resampled:
            parent = source_run_id(config, seed)
            parent_rows = [r for r in samples if r.run_id == parent]
            ode.append(on_grid(read_curve(shape, seed, parent_rows, seed_errors)).quality)
    if len({tuple(r.curve.centres) for r in runs}) != 1:
        raise ValueError("seeds have different centres")

    columns = zip(*(r.curve.quality for r in runs), strict=True)
    spread = statistics.median(max(v) - min(v) for v in columns)
    d, n = config.data.mixture.dimension, config.data.n
    print(f"H2, {args.config.stem}: d {d}, n {n}, {config.run_kind}. S = {spread:.4f}")
    dipped = settled = 0
    for run in runs:
        c = run.curve
        dip, peak = find_dip(c, spread)
        low, top = c.centres[peak.low], c.centres[peak.top]
        dipped += dip
        end = statistics.fmean(c.quality[-2:])
        at = c.saturated
        copied = at is not None and abs(end - c.floor) <= c.tol and end - c.sw_floor > c.tol
        settled += copied
        print(f"\nseed {c.seed}: P2a {'yes' if dip else 'no'}, P2b {'yes' if copied else 'no'}")
        print(
            f"  low {c.quality[peak.low]:.3f} at {low:,}, peak {c.quality[peak.top]:.3f} at"
            f" {top:,}; rise {peak.rise:.3f}, fall {peak.fall:.3f}, tol {c.tol:.3f}"
        )
        print(
            f"  saturates {f'at {c.centres[at]:,}' if at is not None else 'never'}, copy share"
            f" {c.copies[-1]:.3f} at {c.centres[-1]:,}; end {end:.3f}, {end - c.floor:+.3f} from"
            f" the copying floor, {end - c.sw_floor:+.3f} from perfect"
        )
        first = onset(run, low, top, spread)
        for name, step in (("onset", first), ("peak", top)):
            if step is None:
                print(f"  P2c {name}: none")
                continue
            print(
                f"  P2c {name} {step:,}: rho {run.rho[step]:.2f}, copies above chance"
                f" {excess(run.rows[step])}, distance to training set"
                f" {run.rows[step].dist_to_train:.3f}"
            )
    for name, count in (("P2a", dipped), ("P2b", settled)):
        verdict = "holds" if count >= NEEDED else "does not hold"
        print(f"\n{name}: {count} of {len(runs)} runs; {verdict} in this cell", end="")
    print()

    if not resampled:
        return
    print("\nReport only: stochastic C minus ODE C at the grid centres")
    differ = 0
    for run, base in zip(runs, ode, strict=True):
        gaps = [s - o for s, o in zip(run.curve.quality, base, strict=True)]
        mean_abs = statistics.fmean(abs(g) for g in gaps)
        over = sum(abs(g) > spread for g in gaps)
        differ += mean_abs > spread
        print(
            f"  seed {run.curve.seed}: mean |diff| {mean_abs:.4f}, mean diff"
            f" {statistics.fmean(gaps):+.4f}, largest |diff| {max(abs(g) for g in gaps):.4f},"
            f" {over} of {len(gaps)} centres beyond S"
        )
    print(f"  seeds whose mean |diff| exceeds S: {differ} of {len(runs)}")


if __name__ == "__main__":
    main()
