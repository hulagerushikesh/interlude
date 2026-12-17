"""H2 confirmation: read one cell by the rules of H2_CONFIRM_PLAN.md, section 5.

Frozen once the first confirmation run starts. C, tol, rho, the copying floor and
the peak search are those of `h2_read_stored.py`. Only grid centres from 20,126
on are used, so the early wobble cannot count as a dip.

  S          at each centre, largest minus smallest C over the cell's five seeds;
             the median of that over the centres
  P2a, run   a centre p, not after copying saturates (copy share 0.9), with
             rise = C_p - (smallest C before p) > S   and
             fall = C_p - (smallest C after p)  > the larger of S and tol
  P2b, run   copying has saturated, and the mean C of the last two centres (end) is
             within tol of the copying floor, and end is more than tol above the
             level perfect samples reach
  cell       P2a holds if at least 4 of 5 runs meet it; P2b the same
  P2c        shown, not judged: at the first five-checkpoint mean, 1,000 apart,
             that exceeds the earlier minimum by S, and at the peak: rho and the
             copy share minus its chance level

Reads stored rows only, saves nothing, prints only. A config that continues a
stored run is joined to it, which is how the exploratory cells are re-read:

    uv run python scripts/h2_confirm_read.py configs/h2_more_d16_n192.yaml --seeds 10 11 12 13 14
    uv run python scripts/h2_confirm_read.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from h2_read_more import late
from h2_read_stored import RESULTS, Curve, Peak, members, peaks, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

NEEDED = 4
SEEDS = 5


@dataclass
class Run:
    curve: Curve  # grid centres only
    rows: dict[int, SampleMetricRow]
    rho: dict[int, float]


def on_grid(curve: Curve) -> Curve:
    """Centres from 20,126 on, without the every-1,000 ones added for P2c."""
    kept = late(curve)
    keep = [i for i, c in enumerate(kept.centres) if c % 1000 != 0 or c == 300000]
    kept.centres = [kept.centres[i] for i in keep]
    kept.quality = [kept.quality[i] for i in keep]
    kept.copies = [kept.copies[i] for i in keep]
    return kept


def find_dip(curve: Curve, spread: float) -> tuple[bool, Peak]:
    every = peaks(curve)
    dips = [p for p in every if p.rise > spread and p.fall > max(spread, curve.tol)]
    return bool(dips), max(dips or every, key=lambda p: p.rise)


def onset(run: Run, low: int, top: int, spread: float) -> int | None:
    """First step in (low, top] whose five-checkpoint mean is S above the minimum at low."""
    w = {s: r.sliced_wasserstein for s, r in run.rows.items()}

    def mean(c: int) -> float | None:
        values = [w.get(s) for s in members(c)]
        found = [v for v in values if v is not None]
        return statistics.fmean(found) if len(found) == len(values) else None

    start = mean(low)
    if start is None:
        raise ValueError(f"no group of five around {low}")
    for c in sorted(s for s in w if low < s <= top):
        value = mean(c)
        if value is not None and value - start > spread:
            return c
    return None


def excess(row: SampleMetricRow) -> str:
    if row.copy_share is None or row.copy_baseline is None:
        return "unknown"
    return f"{row.copy_share - row.copy_baseline:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != SEEDS:
        raise SystemExit(f"a cell is read once, with all {SEEDS} seeds together")

    config = load_config(args.config)
    joined = config.source is not None and config.source.kind == "continue"
    shape = config.source.config if config.source is not None else args.config
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)

    runs: list[Run] = []
    for seed in args.seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        rows = {r.step: r for r in samples if r.run_id in ids}
        absent = [s for s in config.experiment.checkpoint_steps if s not in rows]
        if absent:
            raise SystemExit(f"seed {seed}: not finished, {len(absent)} checkpoints missing")
        whole = read_curve(shape, seed, list(rows.values()), [r for r in errors if r.run_id in ids])
        runs.append(Run(on_grid(whole), rows, whole.rho))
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


if __name__ == "__main__":
    main()
