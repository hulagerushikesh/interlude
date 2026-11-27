"""Read the checkpoint-wobble diagnostic: how large is it, and is it independent?

Reads the stored `sample_metrics` rows of `configs/r2_wobble_n512.yaml` (a
checkpoint every 1,000 steps from 1,000 to 40,000; `TIMESCALES.md`,
"Checkpoint wobble"). Fixed before the run was read:

  window     checkpoints from 4,000 steps on, past the fast early drop
  trend      least-squares quadratic in log(step) through W over the window
  leftovers  r_k = W_k - trend_k
  wobble     standard deviation of the leftovers (and the robust one used by
             `r2_gen_wobble.py`: 1.4826 * median |r_{k+1} - r_k| / sqrt(2))
  lag-j      autocorrelation of the leftovers at lags 1, 2, 3; for independent
             leftovers it lies within +/- 1.96 / sqrt(N) about 95% of the time
             (standard white-noise band)
  blocks     standard deviation of the means of non-overlapping blocks of five
             leftovers, against wobble / sqrt(5), what independence predicts

"Close to independent" means the lag-1 autocorrelation lies inside the band
and the block standard deviation is within a factor 1.5 of wobble / sqrt(5).
Also checks that copying has not started (D-014) inside the window.

Exploratory; reads stored rows only, saves nothing, takes a few seconds.

    uv run python scripts/r2_wobble_check.py configs/r2_wobble_n512.yaml --seed 0
"""

import argparse
import math
import statistics
from pathlib import Path

import numpy as np
from r2_read_times import bracket, first_held, floor_spread, wilson

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of

WINDOW_START = 4000
BLOCK = 5
MAD_TO_SD = 1.4826


def autocorrelation(r: np.ndarray, lag: int) -> float:
    """Sample autocorrelation at `lag`: sum r_k r_{k+lag} / sum r_k^2 (r centred)."""
    c = r - r.mean()
    return float((c[:-lag] * c[lag:]).sum() / (c * c).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = load_config(args.config)
    m = experiment_of(config).samples
    run_id = config.run_id(args.seed)
    rows = sorted(
        (r for r in read_table(args.results, SampleMetricRow) if r.run_id == run_id),
        key=lambda r: r.step,
    )
    if not rows:
        raise SystemExit(f"no stored sample_metrics for {run_id}")
    steps = [r.step for r in rows]
    mem = [
        None
        if r.copy_share is None or r.copy_baseline is None
        else wilson(r.copy_share, m)[0] > wilson(r.copy_baseline, m)[1]
        for r in rows
    ]
    _, delta = floor_spread(args.config, args.seed)

    window = [
        (r.step, r.sliced_wasserstein)
        for r in rows
        if r.step >= WINDOW_START and r.sliced_wasserstein is not None
    ]
    x = np.log(np.array([s for s, _ in window], dtype=float))
    w = np.array([v for _, v in window], dtype=float)
    trend = np.polyval(np.polyfit(x, w, 2), x)
    r = w - trend
    n = len(r)
    sd = float(r.std(ddof=3))  # three fitted coefficients
    robust = MAD_TO_SD * statistics.median(np.abs(np.diff(r)).tolist()) / math.sqrt(2)
    band = 1.96 / math.sqrt(n)
    lags = {j: autocorrelation(r, j) for j in (1, 2, 3)}
    blocks = [r[i : i + BLOCK].mean() for i in range(0, n - BLOCK + 1, BLOCK)]
    block_sd = float(np.std(blocks, ddof=1))
    expected = sd / math.sqrt(BLOCK)

    print(f"run {run_id}; {len(rows)} checkpoints, window from {WINDOW_START:,}: {n}")
    print(f"memorisation time (D-014): {bracket(steps, first_held(mem))}")
    print(f"W over the window: {w.min():.4f} to {w.max():.4f}")
    print(f"trend: {trend[0]:.4f} at the start, {trend[-1]:.4f} at the end")
    print(f"wobble: sd {sd:.4f}, robust {robust:.4f}; delta {delta:.4f} ({sd / delta:.1f} times)")
    for j, a in lags.items():
        print(f"lag-{j} autocorrelation {a:+.3f}  (independence band +/- {band:.3f})")
    print(
        f"blocks of {BLOCK}: sd of means {block_sd:.4f} over {len(blocks)} blocks; "
        f"independence predicts {expected:.4f} (ratio {block_sd / expected:.2f})"
    )
    close = abs(lags[1]) <= band and 1 / 1.5 <= block_sd / expected <= 1.5
    print(f"close to independent (rule fixed in advance): {'yes' if close else 'no'}")


if __name__ == "__main__":
    main()
