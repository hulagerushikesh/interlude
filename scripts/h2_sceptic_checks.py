"""Sceptic checks on an H2 confirmation cell (F-004, F-005). Decides nothing.

Reads stored rows only, saves nothing, prints only. Uses the frozen definitions of
`h2_confirm_read.py` and `h2_read_stored.py` and asks how much the verdicts lean
on two choices in them:

  S before saturation   the seed spread S, but only over centres up to the first
                        centre where any seed's copy share reaches 0.9, because
                        after that the seeds agree closely and pull S down
  tol from grid only    the D-023 wobble from the grid centres from 20,126 on,
                        without the early centres (3,000 to 13,000), where W is
                        still changing fast
  P2a, P2b again        the plan's rules with both of those swapped in
  low vs floor          the best C before the peak, against the copying floor
                        and the perfect-sample level
  fall vs copying       the share of the fall (peak to the mean of the last two
                        centres) already done at the first centre whose copy
                        share is at least 0.5, and at least 0.8

    uv run python scripts/h2_sceptic_checks.py configs/h2_conf_d16_n192.yaml
    uv run python scripts/h2_sceptic_checks.py configs/h2_conf_d24_n160.yaml
"""

import argparse
import statistics
from pathlib import Path

from h2_confirm_read import find_dip, on_grid
from h2_read_stored import RESULTS, Curve, noise_tolerance, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table

SEEDS = range(20, 25)


def done_at(curve: Curve, top: int, share: float) -> str:
    """Share of the fall from the peak already done at the first centre with copy share >= share."""
    q = curve.quality
    end = statistics.fmean(q[-2:])
    i = next((i for i, v in enumerate(curve.copies) if v >= share), None)
    if i is None:
        return "never"
    if i < top:
        return f"before the peak ({curve.centres[i]:,})"
    return f"{(q[top] - q[i]) / (q[top] - end):.2f} at {curve.centres[i]:,}"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)

    wholes: list[Curve] = []
    grids: list[Curve] = []
    ws: list[dict[int, float]] = []
    for seed in SEEDS:
        rid = config.run_id(seed)
        rows = [r for r in samples if r.run_id == rid]
        whole = read_curve(args.config, seed, rows, [r for r in errors if r.run_id == rid])
        wholes.append(whole)
        grids.append(on_grid(whole))
        ws.append({r.step: r.sliced_wasserstein for r in rows if r.sliced_wasserstein is not None})

    spreads = [max(v) - min(v) for v in zip(*(g.quality for g in grids), strict=True)]
    first = min(g.saturated for g in grids if g.saturated is not None)
    s_all = statistics.median(spreads)
    s_pre = statistics.median(spreads[: first + 1])
    print(f"{args.config.stem}: S {s_all:.4f}; S before saturation {s_pre:.4f}")

    for whole, g, w in zip(wholes, grids, ws, strict=True):
        tol_grid = noise_tolerance(g.centres, w)
        end = statistics.fmean(g.quality[-2:])
        strict = Curve(**{**vars(g), "tol": tol_grid})
        dip, peak = find_dip(strict, max(s_all, s_pre))
        settled = (
            g.saturated is not None
            and abs(end - g.floor) <= tol_grid
            and end - g.sw_floor > tol_grid
        )
        low = g.quality[peak.low]
        print(
            f"\nseed {g.seed}: tol used {whole.tol:.3f}, from grid only {tol_grid:.3f};"
            f" with the larger S and grid-only tol: P2a {'yes' if dip else 'no'}"
            f" (rise {peak.rise:.3f}, fall {peak.fall:.3f}), P2b {'yes' if settled else 'no'}"
            f" (end {end - g.floor:+.3f} from floor, {end - g.sw_floor:+.3f} from perfect)"
        )
        print(
            f"  best C before the peak {low:.3f}: {low - g.floor:+.3f} from the copying floor"
            f" {g.floor:.3f}, {low - g.sw_floor:+.3f} from perfect {g.sw_floor:.3f}"
        )
        print(
            f"  fall done when copy share first reaches 0.5: {done_at(g, peak.top, 0.5)};"
            f" 0.8: {done_at(g, peak.top, 0.8)}"
        )


if __name__ == "__main__":
    main()
