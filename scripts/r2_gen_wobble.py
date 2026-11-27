"""How much does sample quality wobble between checkpoints, and what does that do to tau_gen?

D-022 reads tau_gen as the first checkpoint whose sliced Wasserstein distance W
is within delta of its smallest value before copying, held for two more
checkpoints. delta (the spread of the 20 floor distances) measures only the
noise of redrawing samples. This script measures the other noise: how much W
moves between neighbouring checkpoints because the network's weights move.

  wobble    a robust standard deviation of W from one checkpoint to the next,
            over the checkpoints before the tau_mem bracket:
            1.4826 * median |W_{k+1} - W_k| / sqrt(2)
            (the median absolute difference, scaled so that it equals the
            standard deviation for normal noise; derived, standard)

It then re-reads each run four ways, side by side:

  D-022 as agreed     W <= W_min + delta, held for two more checkpoints
  smoothed (proposal) S_k = median of W at checkpoints k-1, k, k+1 (two at the
                      ends); S_k <= S_min + wobble, held for two more, where
                      S_min is the smallest S before the tau_mem bracket
  smoothed, 2x        the same with twice the wobble (how sensitive it is)
  smoothed, no hold   the same, first single pass (how much the hold adds)

Exploratory; reads stored rows only, saves nothing, takes about ten seconds
per run (the floor redraw of `r2_read_times.py`).

    uv run python scripts/r2_gen_wobble.py configs/r2_stage2_n256.yaml \
        configs/r2_stage2_n512.yaml configs/r2_stage2_n1024.yaml --seed 0
"""

import argparse
import math
import statistics
from pathlib import Path

from r2_read_times import bracket, first_held, floor_spread, wilson

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of

MAD_TO_SD = 1.4826  # median absolute deviation to standard deviation, normal noise


def smoothed(values: list[float]) -> list[float]:
    """Centred running median of three (median of two at the ends)."""
    out = []
    for k in range(len(values)):
        window = values[max(0, k - 1) : k + 2]
        out.append(statistics.median(window))
    return out


def first_single(passes: list[bool]) -> int | None:
    return next((i for i, p in enumerate(passes) if p), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    table = list(read_table(args.results, SampleMetricRow))

    for path in args.configs:
        config = load_config(path)
        m = experiment_of(config).samples
        run_id = config.run_id(args.seed)
        rows = sorted(
            (r for r in table if r.run_id == run_id and r.sliced_wasserstein is not None),
            key=lambda r: r.step,
        )
        if not rows:
            raise SystemExit(f"no stored sample_metrics for {run_id}")
        steps = [r.step for r in rows]
        w = [r.sliced_wasserstein for r in rows if r.sliced_wasserstein is not None]

        mem = [
            None
            if r.copy_share is None or r.copy_baseline is None
            else wilson(r.copy_share, m)[0] > wilson(r.copy_baseline, m)[1]
            for r in rows
        ]
        mem_at = first_held(mem)
        last = mem_at - 1 if mem_at is not None else len(rows) - 1
        _, delta = floor_spread(path, args.seed)

        before = w[: last + 1]
        diffs = [abs(b - a) for a, b in zip(before, before[1:], strict=False)]
        wobble = MAD_TO_SD * statistics.median(diffs) / math.sqrt(2)

        s = smoothed(w)
        w_min, s_min = min(before), min(s[: last + 1])
        agreed: list[bool | None] = [v <= w_min + delta for v in w]
        prop: list[bool | None] = [v <= s_min + wobble for v in s]
        twice: list[bool | None] = [v <= s_min + 2 * wobble for v in s]

        print(f"run {run_id}; {len(rows)} checkpoints")
        print(f"  memorisation time (D-014)   {bracket(steps, mem_at)}")
        print(
            f"  wobble {wobble:.4f} against delta {delta:.4f} "
            f"({wobble / delta:.1f} times), from {len(diffs)} differences before copying"
        )
        print(f"  W_min {w_min:.4f}; smoothed S_min {s_min:.4f}")
        readings = [
            ("D-022 as agreed", bracket(steps, first_held(agreed)), agreed),
            ("smoothed (proposal)", bracket(steps, first_held(prop)), prop),
            ("smoothed, 2x wobble", bracket(steps, first_held(twice)), twice),
            ("smoothed, no hold", bracket(steps, first_single([bool(p) for p in prop])), prop),
        ]
        for name, reading, passes in readings:
            print(f"  tau_gen, {name:<22}{reading:<26}[{sum(p is True for p in passes)} pass]")
        print()


if __name__ == "__main__":
    main()
