"""Read the generalisation and memorisation times of one R2 run by the agreed rules.

Reads the stored `sample_metrics` rows of the run named by the config and seed,
and applies the rules in `docs/research/TIMESCALES.md` exactly:

  tau_mem  (D-014) first checkpoint where the lower end of the 95% Wilson
           interval of the copy share lies above the upper end of the
           baseline's interval, still true at the next two checkpoints
  tau_gen  (D-022) first checkpoint where the sliced Wasserstein distance W is
           at or below W_min + delta, still true at the next two checkpoints.
           W_min is the smallest W up to the start of the tau_mem bracket (all
           checkpoints if there is none); delta is the largest minus the
           smallest of the 20 floor distances drawn for F

Each is printed as a bracket (previous checkpoint, this checkpoint], or as
"later than" the last checkpoint. A checkpoint missing a value (D-017) breaks a
run of passes; a rule needs three stored passes in a row. Reported beside them,
not deciding Gate G1: D-014's old absolute reading (W <= F), the step of the
smallest W, the 10%-of-the-way step, and the step of the smallest KL estimate.

Saves nothing; prints only. Redraws the run's fixed sets to get the 20 floor
distances, which takes about ten seconds.

    uv run python scripts/r2_read_times.py configs/r2_pilot_n128.yaml --seed 0
"""

import argparse
import math
from pathlib import Path

from interlude.config import load_config
from interlude.data.mixtures import mixture_from_config
from interlude.measure.samples import random_directions, sliced_wasserstein
from interlude.seeding import generator_for
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of

Z95 = 1.959963984540054  # two-sided 95% normal quantile
GUARD = 2  # "still true at the next two checkpoints" (D-014)


def wilson(share: float, m: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion `share` out of `m` trials."""
    z2 = Z95 * Z95
    centre = (share + z2 / (2 * m)) / (1 + z2 / m)
    half = Z95 * math.sqrt(share * (1 - share) / m + z2 / (4 * m * m)) / (1 + z2 / m)
    return max(0.0, centre - half), min(1.0, centre + half)


def first_held(passes: list[bool | None]) -> int | None:
    """Index of the first pass held for GUARD more checkpoints, or None."""
    for i in range(len(passes) - GUARD):
        if all(passes[i + j] is True for j in range(GUARD + 1)):
            return i
    return None


def bracket(steps: list[int], index: int | None) -> str:
    if index is None:
        return f"later than {steps[-1]:,}"
    before = f"{steps[index - 1]:,}" if index > 0 else "0"
    return f"({before}, {steps[index]:,}]"


def floor_spread(config_path: Path, seed: int) -> tuple[float, float]:
    """(F, delta): the largest of the 20 floor distances and their max minus min.

    The same streams as `build_fixtures` in train/run.py, so F matches the stored
    `sw_floor`.
    """
    config = load_config(config_path)
    experiment = experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    m, d = experiment.samples, mixture.dimension
    directions = random_directions(
        experiment.measure.sw_directions, d, generator_for(seed, "sw-directions")
    )
    reference, _ = mixture.sample(m, generator_for(seed, "sw-reference"))
    floors = [
        sliced_wasserstein(
            mixture.sample(m, generator_for(seed, f"sw-floor:{j}"))[0], reference, directions
        )
        for j in range(experiment.measure.sw_floor_sets)
    ]
    return max(floors), max(floors) - min(floors)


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

    mem: list[bool | None] = []
    for r in rows:
        if r.copy_share is None or r.copy_baseline is None:
            mem.append(None)
            continue
        mem.append(wilson(r.copy_share, m)[0] > wilson(r.copy_baseline, m)[1])
    mem_at = first_held(mem)

    floor, delta = floor_spread(args.config, args.seed)
    stored_floor = next(r.sw_floor for r in rows if r.sw_floor is not None)
    if not math.isclose(floor, stored_floor, rel_tol=1e-9):
        raise SystemExit(f"redrawn floor {floor} differs from stored {stored_floor}")

    # W_min over the checkpoints up to the start of the tau_mem bracket (D-022).
    last = mem_at - 1 if mem_at is not None else len(rows) - 1
    before = [r.sliced_wasserstein for r in rows[: last + 1] if r.sliced_wasserstein is not None]
    if not before:
        raise SystemExit("no sliced Wasserstein value before copying starts")
    w_min = min(before)
    gen: list[bool | None] = [
        None if r.sliced_wasserstein is None else r.sliced_wasserstein <= w_min + delta
        for r in rows
    ]
    old: list[bool | None] = [
        None if r.sliced_wasserstein is None else r.sliced_wasserstein <= floor for r in rows
    ]

    print(f"run {run_id}; {len(rows)} checkpoints, M = {m:,} samples each")
    print(f"memorisation time (D-014):   {bracket(steps, mem_at)}")
    print(f"generalisation time (D-022): {bracket(steps, first_held(gen))}")
    print(
        f"  W_min {w_min:.4f} (before copying), delta {delta:.4f}; "
        f"checkpoints within W_min + delta: {sum(p is True for p in gen)} of {len(gen)}"
    )

    print("reported beside them, not used for Gate G1:")
    print(
        f"  old D-014 reading (W <= F = {floor:.4f}): {bracket(steps, first_held(old))}; "
        f"{sum(p is True for p in old)} of {len(old)} at or below F"
    )
    sw = [(r.step, r.sliced_wasserstein) for r in rows if r.sliced_wasserstein is not None]
    best_step, best = min(sw, key=lambda p: p[1])
    print(f"  smallest W {best:.4f} at step {best_step:,}")
    target = best + 0.1 * (sw[0][1] - best)
    tenth = next(s for s, v in sw if v <= target)
    print(f"  W first within 10% of the way to its smallest: step {tenth:,}")
    kl = [(r.step, r.kl_estimate) for r in rows if r.kl_estimate is not None]
    if kl:
        kl_step, kl_best = min(kl, key=lambda p: p[1])
        print(f"  smallest KL estimate {kl_best:.3f} at step {kl_step:,} ({len(kl)} measured)")


if __name__ == "__main__":
    main()
