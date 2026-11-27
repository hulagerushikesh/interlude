"""Sampler check for the R2 pilot: can the agreed quality bar be reached at all?

The n = 128 pilot never brought the sliced Wasserstein distance (SW) down to
its floor F (D-014, D-018 a). Before reading that as "the network never
generalises", this script asks whether anything run through the same
sampler reaches F. It reuses the run's own fixtures (reference set,
directions, floor, training set), the same Gaussian starts as the last
checkpoint and the same sampler grid, and swaps in other scores:

  network       the trained network at the last checkpoint (should repeat the stored SW)
  true          the exact score of the noised true distribution (exact/scores.py)
  copying       the exact score of the noised training set, the perfect memoriser
  true, fine    the exact score with a finer grid (1,000 steps), to see the sampler's own error

If the exact true score misses F, the bar or the sampler is at fault, not the
network. Labelled exploratory. Takes about a minute and saves nothing.

    uv run python scripts/r2_sampler_check.py configs/r2_pilot_n128.yaml --seed 0
"""

import argparse
from pathlib import Path

import torch

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.scores import score_copying, score_true
from interlude.measure.copies import copy_share
from interlude.measure.samples import mean_nearest_distance, sliced_wasserstein
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import denoise, sample_ode, time_grid, with_times
from interlude.train.run import (
    build_fixtures,
    checkpoint_path,
    experiment_of,
    load_checkpoint,
    measured_times,
    new_session,
    sample_start,
    sampler_grid,
)


def run_sampler(score, start: torch.Tensor, grid: list[float]) -> torch.Tensor:
    """ODE along the grid, then one denoising step, exactly as draw_samples does."""
    schedule = VPSchedule()
    end = sample_ode(score, start, grid)
    t1 = grid[-1]
    return denoise(end, score(end, t1), schedule.a(t1), schedule.s(t1))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = experiment_of(config)
    run_id = config.run_id(args.seed)
    mixture = mixture_from_config(config.data.mixture)
    train_path = args.results / "datasets" / run_id / "train.npy"
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} missing: run the pilot first")
    train_set = load_or_draw_training_set(
        train_path, mixture, config.data.n, args.seed, config.data.split
    )
    fixtures = build_fixtures(experiment, mixture, train_set, args.seed)
    schedule = VPSchedule()

    last = experiment.checkpoint_steps[-1]
    start = sample_start(experiment, mixture.dimension, args.seed, last)
    grid = sampler_grid(experiment)
    sampler = experiment.sampler
    fine = with_times(time_grid(sampler.t_start, sampler.t_end, 1000), measured_times(experiment))

    session = new_session(config, args.seed)
    load_checkpoint(session, checkpoint_path(args.results, run_id, last))
    session.model.eval()

    def true(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_true(x, mixture, schedule.a(t), schedule.s(t))

    def copying(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_copying(x, train_set, schedule.a(t), schedule.s(t))

    cases = [
        (f"network, step {last:,}", network_score(session.model, schedule), grid),
        ("true score", true, grid),
        ("copying score", copying, grid),
        ("true score, 1,000 steps", true, fine),
    ]
    print(f"run {run_id}; floor F = {fixtures.sw_floor:.4f}; {len(grid) - 1} sampler steps")
    print(f"{'score':<28}{'SW':>8}{'SW / F':>8}{'copy share':>12}{'to train':>10}{'to true':>9}")
    with torch.no_grad():
        for name, score, times in cases:
            x = run_sampler(score, start, times)
            sw = sliced_wasserstein(x, fixtures.reference, fixtures.directions)
            print(
                f"{name:<28}{sw:>8.4f}{sw / fixtures.sw_floor:>8.2f}"
                f"{copy_share(x, train_set, experiment.copy_threshold):>12.4f}"
                f"{mean_nearest_distance(x, train_set):>10.3f}"
                f"{mean_nearest_distance(x, fixtures.true_set):>9.3f}"
            )
        # Start further out (t = 8, a_t about 3e-4), so the Gaussian start is
        # almost exactly the noised true distribution; shows the start's share.
        far = with_times(time_grid(8.0, sampler.t_end, 1000), measured_times(experiment))
        x = run_sampler(true, start, far)
        sw = sliced_wasserstein(x, fixtures.reference, fixtures.directions)
        print(f"{'true score, start t = 8':<28}{sw:>8.4f}{sw / fixtures.sw_floor:>8.2f}")

        # The same true-score sampler from 10 other start sets: is one value luck?
        spread = []
        for j in range(10):
            other = torch.randn(
                experiment.samples,
                mixture.dimension,
                generator=torch.Generator().manual_seed(1000 + j),
                dtype=torch.float64,
            )
            y = run_sampler(true, other, grid)
            spread.append(sliced_wasserstein(y, fixtures.reference, fixtures.directions))
        print(
            f"{'true score, 10 other starts':<28}"
            f"  min {min(spread):.4f}  max {max(spread):.4f}  "
            f"under F: {sum(v <= fixtures.sw_floor for v in spread)} of 10"
        )

    fresh = [
        sliced_wasserstein(
            mixture.sample(experiment.samples, torch.Generator().manual_seed(2000 + j))[0],
            fixtures.reference,
            fixtures.directions,
        )
        for j in range(10)
    ]
    print(
        f"{'true draws, no sampler':<28}"
        f"  min {min(fresh):.4f}  max {max(fresh):.4f}  "
        f"under F: {sum(v <= fixtures.sw_floor for v in fresh)} of 10"
    )


if __name__ == "__main__":
    main()
