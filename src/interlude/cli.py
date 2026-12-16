"""Command line.

interlude plan <config> --seed N     print what would run and for how long; start nothing
interlude run  <config> --seed N     run it, resuming if it was interrupted

A config's experiment kind picks what runs: "fake" checks the pipeline without
training (writes under results/fake/); "train" trains the network (train/run.py).
interlude time-training              measure training speed on this machine; saves nothing
interlude time-families              seconds per call of each H1 reference score; saves nothing
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from interlude import fake
from interlude.config import RunConfig, StochasticSamplerConfig, load_config
from interlude.exact import timing as families_timing
from interlude.fake import LONG_RUN_SECONDS, fake_root
from interlude.store.records import ALL_TABLES
from interlude.train import bench, run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="interlude", description="Plan and run Interlude experiments."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("plan", "print what would run and an estimated run time; start nothing"),
        ("run", "run the experiment, resuming if it was interrupted"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("config", type=Path, help="path to a YAML config")
        command.add_argument("--seed", type=int, required=True, help="the run's random seed")
        command.add_argument("--results-root", type=Path, default=Path("results"))
    commands.choices["run"].add_argument(
        "--approve-long-run",
        action="store_true",
        help="the owner has approved a run estimated at more than 2 hours",
    )
    timing = commands.add_parser(
        "time-training",
        help="measure training steps per second on this machine; saves nothing",
    )
    timing.add_argument(
        "--sizes", type=int, nargs="+", default=[128, 1024, 4096], help="training-set sizes n"
    )
    timing.add_argument("--seconds", type=float, default=10.0, help="seconds per setting")
    timing.add_argument(
        "--sustain-minutes",
        type=int,
        default=0,
        help="instead: time the largest size minute by minute, to see whether the machine slows",
    )
    timing.add_argument("--precision", choices=sorted(bench.PRECISIONS), default="single")
    families = commands.add_parser(
        "time-families",
        help="seconds per call of each H1 reference score on this machine; saves nothing",
    )
    families.add_argument("--sizes", type=int, nargs="+", default=[512, 2048])
    families.add_argument("--points", type=int, default=1024, help="points scored per call")
    families.add_argument("--dimension", type=int, default=8)
    families.add_argument("--draws", type=int, default=64, help="family 2's draws per point")
    families.add_argument("--ks", type=int, nargs="+", default=[2, 8, 64])
    families.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    if args.command == "time-training":
        return time_training(args)
    if args.command == "time-families":
        return time_families(args)

    config = load_config(args.config)
    training = config.experiment.kind == "train"
    estimate = (
        run.estimate_seconds(config, args.seed)
        if training
        else fake.estimate_seconds(config, args.seed)
    )
    print_plan(config, args.seed, args.results_root, estimate)

    if args.command == "plan":
        print("Nothing was started.")
        return 0

    if estimate > LONG_RUN_SECONDS and not args.approve_long_run:
        print(
            "Refusing to start: the estimate is over 2 hours. "
            "Runs this long need the owner's approval (--approve-long-run).",
            file=sys.stderr,
        )
        return 2

    outcome = (
        run.run_training(config, args.seed, args.results_root)
        if training
        else fake.run_fake(config, args.seed, args.results_root)
    )
    if outcome.status == "already_complete":
        print(f"Run {outcome.run_id} is already complete. Nothing was run or changed.")
    else:
        print(
            f"Run {outcome.run_id} finished: {len(outcome.steps_run)} checkpoints computed, "
            f"{len(outcome.steps_skipped)} already on disk."
        )
    return 0


def time_training(args: argparse.Namespace) -> int:
    """Measure training speed. The cost is known in advance: it is the time asked for."""
    if args.sustain_minutes > 0:
        n = max(args.sizes)
        estimate = 60.0 * args.sustain_minutes
        print(f"Timing n = {n}, {args.precision} precision, minute by minute.")
        print(f"Estimated run time: {format_duration(estimate)}")
        if estimate > LONG_RUN_SECONDS:
            print("Refusing to start: this is over 2 hours.", file=sys.stderr)
            return 2
        for minute, timing in enumerate(bench.sustained(n, args.precision, args.sustain_minutes)):
            print(f"minute {minute + 1:3d}: {timing.steps_per_second:8.1f} steps per second")
        return 0

    # Each setting runs for the seconds asked plus a warm-up of at most 1 second.
    estimate = len(args.sizes) * len(bench.PRECISIONS) * (args.seconds + 1.0)
    print(f"Estimated run time: {format_duration(estimate)}")
    if estimate > LONG_RUN_SECONDS:
        print("Refusing to start: this is over 2 hours.", file=sys.stderr)
        return 2
    print("     n  precision  steps per second  hours per million steps")
    for timing in bench.quick(args.sizes, args.seconds):
        hours = 1e6 / timing.steps_per_second / 3600.0
        print(
            f"{timing.n:6d}  {timing.precision:9s}  {timing.steps_per_second:16.1f}  {hours:23.2f}"
        )
    return 0


def time_families(args: argparse.Namespace) -> int:
    """Time the H1 reference scores. Takes about 10 seconds at the default sizes."""
    print(
        f"Timing H1 reference scores: {args.points} points, d = {args.dimension}, "
        f"best of {args.repeats} calls, double precision. Saves nothing."
    )
    print("     n  family                              seconds per call")
    for timing in families_timing.time_families(
        args.sizes, args.points, args.dimension, args.draws, args.ks, args.repeats
    ):
        print(f"{timing.n:6d}  {timing.family:34s}  {timing.seconds:16.4f}")
    return 0


def print_plan(config: RunConfig, seed: int, results_root: Path, estimate: float) -> None:
    steps = config.experiment.checkpoint_steps
    mixture = config.data.mixture
    noise = config.training_noise
    noise_text = (
        noise.mode
        if noise.draws_per_point is None
        else f"fixed, {noise.draws_per_point} draws per point"
    )
    print(f"Run id:        {config.run_id(seed)}")
    experiment = config.experiment
    if experiment.kind == "train":
        optimiser = experiment.optimiser
        sampler = experiment.sampler
        stochastic = isinstance(sampler, StochasticSamplerConfig)
        sampler_name = "stochastic sampler" if stochastic else "ODE"
        print(
            f"Experiment:    train, network width {experiment.width}, "
            f"{experiment.blocks} blocks, {experiment.precision} precision"
        )
        print(f"Optimiser:     {optimiser.describe()}, whole training set every step")
        source = run.describe_source(config, seed)
        if source is not None:
            print(f"Starts from:   {source}")
        draw = experiment.time_draw
        if draw.kind == "ddpm":
            print("Times drawn:   DDPM steps 1 to 999, evenly (D-013, D-020)")
        else:
            print(f"Times drawn:   log-uniform from t = {draw.t_low} to {draw.t_high} (D-018)")
        print(
            f"Sampling:      {experiment.samples} samples per checkpoint, {sampler_name} from "
            f"t = {sampler.t_start} to {sampler.t_end} in {sampler.steps} steps"
        )
        measure = experiment.measure
        print(
            f"Measured:      score errors at {measure.score_levels} times from "
            f"t = {measure.score_t_low} to {measure.score_t_high}, {measure.eval_points} points "
            f"per set; sliced Wasserstein over {measure.sw_directions} directions; "
            f"KL every {measure.kl_every} checkpoints and at the last (D-018)"
        )
    else:
        print(f"Experiment:    {experiment.kind} (no training; pipeline check only)")
    print(f"Labelled:      {config.run_kind}")
    print(
        f"Data:          {mixture.kind}, {len(mixture.weights)} components, "
        f"d = {mixture.dimension}, n = {config.data.n} training points"
    )
    print(f"Noise levels:  {len(config.process.times)} times: {config.process.times}")
    print(f"Training noise: {noise_text}")
    print(f"Checkpoints:   {len(steps)} at steps {steps}")
    if experiment.kind == "train":
        print("Tables:        runs, checkpoints, score_errors, sample_metrics")
        print(f"Writes under:  {results_root}")
    else:
        print(f"Tables:        {', '.join(row.table for row in ALL_TABLES)}")
        print(f"Writes under:  {fake_root(results_root)}")
    print(f"Estimated run time: {format_duration(estimate)}")


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return "under 1 second"
    if seconds < 120:
        return f"about {seconds:.0f} seconds"
    if seconds < 2 * 3600:
        return f"about {seconds / 60:.0f} minutes"
    return f"about {seconds / 3600:.1f} hours"


if __name__ == "__main__":
    raise SystemExit(main())
