"""Command line.

interlude plan <config> --seed N     print what would run and for how long; start nothing
interlude run  <config> --seed N     run it, resuming if it was interrupted
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from interlude.config import RunConfig, load_config
from interlude.fake import LONG_RUN_SECONDS, estimate_seconds, fake_root, run_fake
from interlude.store.records import ALL_TABLES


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
    args = parser.parse_args(argv)

    config = load_config(args.config)
    estimate = estimate_seconds(config, args.seed)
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

    outcome = run_fake(config, args.seed, args.results_root)
    if outcome.status == "already_complete":
        print(f"Run {outcome.run_id} is already complete. Nothing was run or changed.")
    else:
        print(
            f"Run {outcome.run_id} finished: {len(outcome.steps_run)} checkpoints computed, "
            f"{len(outcome.steps_skipped)} already on disk."
        )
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
    print(f"Experiment:    {config.experiment.kind} (no training; pipeline check only)")
    print(f"Labelled:      {config.run_kind}")
    print(
        f"Data:          {mixture.kind}, {len(mixture.weights)} components, "
        f"d = {mixture.dimension}, n = {config.data.n} training points"
    )
    print(f"Noise levels:  {len(config.process.times)} times: {config.process.times}")
    print(f"Training noise: {noise_text}")
    print(f"Checkpoints:   {len(steps)} at steps {steps}")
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
