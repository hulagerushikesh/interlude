"""A fake experiment that exercises the whole pipeline in seconds.

Nothing is trained. In place of a network, each "checkpoint" uses the smoothed
score with a known blur width h that shrinks to zero over the checkpoints, so
the last one is the copying score. That makes every row checkable by reasoning:

- `best_width` is the h used, known by construction (not fitted);
- `err_after_fit` is 0, because the pretended network is exactly that score;
- `err_copy` is 0 at the last checkpoint.

The fake "samples" are training points blurred by h, which is what sampling
with the smoothed score returns in the limit of zero final noise (derived: the
smoothed score is the exact score of the blurred training set under noising).

Fake rows are written under `<results root>/fake/`, never into the tables that
real runs use, so they cannot be mistaken for results.
"""

import datetime
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from interlude.config import FakeExperimentConfig, RunConfig
from interlude.data.draws import draw_training_set, load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.scores import score_copying, score_smoothed, score_true
from interlude.process.schedule import VPSchedule
from interlude.seeding import generator_for
from interlude.store.records import (
    CheckpointRow,
    RunRow,
    SampleMetricRow,
    ScoreErrorRow,
    TimescaleRow,
)
from interlude.store.tables import part_exists, write_part

LONG_RUN_SECONDS = 2 * 60 * 60


@dataclass(frozen=True)
class StepResult:
    width: float
    score_errors: list[ScoreErrorRow]
    sample_metrics: SampleMetricRow


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    status: Literal["completed", "already_complete"]
    steps_run: list[int]
    steps_skipped: list[int]


def fake_root(results_root: Path) -> Path:
    """Where fake runs live, kept apart from real results."""
    return results_root / "fake"


def fake_experiment(config: RunConfig) -> FakeExperimentConfig:
    if not isinstance(config.experiment, FakeExperimentConfig):
        raise ValueError(f"not a fake config: experiment kind {config.experiment.kind!r}")
    return config.experiment


def width_at(config: RunConfig, step: int) -> float:
    """Blur width pretended at a checkpoint: falls linearly to 0 at the last one."""
    steps = fake_experiment(config).checkpoint_steps
    index = steps.index(step)
    if len(steps) == 1:
        return 0.0
    return fake_experiment(config).width_start * (1.0 - index / (len(steps) - 1))


def compute_step(
    config: RunConfig,
    seed: int,
    run_id: str,
    step: int,
    mixture: GaussianMixture,
    train: torch.Tensor,
) -> StepResult:
    """All the numbers for one checkpoint. Depends only on (config, seed, step)."""
    schedule = VPSchedule()
    h = width_at(config, step)
    points = fake_experiment(config).eval_points

    score_errors: list[ScoreErrorRow] = []
    for t in config.process.times:
        a, s = schedule.a(t), schedule.s(t)
        clean, _ = mixture.sample(points, generator_for(seed, f"fake-eval-clean:{t}"))
        x = schedule.noise(clean, t, generator_for(seed, f"fake-eval-noise:{t}"))
        pretended = score_smoothed(x, train, a, s, h)
        # Multiplying squared score error by s^2 turns it into squared error in
        # the predicted noise, which is comparable across noise levels.
        err_true = s**2 * (pretended - score_true(x, mixture, a, s)).pow(2).sum(-1).mean().item()
        err_copy = s**2 * (pretended - score_copying(x, train, a, s)).pow(2).sum(-1).mean().item()
        score_errors.append(
            ScoreErrorRow(
                run_id=run_id,
                step=step,
                noise_level=t,
                err_true=err_true,
                err_copy=err_copy,
                best_width=h,
                err_after_fit=0.0,
            )
        )

    generator = generator_for(seed, f"fake-samples:{step}")
    chosen = torch.randint(train.shape[0], (points,), generator=generator)
    samples = train[chosen] + h * torch.randn(
        points, train.shape[1], generator=generator, dtype=torch.float64
    )
    nearest = (samples[:, None, :] - train[None, :, :]).pow(2).sum(-1).min(dim=1).values.sqrt()
    sample_metrics = SampleMetricRow(
        run_id=run_id,
        step=step,
        copy_share=None,
        sliced_wasserstein=None,
        kl_estimate=None,
        dist_to_train=nearest.mean().item(),
        dist_to_true=None,
    )
    return StepResult(width=h, score_errors=score_errors, sample_metrics=sample_metrics)


def estimate_seconds(config: RunConfig, seed: int) -> float:
    """Estimated run time: time one checkpoint in memory, multiply by how many there are.

    Writes nothing. The first checkpoint is used because every checkpoint does
    the same amount of work here.
    """
    mixture = mixture_from_config(config.data.mixture)
    train = draw_training_set(mixture, config.data.n, seed)
    started = time.perf_counter()
    compute_step(
        config, seed, "estimate", fake_experiment(config).checkpoint_steps[0], mixture, train
    )
    one_step = time.perf_counter() - started
    return one_step * len(fake_experiment(config).checkpoint_steps)


def run_fake(config: RunConfig, seed: int, results_root: Path) -> RunOutcome:
    """Run the fake experiment, picking up where an interrupted run stopped."""
    root = fake_root(results_root)
    run_id = config.run_id(seed)
    steps = fake_experiment(config).checkpoint_steps

    if part_exists(root, TimescaleRow.table, run_id, "final"):
        return RunOutcome(run_id, "already_complete", steps_run=[], steps_skipped=list(steps))

    mixture = mixture_from_config(config.data.mixture)
    train = load_or_draw_training_set(
        root / "datasets" / run_id / "train.npy", mixture, config.data.n, seed
    )

    if not part_exists(root, RunRow.table, run_id, "run"):
        write_part(
            root,
            run_id,
            "run",
            [
                RunRow(
                    run_id=run_id,
                    config_hash=config.config_hash(),
                    seed=seed,
                    data_kind=config.data.mixture.kind,
                    d=config.data.mixture.dimension,
                    n=config.data.n,
                    model_params=0,
                    optimiser="none",
                    kind=config.run_kind,
                    started_at=datetime.datetime.now(datetime.UTC).isoformat(),
                    git_commit=current_git_commit(),
                )
            ],
        )

    steps_run: list[int] = []
    steps_skipped: list[int] = []
    for step in steps:
        part = f"step-{step:09d}"
        # The sample-metrics part is written last, so its presence means the
        # whole checkpoint finished.
        if part_exists(root, SampleMetricRow.table, run_id, part):
            steps_skipped.append(step)
            continue
        result = compute_step(config, seed, run_id, step, mixture, train)

        checkpoint = root / "checkpoints" / run_id / f"{part}.pt"
        if not checkpoint.exists():
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"step": step, "width": result.width}, checkpoint)
        # A crash between the writes below leaves earlier parts of this
        # checkpoint on disk. They are identical to what a re-run computes
        # (everything is seeded), so they are kept, not rewritten.
        if not part_exists(root, CheckpointRow.table, run_id, part):
            write_part(
                root, run_id, part, [CheckpointRow(run_id=run_id, step=step, path=str(checkpoint))]
            )
        if not part_exists(root, ScoreErrorRow.table, run_id, part):
            write_part(root, run_id, part, result.score_errors)
        write_part(root, run_id, part, [result.sample_metrics])
        steps_run.append(step)

    write_part(
        root,
        run_id,
        "final",
        [
            TimescaleRow(
                run_id=run_id, generalisation_step=None, memorisation_step=None, method="fake"
            )
        ],
    )
    return RunOutcome(run_id, "completed", steps_run=steps_run, steps_skipped=steps_skipped)


def current_git_commit() -> str:
    """The commit the code is at, with '-dirty' added if files differ from it.

    Returns 'uncommitted' when there is no commit or no git, so a run is never
    recorded against a commit it did not come from.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"
    return f"{commit}-dirty" if status else commit
