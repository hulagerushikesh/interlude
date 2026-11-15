"""A real training experiment: train the score network, save checkpoints, measure samples.

For one config and one seed:

1. Draw the training set (stored once, never redrawn) and build the network
   with starting weights from the seed.
2. Train with full-batch gradient descent (train/loop.py) up to each checkpoint
   step in turn. At each checkpoint, save everything needed to carry on: the
   weights, the optimiser's momentum, and the position of the random stream.
3. At each checkpoint, draw M samples with the probability-flow ODE and the
   network's score, and record the copy share (Bonnaire et al. eq. 6) next to
   its chance baseline (decision D-013).

Resuming: every checkpoint file is final once written. A run that stopped is
started again with the same command; it loads the latest checkpoint and
carries on, and the numbers come out exactly as if it had never stopped,
because the random stream's position is part of the checkpoint.

Not measured yet (request R-005): score errors against the reference scores,
sliced Wasserstein distance and its floor, distances to the training set and
to the true distribution, and the KL estimate. Their columns are left missing.
The two training times are read afterwards from the stored rows by the rule in
D-014, which is the research track's analysis, so no `timescales` row is
written here.
"""

import datetime
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from interlude.config import RunConfig, TrainExperimentConfig
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.fake import current_git_commit
from interlude.measure.copies import copy_share
from interlude.models.mlp import ScoreNet, build_score_net, count_parameters, network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import denoise, sample_ode, time_grid
from interlude.seeding import generator_for
from interlude.store.records import CheckpointRow, RunRow, SampleMetricRow
from interlude.store.tables import part_exists, write_part
from interlude.train.loop import ddpm_times, train

PRECISIONS = {"single": torch.float32, "double": torch.float64}

# D-011 measured training 16% slower once the laptop had warmed up for 20
# minutes, so estimates add a fifth to the speed measured cold.
WARM_LAPTOP_MARGIN = 1.2


@dataclass(frozen=True)
class TrainOutcome:
    run_id: str
    status: Literal["completed", "already_complete"]
    steps_run: list[int]
    steps_skipped: list[int]


@dataclass
class Session:
    """Everything that changes during training, for one run."""

    model: ScoreNet
    optimiser: torch.optim.SGD
    noise: torch.Generator
    step: int  # the last step trained; 0 before any


def experiment_of(config: RunConfig) -> TrainExperimentConfig:
    if not isinstance(config.experiment, TrainExperimentConfig):
        raise ValueError(f"not a training config: experiment kind {config.experiment.kind!r}")
    return config.experiment


def new_session(config: RunConfig, seed: int) -> Session:
    experiment = experiment_of(config)
    model = build_score_net(
        config.data.mixture.dimension,
        generator_for(seed, "train-init"),
        width=experiment.width,
        blocks=experiment.blocks,
        dtype=PRECISIONS[experiment.precision],
    )
    optimiser = torch.optim.SGD(
        model.parameters(),
        lr=experiment.optimiser.learning_rate,
        momentum=experiment.optimiser.momentum,
    )
    return Session(model, optimiser, generator_for(seed, "train-noise"), step=0)


def checkpoint_path(root: Path, run_id: str, step: int) -> Path:
    return root / "checkpoints" / run_id / f"step-{step:09d}.pt"


def save_checkpoint(session: Session, path: Path) -> None:
    """Write the session to `path` under a temporary name, then rename. Never overwrites."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; checkpoints are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": session.step,
            "model": session.model.state_dict(),
            "optimiser": session.optimiser.state_dict(),
            "noise": session.noise.get_state(),
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint(session: Session, path: Path) -> None:
    """Put the session back exactly as it was when `path` was saved."""
    state = torch.load(path, weights_only=True)
    session.model.load_state_dict(state["model"])
    session.optimiser.load_state_dict(state["optimiser"])
    session.noise.set_state(state["noise"])
    session.step = int(state["step"])


def draw_samples(
    model: ScoreNet, experiment: TrainExperimentConfig, d: int, generator: torch.Generator
) -> torch.Tensor:
    """M samples from the network: ODE from t_start down to t_end, then one denoising step.

    The start is a standard Gaussian, which is the noised distribution at
    large t whatever the data (a_t = exp(-t) is 0.05 at t = 3). Starting from
    noised true draws instead would hand the sampler knowledge of the true
    distribution that a trained model does not have.
    """
    schedule = VPSchedule()
    sampler = experiment.sampler
    score = network_score(model, schedule)
    start = torch.randn(experiment.samples, d, generator=generator, dtype=torch.float64)
    end = sample_ode(score, start, time_grid(sampler.t_start, sampler.t_end, sampler.steps))
    t1 = sampler.t_end
    return denoise(end, score(end, t1), schedule.a(t1), schedule.s(t1))


def chance_baseline(
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    experiment: TrainExperimentConfig,
    seed: int,
) -> float:
    """Copy share of M fresh draws from the true distribution, same test (D-013).

    It does not depend on the training step, so it is measured once per run
    and stored next to every checkpoint's copy share.
    """
    fresh, _ = mixture.sample(experiment.samples, generator_for(seed, "copy-baseline"))
    return copy_share(fresh, train_set, experiment.copy_threshold)


def measure(
    session: Session,
    experiment: TrainExperimentConfig,
    train_set: torch.Tensor,
    baseline: float,
    run_id: str,
    seed: int,
) -> SampleMetricRow:
    samples = draw_samples(
        session.model,
        experiment,
        train_set.shape[1],
        generator_for(seed, f"train-samples:{session.step}"),
    )
    return SampleMetricRow(
        run_id=run_id,
        step=session.step,
        copy_share=copy_share(samples, train_set, experiment.copy_threshold),
        copy_baseline=baseline,
        sliced_wasserstein=None,
        kl_estimate=None,
        dist_to_train=None,
        dist_to_true=None,
    )


def run_training(config: RunConfig, seed: int, results_root: Path) -> TrainOutcome:
    """Run the experiment, picking up where an interrupted run stopped."""
    experiment = experiment_of(config)
    root = results_root
    run_id = config.run_id(seed)
    steps = experiment.checkpoint_steps

    def metrics_done(step: int) -> bool:
        return part_exists(root, SampleMetricRow.table, run_id, f"step-{step:09d}")

    if all(metrics_done(step) for step in steps):
        return TrainOutcome(run_id, "already_complete", steps_run=[], steps_skipped=list(steps))

    mixture = mixture_from_config(config.data.mixture)
    train_set = load_or_draw_training_set(
        root / "datasets" / run_id / "train.npy", mixture, config.data.n, seed
    )
    session = new_session(config, seed)

    if not part_exists(root, RunRow.table, run_id, "run"):
        optimiser = experiment.optimiser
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
                    model_params=count_parameters(session.model),
                    optimiser=(
                        f"{optimiser.kind} lr={optimiser.learning_rate} "
                        f"momentum={optimiser.momentum}"
                    ),
                    kind=config.run_kind,
                    started_at=datetime.datetime.now(datetime.UTC).isoformat(),
                    git_commit=current_git_commit(),
                )
            ],
        )

    baseline = chance_baseline(mixture, train_set, experiment, seed)
    grid = ddpm_times()
    steps_run: list[int] = []
    steps_skipped: list[int] = []
    for index, step in enumerate(steps):
        part = f"step-{step:09d}"
        path = checkpoint_path(root, run_id, step)
        later_saved = any(checkpoint_path(root, run_id, s).exists() for s in steps[index + 1 :])
        if metrics_done(step) and later_saved:
            steps_skipped.append(step)
            continue
        if path.exists():
            load_checkpoint(session, path)
        else:
            train(
                session.model,
                train_set,
                session.optimiser,
                step - session.step,
                session.noise,
                grid,
                first_step=session.step + 1,
            )
            session.step = step
            save_checkpoint(session, path)
        if not part_exists(root, CheckpointRow.table, run_id, part):
            write_part(
                root, run_id, part, [CheckpointRow(run_id=run_id, step=step, path=str(path))]
            )
        if metrics_done(step):
            steps_skipped.append(step)
            continue
        # Written last, so its presence means the whole checkpoint finished.
        write_part(
            root, run_id, part, [measure(session, experiment, train_set, baseline, run_id, seed)]
        )
        steps_run.append(step)
    return TrainOutcome(run_id, "completed", steps_run=steps_run, steps_skipped=steps_skipped)


def estimate_seconds(config: RunConfig, seed: int, timed_steps: int = 20) -> float:
    """Estimated run time from scratch, from a short timing in memory. Writes nothing.

    Times `timed_steps` training steps and one round of sampling on a
    throwaway network of the configured size, then scales up: training time
    grows with the last checkpoint step, sampling with the number of
    checkpoints. Training time gets the warm-laptop margin.
    """
    experiment = experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    train_set, _ = mixture.sample(config.data.n, generator_for(seed, "estimate-train"))
    session = new_session(config, seed)
    grid = ddpm_times()

    train(session.model, train_set, session.optimiser, 2, session.noise, grid)  # warm-up
    started = time.perf_counter()
    train(session.model, train_set, session.optimiser, timed_steps, session.noise, grid)
    per_step = (time.perf_counter() - started) / timed_steps

    started = time.perf_counter()
    draw_samples(
        session.model, experiment, config.data.mixture.dimension, generator_for(seed, "estimate")
    )
    per_checkpoint = time.perf_counter() - started

    training = per_step * experiment.checkpoint_steps[-1] * WARM_LAPTOP_MARGIN
    return training + per_checkpoint * len(experiment.checkpoint_steps)
