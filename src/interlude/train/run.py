"""A real training experiment: train the score network, save checkpoints, measure samples.

For one config and one seed:

1. Draw the training set (stored once, never redrawn) and build the network
   with starting weights from the seed.
2. Train with full-batch gradient descent (train/loop.py) up to each checkpoint
   step in turn. At each checkpoint, save everything needed to carry on: the
   weights, the optimiser's momentum, and the position of the random stream.
3. At each checkpoint, draw M samples with the probability-flow ODE and the
   network's score, and record the measurements of D-018: the copy share
   (Bonnaire et al. eq. 6) next to its chance baseline (D-013), the sliced
   Wasserstein distance to a reference set next to its floor, the distances
   to the training set and to fresh draws, the KL estimate from the
   sampler's exact density (every few checkpoints), and the score errors at
   16 noise levels on three sets of points.

Resuming: every checkpoint file is final once written. A run that stopped is
started again with the same command; it loads the latest checkpoint and
carries on, and the numbers come out exactly as if it had never stopped,
because the random stream's position is part of the checkpoint.

Starting from a stored run (R-009, D-030). A config with a `source` gets its
own run id and only reads the stored run:
- "continue" loads the stored checkpoint at one step and trains on from there,
  giving the numbers one longer run would have given;
- "resample" trains nothing. It draws new samples from the stored checkpoints
  and records the sample measurements, for example with the other sampler.
- "remeasure" trains nothing and draws no samples. On the stored checkpoints it
  measures the score errors on the "fresh" points again, with two more
  references, the best Gaussian fit and pure noise (R-010, D-033).
Everything that shaped the stored training must be the same in both configs;
`source_run_id` checks it and stops otherwise.

Everything that should not change from one checkpoint to the next (the
directions, the reference sets, the evaluation points, the start of the
sampler paths for the "path" set) is drawn once per run from the seed, so
that a change across checkpoints is a change in the network. The best-width
columns of `score_errors` stay missing: D-018 defers them to H1. The two
training times are read afterwards from the stored rows by the rule in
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

from interlude.config import (
    RunConfig,
    StochasticSamplerConfig,
    TrainExperimentConfig,
    load_config,
)
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.densities import log_density_true
from interlude.exact.scores import (
    score_copying,
    score_gaussian_fit,
    score_pure_noise,
    score_true,
    training_moments,
)
from interlude.fake import current_git_commit
from interlude.measure.copies import copy_share
from interlude.measure.density import kl_estimate, network_score_jacobian, sample_with_log_density
from interlude.measure.samples import mean_nearest_distance, random_directions, sliced_wasserstein
from interlude.measure.score_errors import scaled_error, score_errors, score_times
from interlude.models.mlp import ScoreNet, build_score_net, count_parameters, network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import denoise, sample_ode, sample_ode_keeping, time_grid, with_times
from interlude.sample.stochastic import sample_stochastic
from interlude.seeding import generator_for
from interlude.store.records import CheckpointRow, RunRow, SampleMetricRow, ScoreErrorRow
from interlude.store.tables import part_exists, write_part
from interlude.train.loop import TimeDraw, log_uniform_draw, train, training_times

EvalSet = Literal["train", "fresh", "path"]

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
    optimiser: torch.optim.Optimizer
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
    chosen = experiment.optimiser
    optimiser: torch.optim.Optimizer
    if chosen.kind == "adam":
        optimiser = torch.optim.Adam(
            model.parameters(), lr=chosen.learning_rate, betas=(chosen.beta1, chosen.beta2)
        )
    else:
        optimiser = torch.optim.SGD(
            model.parameters(), lr=chosen.learning_rate, momentum=chosen.momentum
        )
    return Session(model, optimiser, generator_for(seed, "train-noise"), step=0)


def source_run_id(config: RunConfig, seed: int) -> str:
    """The stored run a `source` names, after checking that the two configs agree.

    A continued run must match in everything but its name, label, checkpoint
    steps and source. A resampled one may also change how samples are drawn and
    measured, and its steps must be checkpoints of the stored run.
    """
    source = config.source
    if source is None:
        raise ValueError("this config has no source")
    parent = load_config(source.config)
    if parent.config_hash() != source.config_hash:
        raise ValueError(
            f"{source.config} now has hash {parent.config_hash()}, not {source.config_hash}"
        )
    free = {"name", "run_kind", "source"}
    free_experiment = {"checkpoint_steps"}
    if source.kind == "resample":
        free_experiment |= {"sampler", "samples", "copy_threshold", "measure"}
    # A remeasure keeps "measure" fixed: the evaluation points come from it and
    # must be the stored run's own.

    def shared(c: RunConfig) -> dict[str, object]:
        settings = c.model_dump(mode="json", exclude=free)
        kept = settings["experiment"].items()
        settings["experiment"] = {k: v for k, v in kept if k not in free_experiment}
        return settings

    mine, theirs = shared(config), shared(parent)
    if mine != theirs:
        different = [k for k in mine if mine[k] != theirs.get(k)]
        raise ValueError(f"settings differ from the stored run {source.config}: {different}")
    stored = set(parent.experiment.checkpoint_steps)
    wanted = [source.step] if source.kind == "continue" else config.experiment.checkpoint_steps
    missing = [step for step in wanted if step not in stored]
    if missing:
        raise ValueError(f"not checkpoints of {source.config}: steps {missing}")
    return parent.run_id(seed)


def describe_source(config: RunConfig, seed: int) -> str | None:
    if config.source is None:
        return None
    run_id = source_run_id(config, seed)
    if config.source.kind == "continue":
        return f"continues {run_id} from step {config.source.step}"
    if config.source.kind == "remeasure":
        return f"remeasures {run_id}"
    return f"resamples {run_id}"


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


def time_draw_of(experiment: TrainExperimentConfig) -> torch.Tensor | TimeDraw:
    """The training-time draw the config names: D-013's grid, or log-uniform (D-018)."""
    draw = experiment.time_draw
    if draw.kind == "ddpm":
        return training_times()
    return log_uniform_draw(draw.t_low, draw.t_high)


def measured_times(experiment: TrainExperimentConfig) -> list[float]:
    """The noise levels at which score errors are measured (D-018: 16, log-spaced)."""
    m = experiment.measure
    return score_times(m.score_t_low, m.score_t_high, m.score_levels)


def sampler_grid(experiment: TrainExperimentConfig) -> list[float]:
    """The sampler's geometric grid with the score-error times added, so paths pass them."""
    sampler = experiment.sampler
    grid = time_grid(sampler.t_start, sampler.t_end, sampler.steps)
    return with_times(grid, measured_times(experiment))


def sample_start(experiment: TrainExperimentConfig, d: int, seed: int, step: int) -> torch.Tensor:
    """Standard Gaussian starts for the M samples of one checkpoint.

    A standard Gaussian is the noised distribution at large t whatever the
    data (a_t = exp(-t) is 0.05 at t = 3). Starting from noised true draws
    instead would hand the sampler knowledge of the true distribution that a
    trained model does not have (D-016, confirmed in D-018).
    """
    generator = generator_for(seed, f"train-samples:{step}")
    return torch.randn(experiment.samples, d, generator=generator, dtype=torch.float64)


def draw_samples(
    model: ScoreNet,
    experiment: TrainExperimentConfig,
    start: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Samples from the network: from t_start down to t_end, then one denoising step.

    `generator` feeds the stochastic sampler; the ODE sampler does not touch it.
    """
    schedule = VPSchedule()
    score = network_score(model, schedule)
    chosen = experiment.sampler
    if isinstance(chosen, StochasticSamplerConfig):
        times = time_grid(chosen.t_start, chosen.t_end, chosen.steps)
        return sample_stochastic(score, start, times, generator)
    end = sample_ode(score, start, sampler_grid(experiment))
    t1 = experiment.sampler.t_end
    return denoise(end, score(end, t1), schedule.a(t1), schedule.s(t1))


@dataclass(frozen=True)
class EvalPoints:
    """Clean points behind one evaluation set and the noise added at each time."""

    clean: torch.Tensor  # (P, d)
    noise: dict[float, torch.Tensor]  # time -> (P, d)

    def at(self, t: float) -> torch.Tensor:
        schedule = VPSchedule()
        return schedule.a(t) * self.clean + schedule.s(t) * self.noise[t]


@dataclass(frozen=True)
class Fixtures:
    """Everything a run measures against that stays the same at every checkpoint."""

    copy_baseline: float
    directions: torch.Tensor
    reference: torch.Tensor
    sw_floor: float
    true_set: torch.Tensor
    eval_sets: dict[EvalSet, EvalPoints]  # "train" and "fresh"
    path_start: torch.Tensor


def spread_indices(n: int, count: int, generator: torch.Generator) -> torch.Tensor:
    """`count` indices into n points, using every point as evenly as possible.

    Random orderings of all n are joined until there are enough, so with
    count < n each point is used at most once, and with count > n each is
    used count / n times, give or take one.
    """
    rounds = -(-count // n)
    orders = [torch.randperm(n, generator=generator) for _ in range(rounds)]
    return torch.cat(orders)[:count]


def build_fixtures(
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    seed: int,
) -> Fixtures:
    """Draw the run's fixed sets. Each has its own stream, from the seed only."""
    m, d, n = experiment.samples, mixture.dimension, train_set.shape[0]
    settings = experiment.measure
    p = settings.eval_points

    # Copy share of M fresh draws from the true distribution, same test (D-013).
    fresh, _ = mixture.sample(m, generator_for(seed, "copy-baseline"))
    baseline = copy_share(fresh, train_set, experiment.copy_threshold)

    # Sliced Wasserstein (D-018 a): directions and reference set drawn once;
    # the floor F of D-014 is the largest distance of fresh sets to the reference.
    directions = random_directions(settings.sw_directions, d, generator_for(seed, "sw-directions"))
    reference, _ = mixture.sample(m, generator_for(seed, "sw-reference"))
    floor = max(
        sliced_wasserstein(
            mixture.sample(m, generator_for(seed, f"sw-floor:{j}"))[0], reference, directions
        )
        for j in range(settings.sw_floor_sets)
    )

    # Fidelity reference (D-018 c): n fresh draws, the same size as the training set.
    true_set, _ = mixture.sample(n, generator_for(seed, "dist-true"))

    eval_sets = score_eval_sets(experiment, mixture, train_set, seed)
    path_start = torch.randn(
        p, d, generator=generator_for(seed, "score-path-start"), dtype=torch.float64
    )
    return Fixtures(baseline, directions, reference, floor, true_set, eval_sets, path_start)


def score_eval_sets(
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    seed: int,
) -> dict[EvalSet, EvalPoints]:
    """Score-error points (D-018, R-001): P per set and time, noise per time.

    Each set and time has its own stream, from the seed only, so a remeasure
    (R-010) gets the stored run's points exactly.
    """
    p, d, n = experiment.measure.eval_points, mixture.dimension, train_set.shape[0]
    times = measured_times(experiment)
    picks = spread_indices(n, p, generator_for(seed, "score-train-points"))
    fresh_clean, _ = mixture.sample(p, generator_for(seed, "score-fresh-points"))
    eval_sets: dict[EvalSet, EvalPoints] = {}
    named: list[tuple[EvalSet, torch.Tensor]] = [
        ("train", train_set[picks]),
        ("fresh", fresh_clean),
    ]
    for name, clean in named:
        noise = {
            t: torch.randn(
                p, d, generator=generator_for(seed, f"score-noise:{name}:{k}"), dtype=torch.float64
            )
            for k, t in enumerate(times)
        }
        eval_sets[name] = EvalPoints(clean, noise)
    return eval_sets


def kl_due(index: int, count: int, every: int) -> bool:
    """KL at checkpoints 1, 1 + every, 1 + 2 every, ... and always at the last."""
    return index % every == 0 or index == count - 1


def measure_kl(
    model: ScoreNet,
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    start: torch.Tensor,
) -> float | None:
    """KL(model || true) from the sampler's exact density at the same starts (D-018 d).

    Only the ODE sampler has an exact density, so with the stochastic one the
    KL is missing rather than describing samples that were not drawn (D-030).
    """
    if isinstance(experiment.sampler, StochasticSamplerConfig):
        return None
    schedule = VPSchedule()
    jacobian = network_score_jacobian(model, schedule)
    y, log_q = sample_with_log_density(jacobian, start, sampler_grid(experiment), schedule)
    if log_q is None:
        return None
    return kl_estimate(log_q, log_density_true(y, mixture, 1.0, 0.0))


def measure_scores(
    model: ScoreNet,
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    fixtures: Fixtures,
    run_id: str,
    step: int,
) -> list[ScoreErrorRow]:
    """Score errors at every measured time on the train, fresh and path sets (D-018, R-001).

    The "path" points always follow the ODE, whichever sampler draws the
    samples, so that the set means the same thing in every run (D-030).
    """
    schedule = VPSchedule()
    network = network_score(model, schedule)
    times = measured_times(experiment)
    _, path = sample_ode_keeping(network, fixtures.path_start, sampler_grid(experiment), keep=times)
    rows = []
    order: list[EvalSet] = ["train", "fresh", "path"]
    for name in order:
        for t in times:
            x = path[t] if name == "path" else fixtures.eval_sets[name].at(t)
            a, s = schedule.a(t), schedule.s(t)
            errors = score_errors(
                network(x, t), score_true(x, mixture, a, s), score_copying(x, train_set, a, s), s
            )
            rows.append(
                ScoreErrorRow(
                    run_id=run_id,
                    step=step,
                    noise_level=t,
                    err_true=errors.err_true,
                    err_copy=errors.err_copy,
                    best_width=None,
                    err_after_fit=None,
                    eval_set=name,
                    gap=errors.gap,
                    rho=errors.rho,
                )
            )
    return rows


def remeasure_scores(
    model: ScoreNet,
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    fresh: EvalPoints,
    run_id: str,
    step: int,
) -> list[ScoreErrorRow]:
    """Score errors on the "fresh" points with the two references of R-010 added.

    The first four numbers are computed exactly as `measure_scores` does, so
    they repeat the stored run's "fresh" rows. Then, at the same points and in
    the same scale: the network against the best Gaussian fit to the training
    set (mean and covariance dividing by n) and against the pure-noise score
    -x / s_t^2 (Latourelle-Vigeant et al., section 3.2, Theorem 1 remark (c)).
    """
    schedule = VPSchedule()
    network = network_score(model, schedule)
    mean, covariance = training_moments(train_set)
    rows = []
    for t in measured_times(experiment):
        x = fresh.at(t)
        a, s = schedule.a(t), schedule.s(t)
        net = network(x, t)
        errors = score_errors(
            net, score_true(x, mixture, a, s), score_copying(x, train_set, a, s), s
        )
        rows.append(
            ScoreErrorRow(
                run_id=run_id,
                step=step,
                noise_level=t,
                err_true=errors.err_true,
                err_copy=errors.err_copy,
                best_width=None,
                err_after_fit=None,
                eval_set="fresh",
                gap=errors.gap,
                rho=errors.rho,
                err_gaussian_fit=scaled_error(
                    net, score_gaussian_fit(x, mean, covariance, a, s), s
                ),
                err_pure_noise=scaled_error(net, score_pure_noise(x, s), s),
            )
        )
    return rows


def measure(
    session: Session,
    experiment: TrainExperimentConfig,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
    fixtures: Fixtures,
    with_kl: bool,
    run_id: str,
    seed: int,
) -> SampleMetricRow:
    """The sample measurements of one checkpoint (D-016, D-018)."""
    start = sample_start(experiment, train_set.shape[1], seed, session.step)
    noise = generator_for(seed, f"train-sampler-noise:{session.step}")
    samples = draw_samples(session.model, experiment, start, noise)
    kl = measure_kl(session.model, experiment, mixture, start) if with_kl else None
    return SampleMetricRow(
        run_id=run_id,
        step=session.step,
        copy_share=copy_share(samples, train_set, experiment.copy_threshold),
        copy_baseline=fixtures.copy_baseline,
        sliced_wasserstein=sliced_wasserstein(samples, fixtures.reference, fixtures.directions),
        sw_floor=fixtures.sw_floor,
        kl_estimate=kl,
        dist_to_train=mean_nearest_distance(samples, train_set),
        dist_to_true=mean_nearest_distance(samples, fixtures.true_set),
    )


def write_run_row(config: RunConfig, seed: int, root: Path, session: Session) -> None:
    """The run's one row in `runs`, written when it first starts."""
    run_id = config.run_id(seed)
    if part_exists(root, RunRow.table, run_id, "run"):
        return
    row = RunRow(
        run_id=run_id,
        config_hash=config.config_hash(),
        seed=seed,
        data_kind=config.data.mixture.kind,
        d=config.data.mixture.dimension,
        n=config.data.n,
        model_params=count_parameters(session.model),
        optimiser=experiment_of(config).optimiser.describe(),
        kind=config.run_kind,
        started_at=datetime.datetime.now(datetime.UTC).isoformat(),
        git_commit=current_git_commit(),
        source=describe_source(config, seed),
    )
    write_part(root, run_id, "run", [row])


def run_resampling(config: RunConfig, seed: int, root: Path) -> TrainOutcome:
    """Sample measurements on a stored run's checkpoints. Trains nothing, saves no weights."""
    experiment = experiment_of(config)
    run_id, parent_id = config.run_id(seed), source_run_id(config, seed)
    steps = experiment.checkpoint_steps
    missing = [s for s in steps if not checkpoint_path(root, parent_id, s).exists()]
    if missing:
        raise FileNotFoundError(f"{parent_id} has no stored checkpoint at steps {missing}")
    done = {s for s in steps if part_exists(root, SampleMetricRow.table, run_id, f"step-{s:09d}")}
    if len(done) == len(steps):
        return TrainOutcome(run_id, "already_complete", steps_run=[], steps_skipped=list(steps))

    mixture = mixture_from_config(config.data.mixture)
    train_set = load_or_draw_training_set(
        root / "datasets" / run_id / "train.npy", mixture, config.data.n, seed, config.data.split
    )
    session = new_session(config, seed)
    write_run_row(config, seed, root, session)
    fixtures = build_fixtures(experiment, mixture, train_set, seed)
    for index, step in enumerate(steps):
        if step in done:
            continue
        load_checkpoint(session, checkpoint_path(root, parent_id, step))
        with_kl = kl_due(index, len(steps), experiment.measure.kl_every)
        row = measure(session, experiment, mixture, train_set, fixtures, with_kl, run_id, seed)
        write_part(root, run_id, f"step-{step:09d}", [row])
    return TrainOutcome(
        run_id,
        "completed",
        steps_run=[s for s in steps if s not in done],
        steps_skipped=[s for s in steps if s in done],
    )


def run_remeasuring(config: RunConfig, seed: int, root: Path) -> TrainOutcome:
    """R-010 score errors on a stored run's checkpoints. Trains nothing, samples nothing."""
    experiment = experiment_of(config)
    run_id, parent_id = config.run_id(seed), source_run_id(config, seed)
    steps = experiment.checkpoint_steps
    missing = [s for s in steps if not checkpoint_path(root, parent_id, s).exists()]
    if missing:
        raise FileNotFoundError(f"{parent_id} has no stored checkpoint at steps {missing}")
    done = {s for s in steps if part_exists(root, ScoreErrorRow.table, run_id, f"step-{s:09d}")}
    if len(done) == len(steps):
        return TrainOutcome(run_id, "already_complete", steps_run=[], steps_skipped=list(steps))

    mixture = mixture_from_config(config.data.mixture)
    train_set = load_or_draw_training_set(
        root / "datasets" / run_id / "train.npy", mixture, config.data.n, seed, config.data.split
    )
    session = new_session(config, seed)
    write_run_row(config, seed, root, session)
    fresh = score_eval_sets(experiment, mixture, train_set, seed)["fresh"]
    for step in steps:
        if step in done:
            continue
        load_checkpoint(session, checkpoint_path(root, parent_id, step))
        rows = remeasure_scores(session.model, experiment, mixture, train_set, fresh, run_id, step)
        write_part(root, run_id, f"step-{step:09d}", rows)
    return TrainOutcome(
        run_id,
        "completed",
        steps_run=[s for s in steps if s not in done],
        steps_skipped=[s for s in steps if s in done],
    )


def run_training(config: RunConfig, seed: int, results_root: Path) -> TrainOutcome:
    """Run the experiment, picking up where an interrupted run stopped."""
    if config.source is not None and config.source.kind == "resample":
        return run_resampling(config, seed, results_root)
    if config.source is not None and config.source.kind == "remeasure":
        return run_remeasuring(config, seed, results_root)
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
        root / "datasets" / run_id / "train.npy", mixture, config.data.n, seed, config.data.split
    )
    session = new_session(config, seed)
    if config.source is not None:
        # Start where the stored run was. Its data set is the same because the
        # data settings and the seed are, which source_run_id has checked.
        load_checkpoint(
            session, checkpoint_path(root, source_run_id(config, seed), config.source.step)
        )
    write_run_row(config, seed, root, session)

    fixtures = build_fixtures(experiment, mixture, train_set, seed)
    draw = time_draw_of(experiment)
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
                draw,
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
        if not part_exists(root, ScoreErrorRow.table, run_id, part):
            write_part(
                root,
                run_id,
                part,
                measure_scores(
                    session.model, experiment, mixture, train_set, fixtures, run_id, step
                ),
            )
        with_kl = kl_due(index, len(steps), experiment.measure.kl_every)
        row = measure(session, experiment, mixture, train_set, fixtures, with_kl, run_id, seed)
        # Written last, so its presence means the whole checkpoint finished.
        write_part(root, run_id, part, [row])
        steps_run.append(step)
    return TrainOutcome(run_id, "completed", steps_run=steps_run, steps_skipped=steps_skipped)


# The KL estimate is timed on this many samples and scaled up to M, because
# timing it on all M would take over a minute at M = 10,000.
KL_TIMING_SAMPLES = 256


def estimate_seconds(config: RunConfig, seed: int, timed_steps: int = 20) -> float:
    """Estimated run time from scratch, from a short timing in memory. Writes nothing.

    On a throwaway network of the configured size, times `timed_steps`
    training steps, the run's fixed sets, one checkpoint's measurements
    without KL, and the KL estimate on a few samples. Then scales up: training
    grows with the last checkpoint step (plus the warm-laptop margin),
    measurements with the number of checkpoints, KL with M and with the
    number of checkpoints that get it. A run that starts from a stored one is
    charged only for what it adds.
    """
    experiment = experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    train_set, _ = mixture.sample(config.data.n, generator_for(seed, "estimate-train"))
    session = new_session(config, seed)
    if config.source is not None and config.source.kind == "remeasure":
        return estimate_remeasure_seconds(config, seed, session, mixture, train_set)
    draw = time_draw_of(experiment)

    train(session.model, train_set, session.optimiser, 2, session.noise, draw)  # warm-up
    started = time.perf_counter()
    train(session.model, train_set, session.optimiser, timed_steps, session.noise, draw)
    per_step = (time.perf_counter() - started) / timed_steps
    session.step = 1  # result rows need a positive step; nothing is stored

    started = time.perf_counter()
    fixtures = build_fixtures(experiment, mixture, train_set, seed)
    once = time.perf_counter() - started

    resampling = config.source is not None and config.source.kind == "resample"
    started = time.perf_counter()
    if not resampling:
        measure_scores(session.model, experiment, mixture, train_set, fixtures, "estimate", 1)
    measure(session, experiment, mixture, train_set, fixtures, False, "estimate", seed)
    per_checkpoint = time.perf_counter() - started

    few = min(experiment.samples, KL_TIMING_SAMPLES)
    start = torch.randn(
        few, mixture.dimension, generator=generator_for(seed, "estimate"), dtype=torch.float64
    )
    started = time.perf_counter()
    measure_kl(session.model, experiment, mixture, start)
    per_kl = (time.perf_counter() - started) * experiment.samples / few

    steps = experiment.checkpoint_steps
    kl_count = sum(kl_due(i, len(steps), experiment.measure.kl_every) for i in range(len(steps)))
    to_train = steps[-1]
    if config.source is not None:
        to_train = steps[-1] - config.source.step if config.source.kind == "continue" else 0
    training = per_step * to_train * WARM_LAPTOP_MARGIN
    return training + once + per_checkpoint * len(steps) + per_kl * kl_count


def estimate_remeasure_seconds(
    config: RunConfig,
    seed: int,
    session: Session,
    mixture: GaussianMixture,
    train_set: torch.Tensor,
) -> float:
    """A remeasure's time: its points once, then one checkpoint's errors times the count.

    Loading a stored checkpoint is not timed; it takes milliseconds at these sizes.
    """
    experiment = experiment_of(config)
    started = time.perf_counter()
    fresh = score_eval_sets(experiment, mixture, train_set, seed)["fresh"]
    once = time.perf_counter() - started
    started = time.perf_counter()
    remeasure_scores(session.model, experiment, mixture, train_set, fresh, "estimate", 1)
    per_checkpoint = time.perf_counter() - started
    return once + per_checkpoint * len(experiment.checkpoint_steps)
