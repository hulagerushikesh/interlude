"""Experiment configs.

One YAML file plus one integer seed fully determines a run. The file says what
is run (data, noise levels, how training would draw noise, which experiment);
the seed says which random draws are used. Unknown keys are rejected, so a
typo in a config stops the run instead of being silently ignored.
"""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MixtureConfig(Strict):
    """A mixture of round Gaussians: component k has weight, centre and standard deviation."""

    kind: Literal["gaussian_mixture"]
    weights: list[float]
    means: list[list[float]]
    stds: list[float]

    @model_validator(mode="after")
    def _shapes_agree(self) -> Self:
        k = len(self.weights)
        if k == 0 or len(self.means) != k or len(self.stds) != k:
            raise ValueError("weights, means and stds must list the same number of components")
        if len({len(mean) for mean in self.means}) != 1 or len(self.means[0]) == 0:
            raise ValueError("every mean must have the same, non-zero length")
        if any(w <= 0 for w in self.weights) or abs(sum(self.weights) - 1.0) > 1e-9:
            raise ValueError("weights must be positive and sum to 1")
        if any(std <= 0 for std in self.stds):
            raise ValueError("stds must be positive")
        return self

    @property
    def dimension(self) -> int:
        return len(self.means[0])


class DataConfig(Strict):
    """The training set: n points from the mixture.

    `split` "random" picks each point's component at random. "equal" puts
    exactly n/K points in each of the K components, as the authors' code does
    for two blobs (R-006 e, D-020); it needs equal weights and n a multiple of K.
    """

    mixture: MixtureConfig
    n: int = Field(gt=0, description="number of training points")
    split: Literal["random", "equal"] = "random"

    @model_validator(mode="after")
    def _split_possible(self) -> Self:
        if self.split == "equal":
            weights = self.mixture.weights
            if max(weights) - min(weights) > 1e-12:
                raise ValueError("split 'equal' needs equal component weights")
            if self.n % len(weights):
                raise ValueError(
                    "split 'equal' needs n to be a multiple of the number of components"
                )
        return self


class ProcessConfig(Strict):
    kind: Literal["vp"] = "vp"
    times: list[float] = Field(min_length=1, description="noise levels, as times t > 0")

    @model_validator(mode="after")
    def _times_positive(self) -> Self:
        if any(t <= 0 for t in self.times):
            raise ValueError("every time must be positive")
        return self


class TrainingNoiseConfig(Strict):
    """How training draws noise.

    "fresh" draws new noise at every step. "fixed" reuses a stored table of
    `draws_per_point` noise vectors per training point. The two behave
    differently in kind (Urfin et al., arXiv 2609.26392), so the choice is
    recorded in every config even before a training loop exists.
    """

    mode: Literal["fresh", "fixed"] = "fresh"
    draws_per_point: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.mode == "fixed") != (self.draws_per_point is not None):
            raise ValueError("draws_per_point is required for mode 'fixed' and forbidden otherwise")
        return self


class FakeExperimentConfig(Strict):
    """Settings for the fake experiment that exercises the pipeline without training."""

    kind: Literal["fake"]
    checkpoint_steps: list[int] = Field(min_length=1)
    width_start: float = Field(gt=0, description="blur width h pretended at the first step")
    eval_points: int = Field(gt=0)

    @model_validator(mode="after")
    def _steps_increase(self) -> Self:
        steps = self.checkpoint_steps
        if any(step <= 0 for step in steps) or sorted(set(steps)) != steps:
            raise ValueError("checkpoint_steps must be positive and strictly increasing")
        return self


class OptimiserConfig(Strict):
    """Full-batch gradient descent with momentum (torch.optim.SGD)."""

    kind: Literal["sgd"] = "sgd"
    learning_rate: float = Field(gt=0)
    momentum: float = Field(ge=0, lt=1)

    def describe(self) -> str:
        return f"sgd lr={self.learning_rate} momentum={self.momentum}"


class AdamConfig(Strict):
    """Full-batch Adam (torch.optim.Adam, no weight decay). Added for H2 (R-009, D-030).

    beta1 and beta2 set how slowly the running averages of the gradient and of
    its square forget; the defaults are PyTorch's.
    """

    kind: Literal["adam"]
    learning_rate: float = Field(gt=0)
    beta1: float = Field(default=0.9, ge=0, lt=1)
    beta2: float = Field(default=0.999, ge=0, lt=1)

    def describe(self) -> str:
        return f"adam lr={self.learning_rate} beta1={self.beta1} beta2={self.beta2}"


class SamplerConfig(Strict):
    """The probability-flow ODE sampler (sample/ode.py): Heun steps on a geometric grid."""

    t_start: float = Field(gt=0, description="start from noise at this time")
    t_end: float = Field(gt=0, description="stop here, then remove the last noise")
    steps: int = Field(gt=0, description="Heun steps from t_start down to t_end")

    @model_validator(mode="after")
    def _start_after_end(self) -> Self:
        if not self.t_start > self.t_end:
            raise ValueError("t_start must be larger than t_end")
        return self


class StochasticSamplerConfig(SamplerConfig):
    """The sampler with fresh noise at every step (sample/stochastic.py; R-009, D-030).

    Told apart from the ODE sampler by `kind`, which ODE configs do not have:
    giving them one would change the run ids of every stored run.
    """

    kind: Literal["stochastic"]


class DdpmTimeDraw(Strict):
    """Training times as D-013 agreed: one of DDPM steps 1 to 999, evenly (D-020)."""

    kind: Literal["ddpm"] = "ddpm"


class LogUniformTimeDraw(Strict):
    """Training times log-uniform between t_low and t_high: log t is drawn evenly.

    The only alternative to the D-013 draw (D-018), kept so that R2 can vary
    the draw without new code if it fails to reproduce.
    """

    kind: Literal["log_uniform"]
    t_low: float = Field(gt=0)
    t_high: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.t_high > self.t_low:
            raise ValueError("t_high must be larger than t_low")
        return self


TimeDrawConfig = Annotated[DdpmTimeDraw | LogUniformTimeDraw, Field(discriminator="kind")]


class MeasureConfig(Strict):
    """What is measured at each checkpoint, besides the copy share (D-018).

    The defaults are the values the owner agreed in D-018. They are settings so
    that a smaller test or a later change is a new config, not new code.
    """

    score_t_low: float = Field(default=0.001, gt=0, description="lowest score-error time")
    score_t_high: float = Field(default=3.0, gt=0, description="highest score-error time")
    score_levels: int = Field(default=16, ge=2, description="score-error times, log-spaced")
    eval_points: int = Field(default=1024, gt=0, description="points per evaluation set and time")
    sw_directions: int = Field(default=512, gt=0, description="L, sliced Wasserstein directions")
    sw_floor_sets: int = Field(default=20, gt=0, description="fresh sets behind the floor F")
    kl_every: int = Field(
        default=4, gt=0, description="KL at checkpoints 1, 1 + kl_every, ... and the last"
    )

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.score_t_high > self.score_t_low:
            raise ValueError("score_t_high must be larger than score_t_low")
        return self


class TrainExperimentConfig(Strict):
    """Train the score network and measure its samples at each checkpoint."""

    kind: Literal["train"]
    width: int = Field(default=128, ge=2, description="W, units per hidden layer; even")
    blocks: int = Field(default=3, ge=1)
    precision: Literal["single", "double"] = "single"
    optimiser: OptimiserConfig | AdamConfig
    checkpoint_steps: list[int] = Field(min_length=1)
    samples: int = Field(gt=0, description="M, samples drawn at each checkpoint")
    sampler: SamplerConfig | StochasticSamplerConfig
    copy_threshold: float = Field(
        default=1.0 / 3.0, gt=0, lt=1, description="k in Bonnaire et al. eq. 6"
    )
    time_draw: TimeDrawConfig = DdpmTimeDraw()
    measure: MeasureConfig = MeasureConfig()

    @model_validator(mode="after")
    def _valid(self) -> Self:
        steps = self.checkpoint_steps
        if any(step <= 0 for step in steps) or sorted(set(steps)) != steps:
            raise ValueError("checkpoint_steps must be positive and strictly increasing")
        if self.width % 2:
            raise ValueError("width must be even: the time code is half sines, half cosines")
        measure, sampler = self.measure, self.sampler
        # The "path" score errors are taken where the sampler passes, so every
        # score-error time must lie on the sampler's way down.
        if not (sampler.t_end <= measure.score_t_low and measure.score_t_high <= sampler.t_start):
            raise ValueError("score-error times must lie between the sampler's t_end and t_start")
        return self


class ContinueConfig(Strict):
    """Carry on training a stored run past its checkpoint at `step`, as a new run (R-009).

    The stored run is only read. `config_hash` is the twelve characters in its
    run id, so a changed parent file is noticed.
    """

    kind: Literal["continue"]
    config: Path = Field(description="the stored run's config file, from the repository root")
    config_hash: str = Field(pattern=r"^[0-9a-f]{12}$")
    step: int = Field(gt=0)


class ResampleConfig(Strict):
    """Draw new samples from a stored run's checkpoints; no training (R-009)."""

    kind: Literal["resample"]
    config: Path = Field(description="the stored run's config file, from the repository root")
    config_hash: str = Field(pattern=r"^[0-9a-f]{12}$")


class RemeasureConfig(Strict):
    """Measure more score errors on a stored run's checkpoints; no training, no samples (R-010)."""

    kind: Literal["remeasure"]
    config: Path = Field(description="the stored run's config file, from the repository root")
    config_hash: str = Field(pattern=r"^[0-9a-f]{12}$")


SourceConfig = Annotated[
    ContinueConfig | ResampleConfig | RemeasureConfig, Field(discriminator="kind")
]


class RunConfig(Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    run_kind: Literal["exploratory", "confirmation"]
    data: DataConfig
    process: ProcessConfig
    training_noise: TrainingNoiseConfig = TrainingNoiseConfig()
    experiment: FakeExperimentConfig | TrainExperimentConfig = Field(discriminator="kind")
    source: SourceConfig | None = Field(default=None, description="a stored run this starts from")

    @model_validator(mode="after")
    def _training_noise_supported(self) -> Self:
        if self.experiment.kind == "train" and self.training_noise.mode != "fresh":
            raise ValueError("training with fixed noise is not built yet; use mode 'fresh'")
        return self

    @model_validator(mode="after")
    def _source_fits(self) -> Self:
        if self.source is None:
            return self
        if self.experiment.kind != "train":
            raise ValueError("only a train experiment can start from a stored run")
        first = self.experiment.checkpoint_steps[0]
        if self.source.kind == "continue" and first <= self.source.step:
            raise ValueError("every checkpoint step must be later than the step continued from")
        return self

    def config_hash(self) -> str:
        """Twelve hex characters that change whenever any setting changes.

        `source` is left out when there is none, so that runs stored before the
        setting existed keep their ids.
        """
        settings = self.model_dump(mode="json")
        if settings["source"] is None:
            del settings["source"]
        canonical = json.dumps(settings, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def run_id(self, seed: int) -> str:
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        return f"{self.name}-{self.config_hash()}-s{seed}"


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML config file."""
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return RunConfig.model_validate(raw)
