"""One typed record per results table (spec section 11).

Column names and meanings are the spec's. A measurement that does not apply to
a run (for example a KL estimate on data that is not a mixture) is stored as
missing, never as a made-up number.
"""

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class Row(BaseModel):
    """Base class. `table` is the table's name on disk."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    table: ClassVar[str]


class RunRow(Row):
    table: ClassVar[str] = "runs"
    run_id: str
    config_hash: str
    seed: int = Field(ge=0)
    data_kind: str
    d: int = Field(gt=0)
    n: int = Field(gt=0)
    model_params: int = Field(ge=0)
    optimiser: str
    kind: Literal["exploratory", "confirmation"]
    started_at: str = Field(description="UTC time in ISO 8601 form")
    git_commit: str
    source: str | None = Field(
        default=None,
        description="the stored run this one continued or resampled, and from which step (R-009)",
    )


class CheckpointRow(Row):
    table: ClassVar[str] = "checkpoints"
    run_id: str
    step: int = Field(gt=0)
    path: str


class ScoreErrorRow(Row):
    table: ClassVar[str] = "score_errors"
    run_id: str
    step: int = Field(gt=0)
    noise_level: float = Field(gt=0)
    err_true: float
    err_copy: float
    best_width: float | None
    err_after_fit: float | None
    eval_set: Literal["train", "fresh", "path"] | None = Field(
        default=None, description="which points the row was measured on (D-018, item M5)"
    )
    gap: float | None = Field(
        default=None, description="scaled error of the copying score against the true score"
    )
    rho: float | None = Field(
        default=None, description="position rho of HYPOTHESES.md, a ratio of sums (D-018)"
    )
    err_gaussian_fit: float | None = Field(
        default=None,
        description="scaled error of the network against the best Gaussian fit (R-010, D-033)",
    )
    err_pure_noise: float | None = Field(
        default=None,
        description="scaled error of the network against the pure-noise score (R-010, D-033)",
    )


class SampleMetricRow(Row):
    table: ClassVar[str] = "sample_metrics"
    run_id: str
    step: int = Field(gt=0)
    copy_share: float | None
    copy_baseline: float | None = Field(
        default=None,
        description="copy share of fresh draws from the true distribution, same test (D-013)",
    )
    sliced_wasserstein: float | None
    sw_floor: float | None = Field(
        default=None, description="the D-014 floor F for sliced_wasserstein (D-018)"
    )
    kl_estimate: float | None
    dist_to_train: float | None
    dist_to_true: float | None


class TimescaleRow(Row):
    table: ClassVar[str] = "timescales"
    run_id: str
    generalisation_step: int | None
    memorisation_step: int | None
    method: str


ALL_TABLES: tuple[type[Row], ...] = (
    RunRow,
    CheckpointRow,
    ScoreErrorRow,
    SampleMetricRow,
    TimescaleRow,
)
