"""Tests for the training experiment: config, checkpoints, resuming, copy share and baseline."""

import copy
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from interlude import cli
from interlude.config import RunConfig
from interlude.store.records import CheckpointRow, RunRow, SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table, write_part
from interlude.train import run
from interlude.train.loop import train, training_times
from interlude.train.run import checkpoint_path, run_training

TRAIN_CONFIG: dict[str, Any] = {
    "name": "train-test",
    "run_kind": "exploratory",
    "data": {
        "n": 16,
        "mixture": {
            "kind": "gaussian_mixture",
            "weights": [0.5, 0.5],
            "means": [[-2.0, 0.0], [2.0, 0.0]],
            "stds": [0.5, 0.5],
        },
    },
    "process": {"kind": "vp", "times": [0.05, 0.5]},
    "experiment": {
        "kind": "train",
        "width": 16,
        "blocks": 2,
        "precision": "double",
        "optimiser": {"kind": "sgd", "learning_rate": 0.01, "momentum": 0.9},
        "checkpoint_steps": [1, 5, 12],
        "samples": 64,
        "sampler": {"t_start": 3.0, "t_end": 0.001, "steps": 10},
        "measure": {
            "score_levels": 4,
            "eval_points": 32,
            "sw_directions": 16,
            "sw_floor_sets": 3,
            "kl_every": 2,
        },
    },
}


def train_config(**experiment: Any) -> RunConfig:
    raw = copy.deepcopy(TRAIN_CONFIG)
    raw["experiment"].update(experiment)
    return RunConfig.model_validate(raw)


def snapshot(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def final_weights(root: Path, config: RunConfig) -> dict[str, torch.Tensor]:
    last = config.experiment.checkpoint_steps[-1]
    path = checkpoint_path(root, config.run_id(0), last)
    return torch.load(path, weights_only=True)["model"]


def metric_rows(root: Path) -> list[SampleMetricRow]:
    return sorted(read_table(root, SampleMetricRow), key=lambda row: row.step)


def test_train_config_is_validated() -> None:
    assert train_config().experiment.kind == "train"
    with pytest.raises(ValidationError):
        train_config(width=15)
    with pytest.raises(ValidationError):
        train_config(checkpoint_steps=[5, 5])
    with pytest.raises(ValidationError):
        train_config(sampler={"t_start": 0.001, "t_end": 3.0, "steps": 10})
    with pytest.raises(ValidationError):
        train_config(unknown_setting=1)
    with pytest.raises(ValidationError, match="between the sampler"):
        train_config(measure={"score_t_low": 0.0001})
    with pytest.raises(ValidationError):
        train_config(time_draw={"kind": "log_uniform", "t_low": 3.0, "t_high": 0.001})
    assert run.experiment_of(train_config()).time_draw.kind == "ddpm"
    fixed = copy.deepcopy(TRAIN_CONFIG)
    fixed["training_noise"] = {"mode": "fixed", "draws_per_point": 4}
    with pytest.raises(ValidationError, match="not built yet"):
        RunConfig.model_validate(fixed)


def test_run_writes_rows_and_checkpoints(tmp_path: Path) -> None:
    config = train_config()
    outcome = run_training(config, seed=0, results_root=tmp_path)
    steps = [1, 5, 12]
    assert outcome.status == "completed" and outcome.steps_run == steps

    (run_row,) = read_table(tmp_path, RunRow)
    # d = 2, W = 16, 2 blocks: in 2*16+16, blocks 2*(2*(16*16+16) + 2*16), out 16*2+2.
    assert run_row.model_params == 48 + 2 * (544 + 32) + 34
    assert run_row.optimiser == "sgd lr=0.01 momentum=0.9"
    assert sorted(row.step for row in read_table(tmp_path, CheckpointRow)) == steps
    for step in steps:
        assert checkpoint_path(tmp_path, config.run_id(0), step).exists()

    rows = metric_rows(tmp_path)
    assert [row.step for row in rows] == steps
    for row in rows:
        assert row.copy_share is not None and 0.0 <= row.copy_share <= 1.0
        assert row.sliced_wasserstein is not None and row.sliced_wasserstein > 0
        assert row.dist_to_train is not None and row.dist_to_train > 0
        assert row.dist_to_true is not None and row.dist_to_true > 0
    # KL at checkpoints 1, 1 + kl_every, ... and the last: here the first and the third.
    assert [row.kl_estimate is not None for row in rows] == [True, False, True]
    # The baseline and the floor do not depend on the step: measured once, stored in every row.
    assert len({row.copy_baseline for row in rows}) == 1
    assert len({row.sw_floor for row in rows}) == 1
    assert rows[0].copy_baseline is not None and 0.0 <= rows[0].copy_baseline <= 1.0
    assert rows[0].sw_floor is not None and rows[0].sw_floor > 0

    errors = read_table(tmp_path, ScoreErrorRow)
    assert len(errors) == 3 * 3 * 4  # checkpoints x point sets x noise levels
    assert {(row.step, row.eval_set) for row in errors} == {
        (step, name) for step in steps for name in ("train", "fresh", "path")
    }
    for row in errors:
        assert row.gap is not None and row.gap > 0 and row.rho is not None
        assert row.best_width is None and row.err_after_fit is None
    # The copying-versus-true gap needs no network: the same at every checkpoint.
    gaps = {(row.eval_set, row.noise_level, row.gap) for row in errors if row.eval_set != "path"}
    assert len(gaps) == 2 * 4


def test_checkpoint_matches_plain_training(tmp_path: Path) -> None:
    """The saved weights at step 12 equal 12 steps of the plain loop from the same streams."""
    config = train_config()
    run_training(config, seed=0, results_root=tmp_path)
    session = run.new_session(config, 0)
    train_set = torch.from_numpy(np.load(tmp_path / "datasets" / config.run_id(0) / "train.npy"))
    train(session.model, train_set, session.optimiser, 12, session.noise, training_times())
    for name, value in session.model.state_dict().items():
        assert torch.equal(value, final_weights(tmp_path, config)[name])


def test_second_run_changes_nothing(tmp_path: Path) -> None:
    config = train_config()
    run_training(config, seed=0, results_root=tmp_path)
    before = snapshot(tmp_path)
    outcome = run_training(config, seed=0, results_root=tmp_path)
    assert outcome.status == "already_complete"
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("where", ["before_measuring", "before_saving"])
def test_interrupted_run_resumes_to_the_same_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Stop the run at step 5 (after saving but before measuring, or before saving),
    start it again, and get exactly what an uninterrupted run gives."""
    config = train_config()
    clean_root, broken_root = tmp_path / "clean", tmp_path / "broken"
    run_training(config, seed=0, results_root=clean_root)

    class Stop(Exception):
        pass

    real_measure, real_save = run.measure, run.save_checkpoint

    def measure_then_stop(session: run.Session, *args: Any) -> SampleMetricRow:
        if session.step == 5:
            raise Stop
        return real_measure(session, *args)

    def save_then_stop(session: run.Session, path: Path) -> None:
        if session.step == 5:
            raise Stop
        real_save(session, path)

    with monkeypatch.context() as patch:
        if where == "before_measuring":
            patch.setattr(run, "measure", measure_then_stop)
        else:
            patch.setattr(run, "save_checkpoint", save_then_stop)
        with pytest.raises(Stop):
            run_training(config, seed=0, results_root=broken_root)

    saved_5 = checkpoint_path(broken_root, config.run_id(0), 5).exists()
    assert saved_5 == (where == "before_measuring")
    outcome = run_training(config, seed=0, results_root=broken_root)
    assert outcome.steps_run == [5, 12] and outcome.steps_skipped == [1]

    clean, resumed = final_weights(clean_root, config), final_weights(broken_root, config)
    for name in clean:
        assert torch.equal(clean[name], resumed[name])
    assert metric_rows(clean_root) == metric_rows(broken_root)

    def score_rows(root: Path) -> list[ScoreErrorRow]:
        key = lambda row: (row.step, row.eval_set or "", row.noise_level)  # noqa: E731
        return sorted(read_table(root, ScoreErrorRow), key=key)

    assert score_rows(clean_root) == score_rows(broken_root)


def test_checkpoints_are_never_overwritten(tmp_path: Path) -> None:
    config = train_config()
    session = run.new_session(config, 0)
    path = tmp_path / "step.pt"
    run.save_checkpoint(session, path)
    with pytest.raises(FileExistsError):
        run.save_checkpoint(session, path)


def test_parts_without_the_new_column_read_back_as_missing(tmp_path: Path) -> None:
    """Rows stored before copy_baseline existed still read, with the column missing."""
    target = tmp_path / "tables" / "sample_metrics" / "old" / "step-1.parquet"
    target.parent.mkdir(parents=True)
    connection = duckdb.connect()
    connection.execute(
        "COPY (SELECT 'old' AS run_id, 1::BIGINT AS step, 0.5::DOUBLE AS copy_share, "
        "NULL::DOUBLE AS sliced_wasserstein, NULL::DOUBLE AS kl_estimate, "
        "NULL::DOUBLE AS dist_to_train, NULL::DOUBLE AS dist_to_true) "
        f"TO '{target}' (FORMAT PARQUET)"
    )
    connection.close()
    (old,) = read_table(tmp_path, SampleMetricRow)
    assert old.copy_share == 0.5 and old.copy_baseline is None

    new = SampleMetricRow(
        run_id="new",
        step=1,
        copy_share=0.25,
        copy_baseline=0.125,
        sliced_wasserstein=None,
        kl_estimate=None,
        dist_to_train=None,
        dist_to_true=None,
    )
    write_part(tmp_path, "new", "step-1", [new])
    rows = {row.run_id: row for row in read_table(tmp_path, SampleMetricRow)}
    assert rows["old"].copy_baseline is None and rows["new"].copy_baseline == 0.125


def test_plan_and_run_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(TRAIN_CONFIG))
    results = tmp_path / "results"
    base = [str(path), "--seed", "0", "--results-root", str(results)]

    assert cli.main(["plan", *base]) == 0
    printed = capsys.readouterr().out
    assert "Estimated run time" in printed and "Nothing was started" in printed
    assert "train, network width 16" in printed and "D-013" in printed
    assert not results.exists()

    assert cli.main(["run", *base]) == 0
    assert "3 checkpoints computed" in capsys.readouterr().out
    assert len(read_table(results, SampleMetricRow)) == 3


def test_log_uniform_time_draw_trains_differently(tmp_path: Path) -> None:
    config = train_config(time_draw={"kind": "log_uniform", "t_low": 0.001, "t_high": 3.0})
    assert config.run_id(0) != train_config().run_id(0)
    run_training(config, seed=0, results_root=tmp_path / "log")
    run_training(train_config(), seed=0, results_root=tmp_path / "ddpm")
    log_weights = final_weights(tmp_path / "log", config)
    ddpm_weights = final_weights(tmp_path / "ddpm", train_config())
    assert any(not torch.equal(log_weights[k], ddpm_weights[k]) for k in log_weights)


def test_estimate_scales_with_the_last_step() -> None:
    short = run.estimate_seconds(train_config(checkpoint_steps=[10]), 0)
    long = run.estimate_seconds(train_config(checkpoint_steps=[100_000]), 0)
    assert 0 < short < long
