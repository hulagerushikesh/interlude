from pathlib import Path

import pytest

from interlude import fake
from interlude.config import RunConfig
from interlude.fake import estimate_seconds, fake_root, run_fake
from interlude.store.records import (
    ALL_TABLES,
    CheckpointRow,
    RunRow,
    SampleMetricRow,
    ScoreErrorRow,
    TimescaleRow,
)
from interlude.store.tables import read_table


def snapshot(root: Path) -> dict[str, int]:
    """Every file under root with its last-modified time."""
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_fake_run_writes_rows_to_every_table(tmp_path: Path, small_config: RunConfig) -> None:
    outcome = run_fake(small_config, seed=0, results_root=tmp_path)
    root = fake_root(tmp_path)
    steps = small_config.experiment.checkpoint_steps
    times = small_config.process.times

    assert outcome.status == "completed" and outcome.steps_run == steps
    for row_type in ALL_TABLES:
        assert read_table(root, row_type), f"no rows in {row_type.table}"
    assert len(read_table(root, RunRow)) == 1
    assert len(read_table(root, CheckpointRow)) == len(steps)
    assert len(read_table(root, ScoreErrorRow)) == len(steps) * len(times)
    assert len(read_table(root, SampleMetricRow)) == len(steps)
    assert len(read_table(root, TimescaleRow)) == 1
    for row in read_table(root, CheckpointRow):
        assert Path(row.path).exists()


def test_fake_numbers_are_what_the_construction_implies(
    tmp_path: Path, small_config: RunConfig
) -> None:
    run_fake(small_config, seed=0, results_root=tmp_path)
    root = fake_root(tmp_path)
    last_step = small_config.experiment.checkpoint_steps[-1]

    errors = read_table(root, ScoreErrorRow)
    # The last checkpoint pretends to be the copying score exactly.
    for row in errors:
        if row.step == last_step:
            assert row.best_width == 0.0
            assert row.err_copy == pytest.approx(0.0, abs=1e-18)
    # Blur width falls from width_start to zero.
    widths = sorted({(row.step, row.best_width) for row in errors})
    assert [w for _, w in widths] == pytest.approx([0.4, 0.2, 0.0])
    # Blurred training points sit further from the training set than exact copies.
    distance = {row.step: row.dist_to_train for row in read_table(root, SampleMetricRow)}
    assert distance[last_step] == pytest.approx(0.0, abs=1e-12)
    first = distance[small_config.experiment.checkpoint_steps[0]]
    assert first is not None and first > 0.0


def test_fake_run_is_written_apart_from_real_results(
    tmp_path: Path, small_config: RunConfig
) -> None:
    run_fake(small_config, seed=0, results_root=tmp_path)
    assert not (tmp_path / "tables").exists()
    assert (tmp_path / "fake" / "tables").exists()


def test_a_finished_run_is_not_run_again(tmp_path: Path, small_config: RunConfig) -> None:
    run_fake(small_config, seed=0, results_root=tmp_path)
    before = snapshot(tmp_path)
    outcome = run_fake(small_config, seed=0, results_root=tmp_path)
    assert outcome.status == "already_complete" and outcome.steps_run == []
    assert snapshot(tmp_path) == before


def test_an_interrupted_run_resumes_where_it_stopped(
    tmp_path: Path, small_config: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = small_config.experiment.checkpoint_steps
    real_compute_step = fake.compute_step

    def fail_on_second_step(config, seed, run_id, step, mixture, train):
        if step == steps[1]:
            raise KeyboardInterrupt
        return real_compute_step(config, seed, run_id, step, mixture, train)

    monkeypatch.setattr(fake, "compute_step", fail_on_second_step)
    with pytest.raises(KeyboardInterrupt):
        run_fake(small_config, seed=0, results_root=tmp_path)
    before = snapshot(tmp_path)
    assert not read_table(fake_root(tmp_path), TimescaleRow)

    monkeypatch.setattr(fake, "compute_step", real_compute_step)
    outcome = run_fake(small_config, seed=0, results_root=tmp_path)
    assert outcome.status == "completed"
    assert outcome.steps_skipped == steps[:1] and outcome.steps_run == steps[1:]
    after = snapshot(tmp_path)
    # Nothing written before the interruption was touched.
    assert all(after[name] == modified for name, modified in before.items())


def test_resumed_and_uninterrupted_runs_agree(
    tmp_path: Path, small_config: RunConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = small_config.experiment.checkpoint_steps
    real_compute_step = fake.compute_step

    def fail_on_last_step(config, seed, run_id, step, mixture, train):
        if step == steps[-1]:
            raise KeyboardInterrupt
        return real_compute_step(config, seed, run_id, step, mixture, train)

    interrupted, straight = tmp_path / "interrupted", tmp_path / "straight"
    monkeypatch.setattr(fake, "compute_step", fail_on_last_step)
    with pytest.raises(KeyboardInterrupt):
        run_fake(small_config, seed=0, results_root=interrupted)
    monkeypatch.setattr(fake, "compute_step", real_compute_step)
    run_fake(small_config, seed=0, results_root=interrupted)
    run_fake(small_config, seed=0, results_root=straight)

    def key(row: ScoreErrorRow) -> tuple[int, float]:
        return (row.step, row.noise_level)

    assert sorted(read_table(fake_root(interrupted), ScoreErrorRow), key=key) == sorted(
        read_table(fake_root(straight), ScoreErrorRow), key=key
    )


def test_different_seeds_are_different_runs(tmp_path: Path, small_config: RunConfig) -> None:
    run_fake(small_config, seed=0, results_root=tmp_path)
    run_fake(small_config, seed=1, results_root=tmp_path)
    runs = read_table(fake_root(tmp_path), RunRow)
    assert sorted(row.seed for row in runs) == [0, 1]
    assert len({row.run_id for row in runs}) == 2


def test_estimate_writes_nothing_and_is_small(tmp_path: Path, small_config: RunConfig) -> None:
    seconds = estimate_seconds(small_config, seed=0)
    assert 0.0 < seconds < 30.0
    assert not list(tmp_path.iterdir())
