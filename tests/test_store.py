from pathlib import Path

import pytest

from interlude.store.records import (
    ALL_TABLES,
    CheckpointRow,
    Row,
    RunRow,
    SampleMetricRow,
    ScoreErrorRow,
    TimescaleRow,
)
from interlude.store.tables import read_table, write_part

EXAMPLES: dict[type[Row], list[Row]] = {
    RunRow: [
        RunRow(
            run_id="r1",
            config_hash="abc123",
            seed=0,
            data_kind="gaussian_mixture",
            d=2,
            n=64,
            model_params=0,
            optimiser="none",
            kind="exploratory",
            started_at="2026-11-14T10:00:00+00:00",
            git_commit="uncommitted",
        )
    ],
    CheckpointRow: [CheckpointRow(run_id="r1", step=10, path="results/it's here/step.pt")],
    ScoreErrorRow: [
        ScoreErrorRow(
            run_id="r1",
            step=10,
            noise_level=0.1,
            err_true=0.25,
            err_copy=1.5,
            best_width=0.3,
            err_after_fit=None,
        ),
        ScoreErrorRow(
            run_id="r1",
            step=10,
            noise_level=0.5,
            err_true=1e-12,
            err_copy=2.0,
            best_width=None,
            err_after_fit=None,
        ),
    ],
    SampleMetricRow: [
        SampleMetricRow(
            run_id="r1",
            step=10,
            copy_share=None,
            sliced_wasserstein=0.1,
            kl_estimate=None,
            dist_to_train=0.2,
            dist_to_true=None,
        )
    ],
    TimescaleRow: [
        TimescaleRow(run_id="r1", generalisation_step=None, memorisation_step=1000, method="test")
    ],
}


def test_examples_cover_every_table() -> None:
    assert set(EXAMPLES) == set(ALL_TABLES)


@pytest.mark.parametrize("row_type", ALL_TABLES)
def test_rows_survive_a_round_trip(tmp_path: Path, row_type: type[Row]) -> None:
    rows = EXAMPLES[row_type]
    write_part(tmp_path, "r1", "part-a", rows)
    assert read_table(tmp_path, row_type) == rows


def test_parts_from_several_runs_are_read_together(tmp_path: Path) -> None:
    write_part(tmp_path, "r1", "step-1", [CheckpointRow(run_id="r1", step=1, path="a")])
    write_part(tmp_path, "r1", "step-2", [CheckpointRow(run_id="r1", step=2, path="b")])
    write_part(tmp_path, "r2", "step-1", [CheckpointRow(run_id="r2", step=1, path="c")])
    stored = read_table(tmp_path, CheckpointRow)
    assert sorted((row.run_id, row.step) for row in stored) == [("r1", 1), ("r1", 2), ("r2", 1)]


def test_an_existing_part_is_never_overwritten(tmp_path: Path) -> None:
    rows = EXAMPLES[CheckpointRow]
    write_part(tmp_path, "r1", "part-a", rows)
    with pytest.raises(FileExistsError):
        write_part(tmp_path, "r1", "part-a", rows)
    assert read_table(tmp_path, CheckpointRow) == rows


def test_an_empty_part_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_part(tmp_path, "r1", "part-a", [])


def test_rows_of_different_tables_cannot_share_a_part(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        write_part(tmp_path, "r1", "part-a", [*EXAMPLES[CheckpointRow], *EXAMPLES[TimescaleRow]])


def test_reading_an_empty_store_gives_no_rows(tmp_path: Path) -> None:
    assert read_table(tmp_path, RunRow) == []


def test_no_temporary_files_are_left_behind(tmp_path: Path) -> None:
    write_part(tmp_path, "r1", "part-a", EXAMPLES[RunRow])
    assert not list(tmp_path.rglob("*.tmp"))
