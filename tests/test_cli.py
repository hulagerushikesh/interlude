from pathlib import Path

import pytest

from interlude import cli
from interlude.fake import fake_root
from interlude.store.records import RunRow
from interlude.store.tables import read_table


def test_plan_prints_an_estimate_and_starts_nothing(
    tmp_path: Path, small_config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results"
    code = cli.main(["plan", str(small_config_path), "--seed", "0", "--results-root", str(results)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "Estimated run time" in printed and "Nothing was started" in printed
    assert "fake-test-" in printed and "exploratory" in printed and "fresh" in printed
    assert not results.exists()


def test_run_then_run_again(
    tmp_path: Path, small_config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results"
    arguments = ["run", str(small_config_path), "--seed", "0", "--results-root", str(results)]
    assert cli.main(arguments) == 0
    first = capsys.readouterr().out
    assert "Estimated run time" in first and "3 checkpoints computed" in first
    assert len(read_table(fake_root(results), RunRow)) == 1

    assert cli.main(arguments) == 0
    assert "already complete" in capsys.readouterr().out
    assert len(read_table(fake_root(results), RunRow)) == 1


def test_a_long_run_is_refused_without_approval(
    tmp_path: Path,
    small_config_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli.fake, "estimate_seconds", lambda config, seed: 3 * 3600.0)
    results = tmp_path / "results"
    arguments = ["run", str(small_config_path), "--seed", "0", "--results-root", str(results)]
    assert cli.main(arguments) == 2
    captured = capsys.readouterr()
    assert "about 3.0 hours" in captured.out and "Refusing to start" in captured.err
    assert not results.exists()

    assert cli.main([*arguments, "--approve-long-run"]) == 0
    assert results.exists()


def test_seed_is_required(small_config_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["plan", str(small_config_path)])


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.2, "under 1 second"),
        (45.0, "about 45 seconds"),
        (600.0, "about 10 minutes"),
        (9000.0, "about 2.5 hours"),
    ],
)
def test_durations_are_printed_in_plain_units(seconds: float, text: str) -> None:
    assert cli.format_duration(seconds) == text
