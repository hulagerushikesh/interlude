"""Tests for R-009: Adam, continuing a stored run, resampling one, and unchanged run ids."""

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError

from interlude import cli
from interlude.config import RunConfig, load_config
from interlude.store.records import RunRow, SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train import run
from interlude.train.run import checkpoint_path, run_training

from .test_train_run import TRAIN_CONFIG, snapshot

ADAM = {"kind": "adam", "learning_rate": 0.001}
SGD = TRAIN_CONFIG["experiment"]["optimiser"]
STOCHASTIC = {"kind": "stochastic", "t_start": 3.0, "t_end": 0.001, "steps": 12}

# Worked out on 17 Dec 2026, before R-009 changed config.py. A stored run is
# found by its hash, so none of these may ever change.
STORED_HASHES = {
    "c1_d16_n1536.yaml": "a4fae8abc3fe",
    "c1_d16_n192.yaml": "b99f3756cabb",
    "c1_d16_n384.yaml": "7244fd662cc5",
    "c1_d16_n768.yaml": "f1345d091237",
    "c1_pilot_d16_n384.yaml": "04ca2451883a",
    "fake.yaml": "a8afa2c3a08f",
    "r2_check_n1024.yaml": "e74d14557bff",
    "r2_check_n1024_meanloss.yaml": "472245783cd7",
    "r2_early_n1024.yaml": "cc7cdc7923c1",
    "r2_early_n2048.yaml": "c190e0b289b6",
    "r2_early_n256.yaml": "bb325b298f8c",
    "r2_early_n512.yaml": "988480df5782",
    "r2_pilot_n128.yaml": "c434f8bad8dc",
    "r2_pilot_n256.yaml": "b84b32d0c7a3",
    "r2_stage2_n1024.yaml": "94c4bfc5b4ac",
    "r2_stage2_n2048.yaml": "60af9a337e07",
    "r2_stage2_n256.yaml": "168a7066b352",
    "r2_stage2_n512.yaml": "e472de85310d",
    "r2_stage2g_n1024.yaml": "25051a072677",
    "r2_stage2g_n2048.yaml": "9847eb9dd8de",
    "r2_stage2g_n256.yaml": "57d1ef5c8e28",
    "r2_stage2g_n512.yaml": "0135008dd813",
    "r2_wobble_n512.yaml": "ee2adbf82182",
}


def raw_config(name: str, steps: list[int], **experiment: Any) -> dict[str, Any]:
    raw = copy.deepcopy(TRAIN_CONFIG)
    raw["name"] = name
    raw["experiment"].update(experiment, checkpoint_steps=steps)
    return raw


def stored_parent(tmp_path: Path, steps: list[int], **experiment: Any) -> tuple[Path, RunConfig]:
    """Write a parent config to disk, as a `source` needs, and return it loaded."""
    path = tmp_path / "parent.yaml"
    path.write_text(yaml.safe_dump(raw_config("parent", steps, **experiment)))
    return path, load_config(path)


def child(raw: dict[str, Any], kind: str, parent: tuple[Path, RunConfig], **more: Any) -> RunConfig:
    path, config = parent
    source = {"kind": kind, "config": str(path), "config_hash": config.config_hash(), **more}
    return RunConfig.model_validate({**raw, "source": source})


def metrics(root: Path, run_id: str) -> dict[int, SampleMetricRow]:
    return {
        r.step: r.model_copy(update={"run_id": "-"})
        for r in read_table(root, SampleMetricRow)
        if r.run_id == run_id
    }


def scores(root: Path, run_id: str, step: int) -> list[ScoreErrorRow]:
    rows = [r for r in read_table(root, ScoreErrorRow) if r.run_id == run_id and r.step == step]
    rows.sort(key=lambda r: (r.eval_set or "", r.noise_level))
    return [r.model_copy(update={"run_id": "-"}) for r in rows]


def test_stored_run_ids_have_not_changed() -> None:
    folder = Path(__file__).parent.parent / "configs"
    for name, expected in STORED_HASHES.items():
        assert load_config(folder / name).config_hash() == expected, name


def test_adam_matches_the_textbook_update() -> None:
    """One step by hand: after one step Adam moves every weight by lr * g / (|g| + eps)."""
    config = RunConfig.model_validate(raw_config("adam", [1], optimiser=ADAM))
    session = run.new_session(config, 0)
    before = [p.detach().clone() for p in session.model.parameters()]
    session.model(torch.ones(3, 2, dtype=torch.float64), torch.full((3,), 0.5)).sum().backward()
    grads = [p.grad.clone() for p in session.model.parameters() if p.grad is not None]
    session.optimiser.step()
    assert len(grads) == len(before)
    for p, old, g in zip(session.model.parameters(), before, grads, strict=True):
        assert torch.allclose(p, old - 0.001 * g / (g.abs() + 1e-8), rtol=0, atol=1e-12)


def test_optimiser_settings_do_not_mix() -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw_config("x", [1], optimiser={**ADAM, "momentum": 0.9}))
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw_config("x", [1], optimiser={**SGD, "beta1": 0.9}))


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("optimiser", [SGD, ADAM], ids=["sgd", "adam"])
def test_continued_run_equals_one_long_run(
    tmp_path: Path, optimiser: dict[str, Any], precision: str
) -> None:
    """R-009 (a) and (c): stop at 5, carry on as a new run, and get the long run's numbers.

    This also shows that Adam's state survives being saved and loaded.
    """
    same = {"optimiser": optimiser, "precision": precision}
    parent = stored_parent(tmp_path, [2, 5], **same)
    long = RunConfig.model_validate(raw_config("long", [2, 5, 9, 14], **same))
    more = child(raw_config("more", [9, 14], **same), "continue", parent, step=5)
    root = tmp_path / "results"
    run_training(parent[1], 0, root)
    untouched = snapshot(root)
    run_training(long, 0, root)
    outcome = run_training(more, 0, root)
    assert outcome.steps_run == [9, 14]

    for step in (9, 14):
        a, b = (
            torch.load(checkpoint_path(root, c.run_id(0), step), weights_only=True)
            for c in (long, more)
        )
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
        assert torch.equal(a["noise"], b["noise"])
        assert scores(root, long.run_id(0), step) == scores(root, more.run_id(0), step)
        # Which checkpoints get a KL depends on a run's own list, so leave it out.
        x, y = (
            metrics(root, c.run_id(0))[step].model_copy(update={"kl_estimate": None})
            for c in (long, more)
        )
        assert x == y

    after = snapshot(root)
    assert all(after[name] == stamp for name, stamp in untouched.items())
    rows = {r.run_id: r for r in read_table(root, RunRow)}
    assert rows[more.run_id(0)].source == f"continues {parent[1].run_id(0)} from step 5"
    assert rows[long.run_id(0)].source is None
    assert run_training(more, 0, root).status == "already_complete"


def test_interrupted_continued_run_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = stored_parent(tmp_path, [5], optimiser=ADAM)
    more = child(raw_config("more", [9, 14], optimiser=ADAM), "continue", parent, step=5)
    clean, broken = tmp_path / "clean", tmp_path / "broken"
    for root in (clean, broken):
        run_training(parent[1], 0, root)
    run_training(more, 0, clean)

    real_save = run.save_checkpoint

    def stop_at_14(session: run.Session, path: Path) -> None:
        if session.step == 14:
            raise KeyboardInterrupt
        real_save(session, path)

    with monkeypatch.context() as patch:
        patch.setattr(run, "save_checkpoint", stop_at_14)
        with pytest.raises(KeyboardInterrupt):
            run_training(more, 0, broken)
    run_training(more, 0, broken)
    assert metrics(clean, more.run_id(0)) == metrics(broken, more.run_id(0))


def test_resampling_with_the_same_sampler_repeats_the_stored_numbers(tmp_path: Path) -> None:
    parent = stored_parent(tmp_path, [1, 5, 12])
    again = child(raw_config("again", [1, 12]), "resample", parent)
    root = tmp_path / "results"
    run_training(parent[1], 0, root)
    assert run_training(again, 0, root).steps_run == [1, 12]
    stored, new = metrics(root, parent[1].run_id(0)), metrics(root, again.run_id(0))
    assert new == {step: stored[step] for step in (1, 12)}
    assert not (root / "checkpoints" / again.run_id(0)).exists()
    assert run_training(again, 0, root).status == "already_complete"


def test_resampling_with_the_stochastic_sampler(tmp_path: Path) -> None:
    parent = stored_parent(tmp_path, [1, 5])
    other = child(raw_config("other", [1, 5], sampler=STOCHASTIC), "resample", parent)
    root = tmp_path / "results"
    run_training(parent[1], 0, root)
    run_training(other, 0, root)
    stored, new = metrics(root, parent[1].run_id(0)), metrics(root, other.run_id(0))
    for step in (1, 5):
        assert new[step].kl_estimate is None
        assert new[step].sliced_wasserstein != stored[step].sliced_wasserstein
        assert new[step].sw_floor == stored[step].sw_floor


def test_training_with_the_stochastic_sampler_gives_the_same_network(tmp_path: Path) -> None:
    ode = RunConfig.model_validate(raw_config("ode", [3]))
    other = RunConfig.model_validate(raw_config("other", [3], sampler=STOCHASTIC))
    for config in (ode, other):
        run_training(config, 0, tmp_path)
    a, b = (
        torch.load(checkpoint_path(tmp_path, c.run_id(0), 3), weights_only=True)["model"]
        for c in (ode, other)
    )
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_source_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    parent = stored_parent(tmp_path, [2, 5])

    def refused(raw: dict[str, Any], kind: str, message: str, **more: Any) -> None:
        with pytest.raises(ValueError, match=message):
            run.source_run_id(child(raw, kind, parent, **more), 0)

    refused(raw_config("a", [9], width=8), "continue", "settings differ", step=5)
    refused(raw_config("b", [9], optimiser=ADAM), "continue", "settings differ", step=5)
    refused(raw_config("c", [9], sampler=STOCHASTIC), "continue", "settings differ", step=5)
    other_data = raw_config("d", [9])
    other_data["data"]["n"] = 18
    refused(other_data, "continue", "settings differ", step=5)
    refused(raw_config("e", [9]), "continue", "not checkpoints", step=4)
    refused(raw_config("f", [2, 4]), "resample", "not checkpoints")
    refused(raw_config("g", [5]), "continue", "later than the step", step=5)

    good = child(raw_config("h", [9]), "continue", parent, step=5)
    parent[0].write_text(yaml.safe_dump(raw_config("parent", [2, 5, 6])))
    with pytest.raises(ValueError, match="now has hash"):
        run.source_run_id(good, 0)


def test_plan_names_the_source_and_charges_only_new_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parent = stored_parent(tmp_path, [100_000], optimiser=ADAM)
    raw = raw_config("more", [100_010], optimiser=ADAM)
    more = child(raw, "continue", parent, step=100_000)
    whole = RunConfig.model_validate(raw)
    assert run.estimate_seconds(more, 0) < run.estimate_seconds(whole, 0) / 2

    path = tmp_path / "more.yaml"
    path.write_text(yaml.safe_dump(more.model_dump(mode="json")))
    assert cli.main(["plan", str(path), "--seed", "0", "--results-root", str(tmp_path / "r")]) == 0
    printed = capsys.readouterr().out
    assert "adam lr=0.001" in printed
    assert f"continues {parent[1].run_id(0)} from step 100000" in printed
