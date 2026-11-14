import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from interlude.config import RunConfig, load_config

from .conftest import SMALL_CONFIG


def test_example_config_in_the_repository_is_valid() -> None:
    config = load_config(Path(__file__).parent.parent / "configs" / "fake.yaml")
    assert config.training_noise.mode == "fresh"
    assert config.data.mixture.dimension == 2


def test_run_id_changes_with_seed_and_with_any_setting(small_config: RunConfig) -> None:
    changed = copy.deepcopy(SMALL_CONFIG)
    changed["data"]["n"] = 33
    other = RunConfig.model_validate(changed)
    assert small_config.run_id(0) != small_config.run_id(1)
    assert small_config.config_hash() != other.config_hash()
    assert small_config.run_id(0) == RunConfig.model_validate(SMALL_CONFIG).run_id(0)


def test_unknown_keys_are_rejected() -> None:
    wrong = copy.deepcopy(SMALL_CONFIG)
    wrong["data"]["number_of_points"] = 10
    with pytest.raises(ValidationError):
        RunConfig.model_validate(wrong)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("process", "times", [0.1, -0.2]),
        ("experiment", "checkpoint_steps", [10, 1]),
        ("data", "n", 0),
    ],
)
def test_invalid_values_are_rejected(section: str, key: str, value: object) -> None:
    wrong = copy.deepcopy(SMALL_CONFIG)
    wrong[section][key] = value
    with pytest.raises(ValidationError):
        RunConfig.model_validate(wrong)


def test_weights_must_sum_to_one() -> None:
    wrong = copy.deepcopy(SMALL_CONFIG)
    wrong["data"]["mixture"]["weights"] = [0.5, 0.4]
    with pytest.raises(ValidationError):
        RunConfig.model_validate(wrong)


def test_fixed_noise_needs_a_number_of_draws() -> None:
    wrong = copy.deepcopy(SMALL_CONFIG)
    wrong["training_noise"] = {"mode": "fixed"}
    with pytest.raises(ValidationError):
        RunConfig.model_validate(wrong)
    right = copy.deepcopy(SMALL_CONFIG)
    right["training_noise"] = {"mode": "fixed", "draws_per_point": 8}
    assert RunConfig.model_validate(right).training_noise.draws_per_point == 8
