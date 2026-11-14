from pathlib import Path

import pytest
import yaml

from interlude.config import RunConfig

SMALL_CONFIG = {
    "name": "fake-test",
    "run_kind": "exploratory",
    "data": {
        "n": 32,
        "mixture": {
            "kind": "gaussian_mixture",
            "weights": [0.5, 0.5],
            "means": [[-2.0, 0.0], [2.0, 0.0]],
            "stds": [0.5, 0.5],
        },
    },
    "process": {"kind": "vp", "times": [0.05, 0.5]},
    "experiment": {
        "kind": "fake",
        "checkpoint_steps": [1, 10, 100],
        "width_start": 0.4,
        "eval_points": 64,
    },
}


@pytest.fixture
def small_config() -> RunConfig:
    return RunConfig.model_validate(SMALL_CONFIG)


@pytest.fixture
def small_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(SMALL_CONFIG))
    return path
