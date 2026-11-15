"""Training sets: drawn once per seed and stored (spec section 4.1)."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch

from interlude.data.mixtures import GaussianMixture
from interlude.seeding import generator_for

Split = Literal["random", "equal"]


def draw_training_set(
    mixture: GaussianMixture, n: int, seed: int, split: Split = "random"
) -> torch.Tensor:
    """Draw the n training points for this seed. Same inputs always give the same points.

    split "equal" gives exactly n / K points per component (D-020).
    """
    generator = generator_for(seed, "training-set")
    if split == "equal":
        return mixture.sample_equal(n, generator)[0]
    return mixture.sample(n, generator)[0]


def load_or_draw_training_set(
    path: Path, mixture: GaussianMixture, n: int, seed: int, split: Split = "random"
) -> torch.Tensor:
    """Return the stored training set at `path`, drawing and storing it first if absent.

    A stored set is never overwritten. If it does not match what this seed
    would draw, something changed underneath the run, and we stop.
    """
    drawn = draw_training_set(mixture, n, seed, split)
    if path.exists():
        stored = torch.from_numpy(np.load(path))
        if stored.shape != drawn.shape or not torch.equal(stored, drawn):
            raise RuntimeError(
                f"stored training set at {path} differs from what seed {seed} draws; "
                "the config or the code changed after this run started"
            )
        return stored
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, drawn.numpy())
    return drawn
