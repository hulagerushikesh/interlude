"""How fast does training run on this machine?

Times the training loop for a few seconds per setting and reports steps per
second. Nothing is saved and nothing here is a result: the trained weights are
thrown away. The point is to size real experiments before starting them.

The settings match the synthetic experiment of Bonnaire et al., appendix B
(two blobs in d = 8, the paper's network of 102,024 parameters, its 1,000-step
time draw, the whole training set at every step, momentum 0.95, learning rate
0.006), as recorded in
RELATED_WORK.md entry B1, because that is the run reproduction R2 has to fit.
"""

import time
from dataclasses import dataclass

import torch

from interlude.data.mixtures import GaussianMixture
from interlude.models.mlp import build_score_net, count_parameters
from interlude.seeding import generator_for
from interlude.train.loop import train, training_times

D = 8
PRECISIONS = {"single": torch.float32, "double": torch.float64}


@dataclass(frozen=True)
class Timing:
    n: int
    precision: str
    steps: int
    seconds: float

    @property
    def steps_per_second(self) -> float:
        return self.steps / self.seconds


def two_blobs() -> GaussianMixture:
    centre = torch.ones(1, D, dtype=torch.float64)
    return GaussianMixture(
        weights=torch.tensor([0.5, 0.5], dtype=torch.float64),
        means=torch.cat([centre, -centre]),
        covariances=torch.eye(D, dtype=torch.float64).repeat(2, 1, 1),
    )


class Trainer:
    """A network, its data and its optimiser, ready to be stepped and timed."""

    def __init__(self, n: int, precision: str, width: int = 128, blocks: int = 3) -> None:
        dtype = PRECISIONS[precision]
        self.n, self.precision = n, precision
        self.train_set, _ = two_blobs().sample(n, generator_for(0, "bench-train"))
        self.model = build_score_net(
            D, generator_for(0, "bench-init"), width=width, blocks=blocks, dtype=dtype
        )
        self.optimiser = torch.optim.SGD(self.model.parameters(), lr=0.006, momentum=0.95)
        self.generator = generator_for(0, "bench-noise")
        self.grid = training_times()
        self.parameters = count_parameters(self.model)

    def run_for(self, seconds: float, chunk: int = 20) -> Timing:
        """Train in chunks of `chunk` steps until `seconds` have passed."""
        steps = 0
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            train(self.model, self.train_set, self.optimiser, chunk, self.generator, self.grid)
            steps += chunk
        return Timing(self.n, self.precision, steps, time.perf_counter() - started)


def quick(sizes: list[int], seconds: float) -> list[Timing]:
    """Time each training-set size in both precisions, after a short warm-up."""
    timings = []
    for n in sizes:
        for precision in PRECISIONS:
            trainer = Trainer(n, precision)
            trainer.run_for(min(1.0, seconds / 5))  # warm-up, not counted
            timings.append(trainer.run_for(seconds))
    return timings


def sustained(n: int, precision: str, minutes: int) -> list[Timing]:
    """Time one setting minute by minute, to see whether the machine slows as it warms up."""
    trainer = Trainer(n, precision)
    return [trainer.run_for(60.0) for _ in range(minutes)]
