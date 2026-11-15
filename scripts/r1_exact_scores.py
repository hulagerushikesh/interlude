"""Reproduction R1: the copying score returns training points, the true score new ones.

Two commands:

    run    for every dimension and seed in the config, sample with the exact
           copying score and the exact true score, measure the copy share of
           each and of fresh draws from the data (the chance baseline, D-013),
           and store one JSON file per run under results/r1/. A stored run is
           never overwritten; running again skips it.
    table  read the stored files and print the numbers used in FINDINGS.md.

Nothing is trained. The whole config takes well under a minute.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from pydantic import BaseModel, ConfigDict

from interlude.data.draws import draw_training_set
from interlude.data.mixtures import GaussianMixture
from interlude.exact.scores import score_copying, score_true
from interlude.measure.copies import copy_share
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import denoise, sample_ode, time_grid
from interlude.seeding import generator_for

SCHEDULE = VPSchedule()
RESULTS = Path("results/r1")


class SamplerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_start: float
    t_end: float
    steps: int


class R1Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    run_kind: str
    dimensions: list[int]
    n: int
    seeds: list[int]
    samples: int
    sampler: SamplerSettings
    copy_threshold: float


def load_config(path: Path) -> R1Config:
    with path.open() as handle:
        return R1Config.model_validate(yaml.safe_load(handle))


def two_blobs(d: int) -> GaussianMixture:
    """Two equal round blobs at +(1, ..., 1) and -(1, ..., 1), unit variance.

    Bonnaire et al., appendix B, eq. (23).
    """
    centre = torch.ones(1, d, dtype=torch.float64)
    return GaussianMixture(
        weights=torch.tensor([0.5, 0.5], dtype=torch.float64),
        means=torch.cat([centre, -centre]),
        covariances=torch.eye(d, dtype=torch.float64).repeat(2, 1, 1),
    )


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def one_run(config: R1Config, d: int, seed: int) -> dict[str, object]:
    """Sample with both exact scores for one dimension and seed, and measure copies."""
    mixture = two_blobs(d)
    train = draw_training_set(mixture, config.n, seed)
    times = time_grid(config.sampler.t_start, config.sampler.t_end, config.sampler.steps)
    t0, t1 = config.sampler.t_start, config.sampler.t_end
    k = config.copy_threshold

    def copying(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_copying(x, train, SCHEDULE.a(t), SCHEDULE.s(t))

    def true(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_true(x, mixture, SCHEDULE.a(t), SCHEDULE.s(t))

    # Both samplers start from the noised distribution each score belongs to,
    # so that the start is exact and only the sampler's steps add error.
    g = generator_for(seed, "r1-copying-start")
    chosen = torch.randint(config.n, (config.samples,), generator=g)
    end = sample_ode(copying, SCHEDULE.noise(train[chosen], t0, g), times)
    from_copying = denoise(end, copying(end, t1), SCHEDULE.a(t1), SCHEDULE.s(t1))

    g = generator_for(seed, "r1-true-start")
    clean, _ = mixture.sample(config.samples, g)
    from_true = sample_ode(true, SCHEDULE.noise(clean, t0, g), times)

    fresh, _ = mixture.sample(config.samples, generator_for(seed, "r1-fresh"))

    nearest = torch.cdist(from_copying, train).min(dim=1)
    return {
        "name": config.name,
        "run_kind": config.run_kind,
        "d": d,
        "n": config.n,
        "seed": seed,
        "samples": config.samples,
        "copy_threshold": k,
        "copy_share_copying_score": copy_share(from_copying, train, k),
        "copy_share_true_score": copy_share(from_true, train, k),
        "copy_share_fresh_draws": copy_share(fresh, train, k),
        "chance_rate_formula": k**d,
        "copying_largest_distance_to_training_point": nearest.values.max().item(),
        "copying_training_points_reached": int(nearest.indices.unique().numel()),
        "git_commit": git_commit(),
    }


def run(config: R1Config) -> None:
    jobs = [(d, seed) for d in config.dimensions for seed in config.seeds]
    minutes = math.ceil(len(jobs) * 5 / 60)
    print(f"Estimated run time: about {minutes} minute(s) for {len(jobs)} runs")
    for d, seed in jobs:
        path = RESULTS / config.name / f"d{d}_seed{seed}.json"
        if path.exists():
            print(f"{path} exists; skipped (stored runs are never overwritten)")
            continue
        started = time.perf_counter()
        row = one_run(config, d, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, indent=2) + "\n")
        print(f"{path} written in {time.perf_counter() - started:.1f} s")


def table(config: R1Config) -> None:
    """Print every stored run, one line each, then the spread across seeds."""
    rows = []
    for d in config.dimensions:
        for seed in config.seeds:
            path = RESULTS / config.name / f"d{d}_seed{seed}.json"
            if not path.exists():
                sys.exit(f"missing {path}: run the 'run' command first")
            rows.append(json.loads(path.read_text()))
    print("d  seed  copying  true    fresh   k^d     largest_dist  reached")
    for r in rows:
        print(
            f"{r['d']:<2} {r['seed']:<5} {r['copy_share_copying_score']:<8.4f}"
            f" {r['copy_share_true_score']:<7.4f} {r['copy_share_fresh_draws']:<7.4f}"
            f" {r['chance_rate_formula']:<7.5f}"
            f" {r['copying_largest_distance_to_training_point']:<13.2e}"
            f" {r['copying_training_points_reached']}/{r['n']}"
        )
    for d in config.dimensions:
        mine = [r for r in rows if r["d"] == d]
        for key in ("copy_share_copying_score", "copy_share_true_score", "copy_share_fresh_draws"):
            values = [r[key] for r in mine]
            spread = f"min {min(values):.4f}, max {max(values):.4f}"
            print(f"d={d} {key}: {spread} over {len(values)} seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduction R1 with the exact scores.")
    parser.add_argument("command", choices=["run", "table"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    run(config) if args.command == "run" else table(config)


if __name__ == "__main__":
    main()
