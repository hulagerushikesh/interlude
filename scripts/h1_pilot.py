"""H1 pilot (H1_PLAN.md, section 4, step 1): blur family and baseline on stored runs.

Exploratory. Reads stored checkpoints only; trains nothing. For every stored
checkpoint of one run, at the 16 measured times and on the three fixed
evaluation sets of D-018 (noised training points, noised fresh points, points
along the sampler's path), it compares the network's score with:

  baseline  true + lam (copying - true), lam fitted by least squares. The best
            lam is the ratio of sums that defines rho (derived: setting the
            derivative of sum |net - true - lam (copy - true)|^2 to zero).
  blur      the score of the training set blurred by N(0, h^2 I), family 1
            (`score_smoothed`, B7 eq. 8); h fitted by least squares over
            log h in [log 1e-4, log 10] (bounded scalar search, step 1e-3 in
            log h). h -> 0 is the copying score.

For each it records the unexplained share

  u = sum_j |net - family|^2 / sum_j |net - true|^2,

the part of the network's departure from the true score that the family's
best fit leaves over (0: the family describes the network; 1: it explains
nothing beyond the true score). Also B6 eq. 28's measure for the blur family,
sum |net - blur|^2 / sum |net|^2, and the copying-versus-true gap (D-018), which
sets the informative band once that is defined. A fitted h at either end of
its range is flagged.

Writes one CSV per run under results/tables/h1/pilot/ and never overwrites
one: a run whose file exists is skipped, so the pilot resumes run by run.

    uv run python scripts/h1_pilot.py configs/r2_stage2g_n256.yaml --seed 0
"""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from scipy.optimize import minimize_scalar

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.scores import score_copying, score_smoothed, score_true
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import sample_ode_keeping
from interlude.train.run import (
    build_fixtures,
    checkpoint_path,
    experiment_of,
    load_checkpoint,
    measured_times,
    new_session,
    sampler_grid,
)

LOG_H_LOW = math.log(1e-4)
LOG_H_HIGH = math.log(10.0)
COLUMNS = [
    "run_id",
    "n",
    "seed",
    "step",
    "noise_level",
    "eval_set",
    "gap",
    "lam",
    "u_baseline",
    "h_blur",
    "h_at_edge",
    "u_blur",
    "b6_blur",
]


def squared(x: torch.Tensor) -> float:
    return x.pow(2).sum().item()


def fit_blur(
    net: torch.Tensor, x: torch.Tensor, train: torch.Tensor, a: float, s: float
) -> tuple[float, float]:
    """Least-squares blur width h and its leftover sum of squares."""

    def leftover(log_h: float) -> float:
        return squared(net - score_smoothed(x, train, a, s, math.exp(log_h)))

    best = minimize_scalar(
        leftover, bounds=(LOG_H_LOW, LOG_H_HIGH), method="bounded", options={"xatol": 1e-3}
    )
    log_h = float(best.x)
    return math.exp(log_h), leftover(log_h)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/h1/pilot"))
    parser.add_argument(
        "--max-checkpoints", type=int, default=None, help="smoke test only: stop after this many"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = experiment_of(config)
    run_id = config.run_id(args.seed)
    out = args.out / f"{run_id}.csv"
    if out.exists():
        print(f"{out} exists; skipped (results are never overwritten)")
        return

    mixture = mixture_from_config(config.data.mixture)
    dataset = args.results / "datasets" / run_id / "train.npy"
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} missing: this run is not stored")
    train = load_or_draw_training_set(dataset, mixture, config.data.n, args.seed, config.data.split)
    fixtures = build_fixtures(experiment, mixture, train, args.seed)
    schedule = VPSchedule()
    times = measured_times(experiment)
    steps = experiment.checkpoint_steps[: args.max_checkpoints]

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for step in steps:
        session = new_session(config, args.seed)
        load_checkpoint(session, checkpoint_path(args.results, run_id, step))
        network = network_score(session.model, schedule)
        _, path = sample_ode_keeping(
            network, fixtures.path_start, sampler_grid(experiment), keep=times
        )
        for name in ("train", "fresh", "path"):
            for t in times:
                x = path[t] if name == "path" else fixtures.eval_sets[name].at(t)
                a, s = schedule.a(t), schedule.s(t)
                net = network(x, t)
                true = score_true(x, mixture, a, s)
                copy = score_copying(x, train, a, s)
                towards = copy - true
                spread = squared(towards)
                off_true = squared(net - true)
                lam = ((net - true) * towards).sum().item() / spread if spread > 0 else None
                u_base = (
                    squared(net - true - lam * towards) / off_true
                    if lam is not None and off_true > 0
                    else None
                )
                h, left = fit_blur(net, x, train, a, s)
                at_edge = min(abs(math.log(h) - LOG_H_LOW), abs(math.log(h) - LOG_H_HIGH)) < 0.01
                rows.append(
                    {
                        "run_id": run_id,
                        "n": config.data.n,
                        "seed": args.seed,
                        "step": step,
                        "noise_level": t,
                        "eval_set": name,
                        "gap": s**2 * spread / (x.shape[0] * x.shape[1]),
                        "lam": lam,
                        "u_baseline": u_base,
                        "h_blur": h,
                        "h_at_edge": at_edge,
                        "u_blur": left / off_true if off_true > 0 else None,
                        "b6_blur": left / squared(net),
                    }
                )
        print(f"  step {step:,}: done, {time.perf_counter() - started:,.0f} s so far", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.rename(out)
    print(f"{run_id}: {len(steps)} checkpoints, {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
