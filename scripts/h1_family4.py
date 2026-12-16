"""H1, family 4 on stored runs (H1_PLAN.md, section 4, step 2, seed 0 first).

Exploratory. Reads stored checkpoints only; trains nothing. Same checkpoints,
16 measured times and three evaluation sets as `h1_pilot.py`. For each, it
compares the network's score with family 4, the score of a K-component mixture
fitted to the training set by k-means (`fit_mixture`, `score_fitted_mixture`;
B6 section 4.4 and appendix A.5, VP form and tests in R-008, choices in D-027),
for every K in `mixture_sizes(n)` (1, 2, 4, ... below n, then n). K = n is the
copying score. The mixtures are fitted once per run, from the run's seed.

For each K it records the unexplained share

  u_K = sum_j |net - family_K|^2 / sum_j |net - true|^2,

and the best K (the smallest u_K; K is a whole number, so this is the fit),
with B6 eq. 28's measure at that K. The baseline is in the pilot's tables.

Writes one CSV per run under results/tables/h1/family4/ and never overwrites
one: a run whose file exists is skipped.

    uv run python scripts/h1_family4.py configs/r2_stage2g_n256.yaml --seed 0
"""

import argparse
import csv
import time
from pathlib import Path

import torch

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.families import score_fitted_mixture
from interlude.exact.fitting import fit_mixture, mixture_sizes
from interlude.exact.scores import score_true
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

COLUMNS = ["run_id", "n", "seed", "step", "noise_level", "eval_set", "k_best", "u_best", "b6_best"]


def squared(x: torch.Tensor) -> float:
    return x.pow(2).sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/h1/family4"))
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
    sizes = mixture_sizes(config.data.n)
    started = time.perf_counter()
    fitted = {k: fit_mixture(train, k, args.seed) for k in sizes}
    print(f"  fitted {len(sizes)} mixtures in {time.perf_counter() - started:,.0f} s", flush=True)
    columns = COLUMNS + [f"u_k{k}" for k in sizes]

    rows: list[dict[str, object]] = []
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
                off_true = squared(net - score_true(x, mixture, a, s))
                left = {k: squared(net - score_fitted_mixture(x, fitted[k], a, s)) for k in sizes}
                k_best = min(left, key=lambda k: left[k])
                row: dict[str, object] = {
                    "run_id": run_id,
                    "n": config.data.n,
                    "seed": args.seed,
                    "step": step,
                    "noise_level": t,
                    "eval_set": name,
                    "k_best": k_best,
                    "u_best": left[k_best] / off_true if off_true > 0 else None,
                    "b6_best": left[k_best] / squared(net),
                }
                for k in sizes:
                    row[f"u_k{k}"] = left[k] / off_true if off_true > 0 else None
                rows.append(row)
        print(f"  step {step:,}: done, {time.perf_counter() - started:,.0f} s so far", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.rename(out)
    print(f"{run_id}: {len(steps)} checkpoints, {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
