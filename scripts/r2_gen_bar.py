"""How good can samples be when learned from only n points? A bar for tau_gen.

D-014 reads the generalisation time with the sliced Wasserstein floor F: the
distance of fresh true draws to the reference set. That asks a network that saw
n training points to be as good as the true distribution itself. This script
measures a bar that depends on n, without using the network at all:

  fitted model   two Gaussians fitted to the run's own n training points by
                 maximum likelihood (each point assigned to the blob on its
                 side, sign of the coordinate sum; weights 1/2 each, as the
                 training set is split equally, D-020; mean and full
                 covariance of each half)
  F_n            the largest of 20 SW distances between M draws from the fitted
                 model and the run's reference set, the same convention as F
  KL_n           KL(fitted model || true mixture), a Monte Carlo mean over M
                 draws of log q - log p, both densities exact

It then re-reads each stored run three ways and prints them side by side:
D-014 as agreed (SW <= F), the n-aware floor (SW <= F_n), and the KL estimate
against KL_n. All with the D-014 guard (held at the next two checkpoints that
carry the measure). Exploratory: three runs, one seed each. Saves nothing.
Takes about a minute.

    uv run python scripts/r2_gen_bar.py configs/r2_pilot_n128.yaml \
        configs/r2_check_n1024.yaml configs/r2_check_n1024_meanloss.yaml --seed 0
"""

import argparse
from pathlib import Path

import torch

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.densities import log_density_true
from interlude.measure.samples import sliced_wasserstein
from interlude.seeding import generator_for
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train.run import build_fixtures, experiment_of

GUARD = 2  # D-014: "still true at the next two checkpoints"
REPEATS = 20  # as for F (D-014)


def fitted_mixture(train_set: torch.Tensor) -> GaussianMixture:
    """Maximum-likelihood two-Gaussian fit, blobs split by the sign of the coordinate sum."""
    side = train_set.sum(dim=1) > 0
    halves = [train_set[side], train_set[~side]]
    means = torch.stack([h.mean(dim=0) for h in halves])
    covariances = torch.stack([torch.cov(h.T, correction=0) for h in halves])
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    return GaussianMixture(weights=weights, means=means, covariances=covariances)


def held(steps: list[int], passes: list[bool]) -> str:
    """D-014 bracket over the checkpoints that carry the measure."""
    for i in range(len(steps) - GUARD):
        if all(passes[i : i + GUARD + 1]):
            before = f"{steps[i - 1]:,}" if i > 0 else "0"
            return f"({before}, {steps[i]:,}]"
    return f"later than {steps[-1]:,}"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    for path in args.configs:
        config = load_config(path)
        experiment = experiment_of(config)
        m = experiment.samples
        run_id = config.run_id(args.seed)
        mixture = mixture_from_config(config.data.mixture)
        train_path = args.results / "datasets" / run_id / "train.npy"
        if not train_path.exists():
            raise FileNotFoundError(f"{train_path} missing")
        train_set = load_or_draw_training_set(
            train_path, mixture, config.data.n, args.seed, config.data.split
        )
        fixtures = build_fixtures(experiment, mixture, train_set, args.seed)
        fit = fitted_mixture(train_set)

        fit_sw = [
            sliced_wasserstein(
                fit.sample(m, generator_for(args.seed, f"gen-bar-sw:{j}"))[0],
                fixtures.reference,
                fixtures.directions,
            )
            for j in range(REPEATS)
        ]
        f_n = max(fit_sw)
        x, _ = fit.sample(m, generator_for(args.seed, "gen-bar-kl"))
        kl_n = float(
            (log_density_true(x, fit, 1.0, 0.0) - log_density_true(x, mixture, 1.0, 0.0)).mean()
        )

        rows = sorted(
            (r for r in read_table(args.results, SampleMetricRow) if r.run_id == run_id),
            key=lambda r: r.step,
        )
        sw = [(r.step, r.sliced_wasserstein) for r in rows if r.sliced_wasserstein is not None]
        kl = [(r.step, r.kl_estimate) for r in rows if r.kl_estimate is not None]
        sw_steps = [s for s, _ in sw]
        kl_steps = [s for s, _ in kl]

        print(f"run {run_id} (n = {config.data.n}, {len(rows)} checkpoints)")
        print(f"  floor F (D-014)            {fixtures.sw_floor:.4f}")
        print(f"  fitted model: SW min {min(fit_sw):.4f}, max F_n {f_n:.4f}; KL_n {kl_n:.4f}")
        print(
            f"  network: smallest SW {min(v for _, v in sw):.4f}; smallest KL "
            f"{min(v for _, v in kl):.3f} ({len(kl)} measured)"
        )
        readings = [
            ("D-014 (SW <= F)", sw_steps, [v <= fixtures.sw_floor for _, v in sw]),
            ("n-aware (SW <= F_n)", sw_steps, [v <= f_n for _, v in sw]),
            ("KL <= KL_n", kl_steps, [v <= kl_n for _, v in kl]),
        ]
        for name, steps, passes in readings:
            print(
                f"  tau_gen, {name:<22}{held(steps, passes):<26}"
                f"[{sum(passes)} of {len(passes)} pass]"
            )
        print()


if __name__ == "__main__":
    main()
