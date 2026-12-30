"""H2 cause: which noise band carries the rise in quality distance (H2_CAUSE_PLAN.md).

For each seed of one cell, at three grid centres chosen by the frozen reader's own
rules (min: the smallest C before the peak; peak; fall: the first centre after the
peak with copy share at least 0.5), samples are drawn with the stored starts and
the harness's sampler, with the network's score replaced in one noise band at a time:

  network      the network everywhere; with the stored start (must equal the stored
               row exactly) and two new starts, for the spread from sampling alone

Also reported, deciding nothing: W of the samples that are not copies (against the
same number of reference points, so it is noisier than W), the share of samples on
the + blob, and the mean distance to the nearest training point.
  true:k       the exact true score in band k, the network elsewhere
  earlier:k    the same seed's network from the min checkpoint in band k (peak and
               fall only), the later network elsewhere

Bands (fixed in the plan): edges 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3; each band
is lo <= t < hi, and the last also takes t = 3.

  R_k = (W_peak - W_peak with band k swapped) / (W_peak - W_min)

with W_peak and W_min the network-only values on the stored starts. Trains nothing,
changes no stored row. Writes one CSV of every sample set and prints a summary;
refuses to overwrite either.

    uv run python scripts/h2_cause_swap.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/cause_d16_n192
"""

import argparse
import csv
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
from h2_confirm_read import Run, find_dip, on_grid
from h2_read_stored import RESULTS, read_curve

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.scores import score_true
from interlude.measure.copies import nearest_ratio
from interlude.measure.samples import mean_nearest_distance, sliced_wasserstein
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.sample.ode import denoise, sample_ode
from interlude.seeding import generator_for
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train import run as R

EDGES = [0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
BANDS = list(zip(EDGES[:-1], EDGES[1:], strict=True))
FALL_COPIES = 0.5
ScoreFn = Callable[[torch.Tensor, float], torch.Tensor]


def in_band(t: float, k: int) -> bool:
    lo, hi = BANDS[k]
    return lo <= t < hi or (k == len(BANDS) - 1 and t == hi)


def swapped(base: ScoreFn, other: ScoreFn, k: int) -> ScoreFn:
    def score(x: torch.Tensor, t: float) -> torch.Tensor:
        return other(x, t) if in_band(t, k) else base(x, t)

    return score


def draw(score: ScoreFn, experiment: R.TrainExperimentConfig, start: torch.Tensor) -> torch.Tensor:
    """The harness's ODE sampler and final denoising step (as `run.draw_samples`)."""
    schedule = VPSchedule()
    end = sample_ode(score, start, R.sampler_grid(experiment))
    t1 = experiment.sampler.t_end
    return denoise(end, score(end, t1), schedule.a(t1), schedule.s(t1))


def measures(
    x: torch.Tensor, train: torch.Tensor, fixtures: R.Fixtures, threshold: float
) -> dict[str, float]:
    copied = nearest_ratio(x, train) < threshold
    kept = x[~copied]
    w_kept = (
        sliced_wasserstein(kept, fixtures.reference[: kept.shape[0]], fixtures.directions)
        if kept.shape[0] >= 100
        else float("nan")
    )
    return {
        "w": sliced_wasserstein(x, fixtures.reference, fixtures.directions),
        "copy_share": copied.double().mean().item(),
        "w_not_copies": w_kept,
        "plus_blob_share": (x.mean(dim=1) > 0).double().mean().item(),
        "dist_to_train": mean_nearest_distance(x, train),
    }


def choose_centres(config_path: Path, seeds: list[int]) -> dict[int, dict[str, int]]:
    """min, peak and fall centres per seed, by the frozen reader's rules."""
    config = load_config(config_path)
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    runs: list[Run] = []
    for seed in seeds:
        rid = config.run_id(seed)
        rows = {r.step: r for r in samples if r.run_id == rid}
        whole = read_curve(
            config_path, seed, list(rows.values()), [r for r in errors if r.run_id == rid]
        )
        runs.append(Run(on_grid(whole), rows, whole.rho))
    columns = zip(*(r.curve.quality for r in runs), strict=True)
    spread = statistics.median(max(v) - min(v) for v in columns)
    chosen: dict[int, dict[str, int]] = {}
    for run in runs:
        c = run.curve
        _, peak = find_dip(c, spread)
        after = [i for i in range(peak.top + 1, len(c.centres)) if c.copies[i] >= FALL_COPIES]
        if not after:
            raise SystemExit(
                f"seed {c.seed}: copy share never reaches {FALL_COPIES} after the peak"
            )
        chosen[c.seed] = {
            "min": c.centres[peak.low],
            "peak": c.centres[peak.top],
            "fall": c.centres[after[0]],
        }
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    parser.add_argument("--check-only", action="store_true", help="only the reproduction check")
    args = parser.parse_args()
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if not args.check_only and (csv_path.exists() or txt_path.exists()):
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    config = load_config(args.config)
    experiment = R.experiment_of(config)
    mixture: GaussianMixture = mixture_from_config(config.data.mixture)
    schedule = VPSchedule()
    centres = choose_centres(args.config, args.seeds)
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}

    def true_score(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_true(x, mixture, schedule.a(t), schedule.s(t))

    lines: list[str] = []
    records: list[dict[str, object]] = []
    began = time.time()
    for seed in args.seeds:
        rid = config.run_id(seed)
        train = load_or_draw_training_set(
            RESULTS / "datasets" / rid / "train.npy",
            mixture,
            config.data.n,
            seed,
            config.data.split,
        )
        fixtures = R.build_fixtures(experiment, mixture, train, seed)
        nets: dict[str, ScoreFn] = {}
        for name, step in centres[seed].items():
            session = R.new_session(config, seed)
            R.load_checkpoint(session, R.checkpoint_path(RESULTS, rid, step))
            if session.step != step:
                raise ValueError(f"checkpoint {step} holds step {session.step}")
            nets[name] = network_score(session.model, schedule)
        w_net: dict[str, float] = {}
        for name, step in centres[seed].items():
            net = nets[name]
            start = R.sample_start(experiment, train.shape[1], seed, step)
            first = measures(
                draw(net, experiment, start), train, fixtures, experiment.copy_threshold
            )
            row = stored[(rid, step)]
            if first["w"] != row.sliced_wasserstein or first["copy_share"] != row.copy_share:
                raise SystemExit(
                    f"seed {seed} step {step}: no-swap W {first['w']!r} / copies"
                    f" {first['copy_share']!r} differ from stored {row.sliced_wasserstein!r} /"
                    f" {row.copy_share!r}; nothing is read"
                )
            w_net[name] = first["w"]
            sets: list[tuple[str, int | None, dict[str, float]]] = [("network", None, first)]
            if args.check_only:
                print(f"seed {seed} {name} {step:,}: reproduces stored W {first['w']:.4f}")
                continue
            for j in (1, 2):
                other = torch.randn(
                    experiment.samples,
                    train.shape[1],
                    generator=generator_for(seed, f"cause-start:{step}:{j}"),
                    dtype=torch.float64,
                )
                x = draw(net, experiment, other)
                sets.append(
                    (
                        f"network-start{j}",
                        None,
                        measures(x, train, fixtures, experiment.copy_threshold),
                    )
                )
            for k in range(len(BANDS)):
                x = draw(swapped(net, true_score, k), experiment, start)
                sets.append(("true", k, measures(x, train, fixtures, experiment.copy_threshold)))
                if name != "min":
                    x = draw(swapped(net, nets["min"], k), experiment, start)
                    sets.append(
                        ("earlier", k, measures(x, train, fixtures, experiment.copy_threshold))
                    )
            for kind, k, m in sets:
                records.append(
                    {
                        "seed": seed,
                        "checkpoint": name,
                        "step": step,
                        "swap": kind,
                        "band": "" if k is None else k,
                        "band_lo": "" if k is None else BANDS[k][0],
                        "band_hi": "" if k is None else BANDS[k][1],
                        **m,
                    }
                )
            print(f"seed {seed} {name} {step:,} done, {time.time() - began:.0f} s", flush=True)
        if args.check_only:
            continue
        rise = w_net["peak"] - w_net["min"]
        spread = statistics.pstdev(
            [
                r["w"]
                for r in records
                if r["seed"] == seed
                and r["checkpoint"] == "peak"
                and str(r["swap"]).startswith("network")
            ]  # type: ignore[misc]
        )
        lines.append(
            f"seed {seed}: min {centres[seed]['min']:,} W {w_net['min']:.4f}; peak"
            f" {centres[seed]['peak']:,} W {w_net['peak']:.4f}; fall {centres[seed]['fall']:,}"
            f" W {w_net['fall']:.4f}; rise {rise:.4f}; sampling spread at peak {spread:.4f}"
        )
        for kind in ("earlier", "true"):
            values = []
            for k in range(len(BANDS)):
                w = next(
                    r["w"]
                    for r in records
                    if r["seed"] == seed
                    and r["checkpoint"] == "peak"
                    and r["swap"] == kind
                    and r["band"] == k
                )
                values.append((w_net["peak"] - w) / rise)  # type: ignore[operator]
            lines.append(f"  R_k at peak, {kind:7s}: " + "  ".join(f"{v:+.2f}" for v in values))
    if args.check_only:
        return
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        f" (exploratory unless the plan says otherwise)",
        "bands: " + "  ".join(f"{k}:[{lo:g},{hi:g})" for k, (lo, hi) in enumerate(BANDS)),
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
