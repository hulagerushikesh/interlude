"""H1, family 2 on one stored run: the copying score smoothed over positions (trial).

Exploratory. Reads stored checkpoints only; trains nothing. Noised fresh points
only (the set the H1 stop condition uses), at the noise levels of the D-028
band, read from the run's pilot table (`h1_pilot.py`).

Family 2 (`score_copying_smoothed`, D-027) has no closed form: it averages the
copying score over random draws. Two choices keep it affordable and fair:

  grid     the family does not depend on the network, so it is computed once
           per noise level for each width h on a fixed grid (0, then 41 values
           from 0.001 to 10, equal steps in log h) and compared with every
           checkpoint. The fitted h is the best grid value
  two sets two independent sets of draws, A and B, give two estimates f_A, f_B.
           The random error of one set inflates |net - f_A|^2. The product
           sum (net - f_A) . (net - f_B) does not have that bias (derived: the
           errors are independent with mean zero), so it estimates the leftover
           of the exact average. It is divided by sum |net - true|^2 to give u

Recorded for every checkpoint, level and h: u from A alone, B alone, and the
product. At h = 0 the family is the copying score, so u there must equal family
4's at K = n; the script stops if it does not.

Writes one CSV per run under results/tables/h1/family2/ and never overwrites
one. Then prints, for the checkpoints between --start and --end, the best h and
its u beside the baseline, blur and best K from the stored tables.

    uv run python scripts/h1_family2.py configs/r2_stage2g_n256.yaml --seed 0 \\
        --start 1200 --end 27172

The other 19 runs use --coarse --draws 32 (17 of the 42 widths, half the draws),
to keep the whole set near half an hour; the product in u has no bias at any
number of draws. `h1_read_stop.py` reads all of them.
"""

import argparse
import csv
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.families import score_copying_smoothed, smoothing_draws
from interlude.exact.scores import score_true
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.train.run import (
    build_fixtures,
    checkpoint_path,
    experiment_of,
    load_checkpoint,
    measured_times,
    new_session,
)

GAP_SHARE = 0.1
WIDTHS = [0.0] + [10 ** (-3 + 4 * i / 40) for i in range(41)]
# The same grid thinned for the runs after the trial: dense around its best h, 0.63.
COARSE = [0.0] + [
    WIDTHS[i + 1] for i in (0, 10, 20, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 40)
]
COLUMNS = ["run_id", "n", "seed", "step", "noise_level", "h", "u_a", "u_b", "u"]


def fresh_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return [r for r in csv.DictReader(handle) if r["eval_set"] == "fresh"]


def band_of(pilot: list[dict[str, str]]) -> list[float]:
    gaps: dict[float, list[float]] = defaultdict(list)
    for r in pilot:
        gaps[float(r["noise_level"])].append(float(r["gap"]))
    gap = {t: statistics.median(g) for t, g in gaps.items()}
    return sorted(t for t, g in gap.items() if g >= GAP_SHARE * max(gap.values()))


def compute(args: argparse.Namespace, out: Path, run_id: str, band: list[float]) -> None:
    config = load_config(args.config)
    experiment = experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    dataset = args.results / "datasets" / run_id / "train.npy"
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} missing: this run is not stored")
    train = load_or_draw_training_set(dataset, mixture, config.data.n, args.seed, config.data.split)
    fixtures = build_fixtures(experiment, mixture, train, args.seed)
    schedule = VPSchedule()
    times = [t for t in measured_times(experiment) if any(math.isclose(t, b) for b in band)]
    if len(times) != len(band):
        raise ValueError("the band's noise levels are not the run's measured times")

    # One stream cut in two. smoothing_draws pairs draw k with draw k + count / 2,
    # so each set takes whole pairs and the two sets stay independent.
    draws = smoothing_draws(2 * args.draws, train.shape[1], args.seed)
    half = args.draws // 2
    first, second = draws[: args.draws], draws[args.draws :]
    widths = COARSE if args.coarse else WIDTHS
    sets = [torch.cat([first[:half], second[:half]]), torch.cat([first[half:], second[half:]])]

    started = time.perf_counter()
    family: dict[tuple[float, float], list[torch.Tensor]] = {}
    for t in times:
        x, a, s = fixtures.eval_sets["fresh"].at(t), schedule.a(t), schedule.s(t)
        for h in widths:
            family[t, h] = [score_copying_smoothed(x, train, a, s, h, d) for d in sets]
        print(f"  level {t:.4f}: done, {time.perf_counter() - started:,.0f} s", flush=True)

    rows: list[dict[str, object]] = []
    for step in experiment.checkpoint_steps:
        session = new_session(config, args.seed)
        load_checkpoint(session, checkpoint_path(args.results, run_id, step))
        network = network_score(session.model, schedule)
        for t in times:
            x, a, s = fixtures.eval_sets["fresh"].at(t), schedule.a(t), schedule.s(t)
            net = network(x, t)
            off_true = (net - score_true(x, mixture, a, s)).pow(2).sum().item()
            for h in widths:
                miss_a, miss_b = (net - f for f in family[t, h])
                rows.append(
                    {
                        "run_id": run_id,
                        "n": config.data.n,
                        "seed": args.seed,
                        "step": step,
                        "noise_level": t,
                        "h": h,
                        "u_a": miss_a.pow(2).sum().item() / off_true,
                        "u_b": miss_b.pow(2).sum().item() / off_true,
                        "u": (miss_a * miss_b).sum().item() / off_true,
                    }
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.rename(out)
    print(f"{len(rows)} rows -> {out}, {time.perf_counter() - started:,.0f} s in all")


def read(
    args: argparse.Namespace,
    out: Path,
    pilot: list[dict[str, str]],
    family4: list[dict[str, str]],
) -> None:
    with out.open() as handle:
        rows = [
            {k: float(v) for k, v in r.items() if k != "run_id"} for r in csv.DictReader(handle)
        ]
    n = int(rows[0]["n"])
    by_cell: dict[tuple[int, float], list[dict[str, float]]] = defaultdict(list)
    for r in rows:
        by_cell[int(r["step"]), r["noise_level"]].append(r)
    base = {(int(r["step"]), float(r["noise_level"])): r for r in pilot}
    mix = {(int(r["step"]), float(r["noise_level"])): r for r in family4}

    for cell, rs in by_cell.items():
        copying = next(r["u"] for r in rs if r["h"] == 0)
        if not math.isclose(copying, float(mix[cell][f"u_k{n}"]), rel_tol=1e-6):
            raise ValueError(f"{cell}: h = 0 does not match the stored copying score")
    print(f"  check: h = 0 equals the stored copying score in all {len(by_cell)} cells")

    inside = {c: rs for c, rs in by_cell.items() if args.start <= c[0] <= args.end}
    best = {c: min(rs, key=lambda r: r["u"]) for c, rs in inside.items()}
    print(
        f"  fresh points, steps {args.start:,} to {args.end:,}: means over"
        f" {len({c[0] for c in inside})} checkpoints"
    )
    print("  level   median h    u family 2   (one set)   baseline   blur   best K   copying")
    levels = sorted({c[1] for c in inside})
    for t in [*levels, None]:
        cells = [c for c in inside if t is None or c[1] == t]
        mean = {
            "f2": statistics.fmean(best[c]["u"] for c in cells),
            "one": statistics.fmean(min(r["u_a"] for r in inside[c]) for c in cells),
            "base": statistics.fmean(float(base[c]["u_baseline"]) for c in cells),
            "blur": statistics.fmean(float(base[c]["u_blur"]) for c in cells),
            "mix": statistics.fmean(float(mix[c]["u_best"]) for c in cells),
            "copy": statistics.fmean(float(mix[c][f"u_k{n}"]) for c in cells),
        }
        print(
            f"  {'all' if t is None else f'{t:.4f}':6}"
            f"  {statistics.median(best[c]['h'] for c in cells):8.4f}"
            f"  {mean['f2']:12.3f}  {mean['one']:10.3f}  {mean['base']:9.3f}"
            f"  {mean['blur']:5.3f}  {mean['mix']:7.3f}  {mean['copy']:8.1f}"
        )
    wins = sum(best[c]["u"] < float(base[c]["u_baseline"]) for c in inside)
    edge = sum(best[c]["h"] == WIDTHS[-1] for c in inside)
    zero = sum(best[c]["h"] == 0 for c in inside)
    print(f"  family 2 below the baseline in {wins} of {len(inside)} checkpoint-level cells")
    print(f"  best h at the top of the grid in {edge}, at zero in {zero}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start", type=int, default=0, help="first step read")
    parser.add_argument("--end", type=int, default=10**9, help="last step read")
    parser.add_argument("--coarse", action="store_true", help="17 widths of the 42")
    parser.add_argument("--draws", type=int, default=64, help="draws in each of the two sets")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.draws < 2 or args.draws % 2:
        raise ValueError("--draws must be an even number of at least 2")

    run_id = load_config(args.config).run_id(args.seed)
    tables = args.results / "tables" / "h1"
    pilot = fresh_rows(tables / "pilot" / f"{run_id}.csv")
    band = band_of(pilot)
    pilot = [r for r in pilot if float(r["noise_level"]) in band]
    family4 = [
        r
        for r in fresh_rows(tables / "family4" / f"{run_id}.csv")
        if float(r["noise_level"]) in band
    ]
    out = tables / "family2" / f"{run_id}.csv"
    print(f"H1 family 2 trial, {run_id}, {args.draws} draws in each of two sets. Exploratory.")
    if out.exists():
        print(f"  {out} exists; read, not recomputed (results are never overwritten)")
    else:
        compute(args, out, run_id, band)
    read(args, out, pilot, family4)


if __name__ == "__main__":
    main()
