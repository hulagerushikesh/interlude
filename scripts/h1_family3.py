"""H1, family 3 on stored runs: the copying score with tempered weights.

Exploratory. Reads stored checkpoints only; trains nothing. Noised fresh points
only, at the run's D-028 band levels, as `h1_family2.py`.

Family 3 (`score_tempered`, D-027) has one temperature T. It equals T times a
blur score when T >= 1, so family 1's fit does not cover it. It does not depend
on the network, so it is computed once per level for 201 temperatures from 0.01
to 10^8 (equal steps in log T; T = 1, the copying score, is one of them) and
compared with every checkpoint. The top is that high because T acts through
T s^2, and s^2 is small at the band's levels. The fitted T is the best grid
value; one at either end of the grid is flagged.

At T = 1 the unexplained share must equal family 4's at K = n; the script stops
if it does not. Writes one CSV per run under results/tables/h1/family3/ and
never overwrites one. Read by `h1_read_stop.py`.

    uv run python scripts/h1_family3.py configs/r2_stage2g_n256.yaml --seed 0
"""

import argparse
import csv
import math
import time
from pathlib import Path

from h1_family2 import band_of, fresh_rows

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.families import score_tempered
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

TEMPERATURES = [10 ** ((i - 40) / 20) for i in range(201)]
COLUMNS = ["run_id", "n", "seed", "step", "noise_level", "t_best", "t_at_edge", "u_best", "u_t1"]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = experiment_of(config)
    run_id = config.run_id(args.seed)
    tables = args.results / "tables" / "h1"
    out = tables / "family3" / f"{run_id}.csv"
    if out.exists():
        print(f"{out} exists; skipped (results are never overwritten)")
        return

    band = band_of(fresh_rows(tables / "pilot" / f"{run_id}.csv"))
    copying = {
        (int(r["step"]), float(r["noise_level"])): float(r[f"u_k{config.data.n}"])
        for r in fresh_rows(tables / "family4" / f"{run_id}.csv")
        if float(r["noise_level"]) in band
    }
    mixture = mixture_from_config(config.data.mixture)
    dataset = args.results / "datasets" / run_id / "train.npy"
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} missing: this run is not stored")
    train = load_or_draw_training_set(dataset, mixture, config.data.n, args.seed, config.data.split)
    fixtures = build_fixtures(experiment, mixture, train, args.seed)
    schedule = VPSchedule()
    times = [t for t in measured_times(experiment) if t in band]
    if len(times) != len(band):
        raise ValueError("the band's noise levels are not the run's measured times")

    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    for t in times:
        x, a, s = fixtures.eval_sets["fresh"].at(t), schedule.a(t), schedule.s(t)
        family = [score_tempered(x, train, a, s, temperature) for temperature in TEMPERATURES]
        true = score_true(x, mixture, a, s)
        for step in experiment.checkpoint_steps:
            session = new_session(config, args.seed)
            load_checkpoint(session, checkpoint_path(args.results, run_id, step))
            net = network_score(session.model, schedule)(x, t)
            off_true = (net - true).pow(2).sum().item()
            u = [(net - f).pow(2).sum().item() / off_true for f in family]
            at_one = u[TEMPERATURES.index(1.0)]
            if not math.isclose(at_one, copying[step, t], rel_tol=1e-6):
                raise ValueError(f"step {step}, level {t}: T = 1 is not the stored copying score")
            best = min(range(len(u)), key=lambda i: u[i])
            rows.append(
                {
                    "run_id": run_id,
                    "n": config.data.n,
                    "seed": args.seed,
                    "step": step,
                    "noise_level": t,
                    "t_best": TEMPERATURES[best],
                    "t_at_edge": best in (0, len(u) - 1),
                    "u_best": u[best],
                    "u_t1": at_one,
                }
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.rename(out)
    print(f"{run_id}: {len(rows)} rows -> {out}, {time.perf_counter() - started:,.0f} s")


if __name__ == "__main__":
    main()
