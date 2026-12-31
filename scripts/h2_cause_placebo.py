"""H2 cause, placebo: what a same-stage band swap does (`H2_PLACEBO_PLAN.md`).

For each seed, the min and peak centres and their five member checkpoints are chosen
exactly as in `h2_cause_mean.py` (imported, not changed). Peak member j is drawn with
its stored start, using another peak member's network in band k and its own network
everywhere else. The partner is the member 2,000 steps away: j -> j + 2 for j = 0, 1, 2
and j -> j - 2 for j = 3, 4.

  P_k = sum_j [W(peak_j) - W(peak_j, band k from partner of j)] / sum_j [W(peak_j) - W(min_j)]

The bottom line is five times C_peak - C_min, the rise the frozen rule measured, as for
R_k. Every one of the ten member sets is drawn without a swap first and must equal its
stored row exactly, or nothing is read.

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_cause_placebo.py configs/h2_wide_d32_n128_s33_more.yaml \
        --seeds 30 31 32 33 34 --out results/tables/h2/cause_placebo_d32_n128
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

from h2_cause_mean import choose_centres, run_ids
from h2_cause_swap import BANDS, ScoreFn, draw, measures, swapped
from h2_read_stored import RESULTS, members

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train import run as R

SECONDS_PER_SET = 8.0


def partner(j: int) -> int:
    """The peak member 2,000 steps from member j (offsets -2,000 to +2,000 by 1,000)."""
    return j + 2 if j < 3 else j - 2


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
    shape = load_config(config.source.config) if config.source is not None else config
    experiment = R.experiment_of(shape)
    mixture: GaussianMixture = mixture_from_config(shape.data.mixture)
    schedule = VPSchedule()
    centres = choose_centres(args.config, args.seeds)
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}
    per_seed = 10 + (0 if args.check_only else 5 * len(BANDS))
    print(
        f"{len(args.seeds)} seeds x {per_seed} sample sets, about"
        f" {len(args.seeds) * per_seed * SECONDS_PER_SET / 60:.0f} minutes",
        flush=True,
    )

    lines: list[str] = []
    records: list[dict[str, object]] = []
    table: dict[int, list[float]] = {}
    began = time.time()
    for seed in args.seeds:
        base, ids = run_ids(args.config, seed)
        train = load_or_draw_training_set(
            RESULTS / "datasets" / base / "train.npy",
            mixture,
            shape.data.n,
            seed,
            shape.data.split,
        )
        fixtures = R.build_fixtures(experiment, mixture, train, seed)
        low, top = centres[seed]
        mins, tops = members(low), members(top)

        def row_of(step: int, seed: int = seed, ids: set[str] = ids) -> SampleMetricRow:
            found = [stored[(i, step)] for i in ids if (i, step) in stored]
            if len(found) != 1:
                raise SystemExit(f"seed {seed} step {step}: {len(found)} stored rows")
            return found[0]

        def net_of(step: int, seed: int = seed, ids: set[str] = ids) -> ScoreFn:
            paths = [p for i in sorted(ids) if (p := R.checkpoint_path(RESULTS, i, step)).exists()]
            if len(paths) != 1:
                raise SystemExit(f"seed {seed} step {step}: {len(paths)} checkpoints")
            session = R.new_session(shape, seed)
            R.load_checkpoint(session, paths[0])
            if session.step != step:
                raise ValueError(f"checkpoint {step} holds step {session.step}")
            return network_score(session.model, schedule)

        def record(
            kind: str,
            k: int | None,
            step: int,
            pair: int,
            other: int | None,
            m: dict[str, float],
            seed: int = seed,
        ) -> None:
            records.append(
                {
                    "seed": seed,
                    "pair": pair,
                    "step": step,
                    "swap": kind,
                    "band": "" if k is None else k,
                    "partner_step": "" if other is None else other,
                    **m,
                }
            )

        nets = {s: net_of(s) for s in mins + tops}
        starts = {s: R.sample_start(experiment, train.shape[1], seed, s) for s in nets}
        w: dict[int, float] = {}
        for s in nets:
            m = measures(
                draw(nets[s], experiment, starts[s]), train, fixtures, experiment.copy_threshold
            )
            row = row_of(s)
            if m["w"] != row.sliced_wasserstein or m["copy_share"] != row.copy_share:
                raise SystemExit(
                    f"seed {seed} step {s}: no-swap W {m['w']!r} / copies {m['copy_share']!r}"
                    f" differ from stored {row.sliced_wasserstein!r} / {row.copy_share!r};"
                    " nothing is read"
                )
            w[s] = m["w"]
            record("network", None, s, (mins + tops).index(s) % 5, None, m)
        print(f"seed {seed}: all 10 members reproduce their stored rows", flush=True)
        if args.check_only:
            continue
        rise = statistics.fmean(w[p] - w[m] for m, p in zip(mins, tops, strict=True))
        placebo_w: dict[tuple[int, int], float] = {}
        for j, p_step in enumerate(tops):
            q_step = tops[partner(j)]
            for k in range(len(BANDS)):
                x = draw(swapped(nets[p_step], nets[q_step], k), experiment, starts[p_step])
                got = measures(x, train, fixtures, experiment.copy_threshold)
                placebo_w[(k, j)] = got["w"]
                record("placebo", k, p_step, j, q_step, got)
            print(f"seed {seed} member {j + 1}/5 done, {time.time() - began:.0f} s", flush=True)
        lines.append(f"seed {seed}: min {low:,}; peak {top:,}; rise {rise:.4f}")
        values = []
        for k in range(len(BANDS)):
            r = [(w[p] - placebo_w[(k, j)]) / rise for j, p in enumerate(tops)]
            values.append(statistics.fmean(r))
            lines.append(
                f"  band {k} [{BANDS[k][0]:g},{BANDS[k][1]:g}): P {values[-1]:+.2f}"
                f"  per member {min(r):+.2f} to {max(r):+.2f}"
            )
        table[seed] = values
    if args.check_only:
        return
    lines.append("")
    for k in range(len(BANDS)):
        column = [table[s][k] for s in args.seeds]
        lines.append(
            f"band {k}: median P {statistics.median(column):+.2f};"
            f" P > 0 in {sum(v > 0 for v in column)} of {len(column)} seeds"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, placebo P, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        " (H2_PLACEBO_PLAN.md)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
