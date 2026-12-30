"""H2 cause, revised: the share of the rise each noise band carries, over five members.

`H2_CAUSE_PLAN_2.md`. For each seed, the min and peak grid centres are chosen by the
frozen reader's own code (as in `h2_cause_swap.py`). Each centre has five member
checkpoints (offsets -2,000 to +2,000 steps); member j of the peak is paired with
member j of the min. For each band k and pair j, the peak member's samples are drawn
with its stored start, using the min member's network in band k and the peak member's
network everywhere else:

  R_k = sum_j [W(peak_j) - W(peak_j, band k from min_j)] / sum_j [W(peak_j) - W(min_j)]

W(peak_j) and W(min_j) are the stored values; every one of the ten member sets is drawn
without a swap first and must equal its stored row exactly, or nothing is read. The
bottom line is five times C_peak - C_min, the rise the frozen rule measured.

Reported, deciding nothing: the five per-pair values r_kj = [W(peak_j) - W(peak_j, band
k from min_j)] / (C_peak - C_min), whose mean is R_k (their spread is how much one pair
moves R_k); the exact true score in band 6 at the five peak members; the + blob share
and W of the samples that are not copies, for every set.

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_cause_mean.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/cause_mean_d16_n192
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from h2_cause_swap import BANDS, ScoreFn, draw, measures, swapped
from h2_confirm_read import Run, find_dip, on_grid
from h2_read_stored import RESULTS, members, read_curve

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.scores import score_true
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train import run as R
from interlude.train.run import source_run_id

TRUE_BAND = 6
SECONDS_PER_SET = 8.0


def run_ids(config_path: Path, seed: int) -> tuple[str, set[str]]:
    """The run that holds the training set and early checkpoints, and every joined id.

    As the frozen reader does: a config that continues another run joins the two.
    """
    config = load_config(config_path)
    if config.source is not None and config.source.kind == "continue":
        base = source_run_id(config, seed)
        return base, {base, config.run_id(seed)}
    rid = config.run_id(seed)
    return rid, {rid}


def choose_centres(config_path: Path, seeds: list[int]) -> dict[int, tuple[int, int]]:
    """(min, peak) centres per seed, by the frozen reader's rules."""
    config = load_config(config_path)
    shape = config.source.config if config.source is not None else config_path
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    runs: list[Run] = []
    for seed in seeds:
        _, ids = run_ids(config_path, seed)
        rows = {r.step: r for r in samples if r.run_id in ids}
        absent = [s for s in config.experiment.checkpoint_steps if s not in rows]
        if absent:
            raise SystemExit(f"seed {seed}: not finished, {len(absent)} checkpoints missing")
        whole = read_curve(shape, seed, list(rows.values()), [r for r in errors if r.run_id in ids])
        runs.append(Run(on_grid(whole), rows, whole.rho))
    if len({tuple(r.curve.centres) for r in runs}) != 1:
        raise ValueError("seeds have different centres")
    columns = zip(*(r.curve.quality for r in runs), strict=True)
    spread = statistics.median(max(v) - min(v) for v in columns)
    out: dict[int, tuple[int, int]] = {}
    for run in runs:
        _, peak = find_dip(run.curve, spread)
        out[run.curve.seed] = (run.curve.centres[peak.low], run.curve.centres[peak.top])
    return out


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
    per_seed = 10 + (0 if args.check_only else 5 * len(BANDS) + 5)
    print(
        f"{len(args.seeds)} seeds x {per_seed} sample sets, about"
        f" {len(args.seeds) * per_seed * SECONDS_PER_SET / 60:.0f} minutes",
        flush=True,
    )

    def true_score(x: torch.Tensor, t: float) -> torch.Tensor:
        return score_true(x, mixture, schedule.a(t), schedule.s(t))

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
        pairs = list(zip(members(low), members(top), strict=True))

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
            kind: str, k: int | None, step: int, pair: int, m: dict[str, float], seed: int = seed
        ) -> None:
            records.append(
                {
                    "seed": seed,
                    "pair": pair,
                    "step": step,
                    "swap": kind,
                    "band": "" if k is None else k,
                    **m,
                }
            )

        nets = {s: net_of(s) for pair in pairs for s in pair}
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
            record("network", None, s, pairs.index(next(p for p in pairs if s in p)), m)
        print(f"seed {seed}: all 10 members reproduce their stored rows", flush=True)
        if args.check_only:
            continue
        rise = statistics.fmean(w[p] - w[m] for m, p in pairs)
        swapped_w: dict[tuple[int, int], float] = {}
        for j, (m_step, p_step) in enumerate(pairs):
            for k in range(len(BANDS)):
                x = draw(swapped(nets[p_step], nets[m_step], k), experiment, starts[p_step])
                got = measures(x, train, fixtures, experiment.copy_threshold)
                swapped_w[(k, j)] = got["w"]
                record("earlier", k, p_step, j, got)
            x = draw(swapped(nets[p_step], true_score, TRUE_BAND), experiment, starts[p_step])
            got = measures(x, train, fixtures, experiment.copy_threshold)
            swapped_w[(-1, j)] = got["w"]
            record("true", TRUE_BAND, p_step, j, got)
            print(f"seed {seed} pair {j + 1}/5 done, {time.time() - began:.0f} s", flush=True)
        lines.append(
            f"seed {seed}: min {low:,} C {statistics.fmean(w[m] for m, _ in pairs):.4f};"
            f" peak {top:,} C {statistics.fmean(w[p] for _, p in pairs):.4f}; rise {rise:.4f}"
        )
        values = []
        for k in range(len(BANDS)):
            r = [(w[p] - swapped_w[(k, j)]) / rise for j, (_, p) in enumerate(pairs)]
            values.append(statistics.fmean(r))
            lines.append(
                f"  band {k} [{BANDS[k][0]:g},{BANDS[k][1]:g}): R {values[-1]:+.2f}"
                f"  per pair {min(r):+.2f} to {max(r):+.2f}"
            )
        table[seed] = values
        r_true = statistics.fmean(
            (w[p] - swapped_w[(-1, j)]) / rise for j, (_, p) in enumerate(pairs)
        )
        lines.append(f"  true score in band {TRUE_BAND}: R {r_true:+.2f} (reported only)")
    if args.check_only:
        return
    lines.append("")
    for k in range(len(BANDS)):
        column = [table[s][k] for s in args.seeds]
        lines.append(
            f"band {k}: median R {statistics.median(column):+.2f};"
            f" R > 0 in {sum(v > 0 for v in column)} of {len(column)} seeds;"
            f" largest band in {sum(max(table[s]) == table[s][k] for s in args.seeds)}"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, five-member R, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        " (H2_CAUSE_PLAN_2.md; exploratory unless the plan says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
