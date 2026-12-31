"""H2 cause from stored score errors: which noise level's error moves with the dip.

`H2_ERROR_PLAN.md`. For each seed, the grid centres, C (mean W over five members), the
min and peak centres come from the frozen reader's own code (`h2_confirm_read.py`,
`h2_read_stored.py`, used as a library). For each noise level t and centre c,

    E_t(c) = mean of err_true(t) over the five member checkpoints of c (fresh points)

where err_true = s_t^2 (1/P) sum_j |network score - true score|^2 / d
(`src/interlude/measure/score_errors.py`). The window runs from the min centre to the
fall centre: the first centre after the peak with copy share at least 0.5, or the last
centre. Per seed and level:

    dE_t    = E_t(peak) - E_t(min)
    kappa_t = Spearman rank correlation of E_t(c) with C(c) over the window's centres

Reported, deciding nothing: dE and kappa on the train and path point sets; the change
from min to peak of err_copy, rho, err_gaussian_fit and err_pure_noise (fresh); and the
rank correlation of E_t with time over the window (a trend control).

Reads stored tables only; trains and samples nothing; refuses to overwrite its output.

    uv run python scripts/h2_error_track.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/error_track_d16_n192
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from h2_cause_mean import choose_centres
from h2_confirm_read import find_dip, on_grid
from h2_read_stored import RESULTS, members, read_curve

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import source_run_id

FALL_COPY = 0.5
SETS = ("fresh", "train", "path")
EXTRA = ("err_copy", "rho", "err_gaussian_fit", "err_pure_noise")


def ranks(values: list[float]) -> list[float]:
    """Ranks 1..n, ties given their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation: the Pearson correlation of the ranks."""
    return statistics.correlation(ranks(x), ranks(y))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    args = parser.parse_args()
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if csv_path.exists() or txt_path.exists():
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    config = load_config(args.config)
    joined = config.source is not None and config.source.kind == "continue"
    shape = config.source.config if config.source is not None else args.config
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    check = choose_centres(args.config, args.seeds)

    curves, rowsets = [], []
    for seed in args.seeds:
        ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
        rows = {r.step: r for r in samples if r.run_id in ids}
        errs = [r for r in errors if r.run_id in ids]
        curves.append(on_grid(read_curve(shape, seed, list(rows.values()), errs)))
        rowsets.append(errs)
    spread = statistics.median(
        max(v) - min(v) for v in zip(*(c.quality for c in curves), strict=True)
    )

    records: list[dict[str, object]] = []
    lines: list[str] = []
    summary: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for curve, errs in zip(curves, rowsets, strict=True):
        seed = curve.seed
        _, peak = find_dip(curve, spread)
        low, top = peak.low, peak.top
        if (curve.centres[low], curve.centres[top]) != check[seed]:
            raise SystemExit(f"seed {seed}: min/peak differ from the frozen reader's; nothing read")
        fall = next(
            (i for i in range(top + 1, len(curve.centres)) if curve.copies[i] >= FALL_COPY),
            len(curve.centres) - 1,
        )
        window = list(range(low, fall + 1))
        by: dict[tuple[str, int, float], ScoreErrorRow] = {}
        for r in errs:
            if r.eval_set is not None:
                key = (r.eval_set, r.step, r.noise_level)
                if key in by:
                    raise SystemExit(f"seed {seed}: two rows for {key}")
                by[key] = r
        levels = sorted({t for (_, _, t) in by})

        def mean_of(name: str, ev: str, c: int, t: float, by: dict = by, seed: int = seed) -> float:
            vals = []
            for s in members(c):
                r = by.get((ev, s, t))
                v = None if r is None else getattr(r, name)
                if v is None:
                    raise SystemExit(f"seed {seed}: {name} missing at {ev} step {s} level {t}")
                vals.append(float(v))
            return statistics.fmean(vals)

        cs = [curve.centres[i] for i in window]
        wq = [curve.quality[i] for i in window]
        time_rank = [float(i) for i in window]
        lines.append(
            f"seed {seed}: min {curve.centres[low]:,} peak {curve.centres[top]:,}"
            f" fall {curve.centres[fall]:,}; window {len(window)} centres;"
            f" rise in C {curve.quality[top] - curve.quality[low]:.4f}"
        )
        for t in levels:
            row: dict[str, object] = {"seed": seed, "noise_level": t, "window_centres": len(window)}
            for ev in SETS:
                e = [mean_of("err_true", ev, c, t) for c in cs]
                row[f"dE_{ev}"] = e[top - low] - e[0]
                row[f"kappa_{ev}"] = spearman(e, wq)
                if ev == "fresh":
                    row["E_min"] = e[0]
                    row["E_peak"] = e[top - low]
                    row["kappa_time"] = spearman(e, time_rank)
            for name in EXTRA:
                # Reported only, and not stored at every level (R-010 rows cover some levels).
                try:
                    lo = mean_of(name, "fresh", cs[0], t)
                    hi = mean_of(name, "fresh", cs[top - low], t)
                    row[f"d_{name}"] = hi - lo
                except SystemExit:
                    row[f"d_{name}"] = ""
            records.append(row)
            de, ka = float(row["dE_fresh"]), float(row["kappa_fresh"])  # type: ignore[arg-type]
            summary[t].append((de, ka))
            lines.append(
                f"  t {t:<7g} E min {row['E_min']:.4f} peak {row['E_peak']:.4f} dE {de:+.4f}"
                f" kappa {ka:+.2f} (train {row['kappa_train']:+.2f}, path {row['kappa_path']:+.2f},"
                f" time {row['kappa_time']:+.2f}) d_rho {row['d_rho']}"
            )
    lines.append("")
    n = len(args.seeds)
    for t, vals in sorted(summary.items()):
        both = sum(de > 0 and ka > 0 for de, ka in vals)
        lines.append(
            f"t {t:<7g}: dE > 0 in {sum(de > 0 for de, _ in vals)} of {n};"
            f" kappa > 0 in {sum(ka > 0 for _, ka in vals)}; both in {both};"
            f" median kappa {statistics.median(ka for _, ka in vals):+.2f}"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause from score errors, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        " (H2_ERROR_PLAN.md; exploratory unless the plan says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
