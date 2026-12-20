"""H3 diagnosis: where the network's score sits at the low noise levels, from stored errors.

Owner 20 Dec 2026: "Diagnose the low levels", after F-007 found rho never above 1/2
inside the D-028 band. Exploratory; reads stored rows only, prints only.

All stored errors share one scale c = s_t^2 / (P d) (measure/score_errors.py). With
v = net - true and w = copy - true summed over the P points (derived here):

    err_true = c |v|^2,   gap = c |w|^2,   rho = v.w / |w|^2,
    err_copy = c |v - w|^2 = err_true - 2 rho gap + gap          (identity, checked)
    off-line part  = err_true - rho^2 gap = c |v - rho w|^2  >= 0

  moved      err_true / gap: how far the network is from the true score, in units
             of the true-to-copying distance (0 at the true score, 1 at a point as
             far away as the copying score)
  off-line   (err_true - rho^2 gap) / err_true: the share of that distance that is
             not along the true-to-copying direction. Near 0: the network sits on
             the line between the two scores. Near 1: it has moved somewhere else.

Per group and band level, medians over seeds at the last checkpoint and at the
checkpoint where rho at that level is largest.

    uv run python scripts/h3_diagnose_band.py
"""

import statistics
from pathlib import Path

from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, load_run

from interlude.config import load_config
from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table


def main() -> None:
    rows = read_table(RESULTS, ScoreErrorRow)
    fresh = [r for r in rows if r.eval_set == "fresh"]
    worst = 0.0
    for r in fresh:
        if r.rho is None or r.gap is None:
            continue
        identity = r.err_true - 2 * r.rho * r.gap + r.gap
        worst = max(worst, abs(identity - r.err_copy) / max(r.err_copy, 1e-12))
    print("H3 band diagnosis, stored runs, exploratory")
    print(f"identity err_copy = err_true - 2 rho gap + gap: largest relative miss {worst:.1e}")

    for label, configs, seeds in GROUPS:
        ids = {
            load_config(Path("configs") / f"{c}.yaml").run_id(s): s for c in configs for s in seeds
        }
        runs = [load_run(label, configs, s, rows) for s in seeds]
        by_seed: dict[int, dict[tuple[float, int], ScoreErrorRow]] = {s: {} for s in seeds}
        for r in fresh:
            if r.run_id in ids:
                by_seed[ids[r.run_id]][(r.noise_level, r.step)] = r
        print(f"\n{label} (d {runs[0].d}, n {runs[0].n}), medians over {len(seeds)} seeds")
        print("  t        | last checkpoint: rho  moved  off-line | at largest rho:", end="")
        print(" rho  moved  off-line")
        levels = band(runs[0].gaps, GAP_SHARE)
        if any(band(r.gaps, GAP_SHARE) != levels for r in runs):
            raise ValueError(f"{label}: band differs between seeds")
        for t in levels:
            cols: dict[str, list[float]] = {k: [] for k in ("r1", "m1", "o1", "r2", "m2", "o2")}
            for run in runs:
                steps = sorted(run.rho[t])
                peak = max(steps, key=lambda s: run.rho[t][s])
                for tag, step in (("1", steps[-1]), ("2", peak)):
                    row = by_seed[run.seed][(t, step)]
                    assert row.rho is not None and row.gap is not None
                    cols["r" + tag].append(row.rho)
                    cols["m" + tag].append(row.err_true / row.gap)
                    cols["o" + tag].append((row.err_true - row.rho**2 * row.gap) / row.err_true)
            med = {k: statistics.median(v) for k, v in cols.items()}
            print(
                f"  {t:<8.4g} |                 {med['r1']:.2f}   {med['m1']:.2f}   {med['o1']:.2f}"
                f"    |                {med['r2']:.2f}   {med['m2']:.2f}   {med['o2']:.2f}"
            )


if __name__ == "__main__":
    main()
