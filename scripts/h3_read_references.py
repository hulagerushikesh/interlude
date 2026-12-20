"""H3: where the network's low-noise score goes, read from the R-010 remeasure runs.

Owner 20 Dec 2026: "Yes, read it", after the remeasure of every run H3 step 1
reads (configs/h3_rm_*.yaml, checked by scripts/h3_check_remeasure.py). Exploratory:
these runs were not made for H3. Reads stored rows only, prints only.

All four errors are the network against a reference score, in one scale
(s_t^2 x mean squared difference per coordinate, measure/score_errors.py):

  true     the exact score of the data distribution
  copying  the score of the training set itself (memorisation)
  Gaussian the best Gaussian fit N(a_t m, a_t^2 C + s_t^2 I) to the training set
  noise    pure noise, -x / s_t^2 (B4, arXiv 2608.23938 v1, section 3.2,
           Theorem 1 remark (c); D-033)

Per run and level: "best" is the checkpoint where the network is closest to the
true score (smallest err_true); "last" is the final checkpoint. Between the two,
a reference the network moves towards has its error fall. Printed per group and
D-028 band level (and, with --all-levels, every level), medians over seeds:

  the four errors at best and at last
  nearest   which reference has the smallest error at the last checkpoint, as
            counts over seeds
  towards   for each reference, the number of seeds whose error fell from best to last

    uv run python scripts/h3_read_references.py
    uv run python scripts/h3_read_references.py --all-levels
    uv run python scripts/h3_read_references.py --bound

--bound (added after the first read, which found err_true and err_Gaussian nearly
equal at the band levels): per group and band level, an upper bound on the
true-to-Gaussian distance in the same scale, from the triangle inequality at the
best checkpoint, (sqrt(err_true) + sqrt(err_Gaussian))^2, largest over seeds,
beside the median network-to-true error at the last checkpoint. The bound is
derived here: all errors are one constant times a squared Euclidean distance
over the same points, so their square roots obey the triangle inequality.
"""

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, load_run

from interlude.config import load_config
from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table

NAMES = ("true", "copying", "Gaussian", "noise")


def errors(r: ScoreErrorRow) -> tuple[float, float, float, float]:
    if r.err_gaussian_fit is None or r.err_pure_noise is None:
        raise ValueError(f"{r.run_id} step {r.step}: not a remeasure row")
    return (r.err_true, r.err_copy, r.err_gaussian_fit, r.err_pure_noise)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-levels", action="store_true")
    parser.add_argument("--bound", action="store_true")
    args = parser.parse_args()
    rows = read_table(RESULTS, ScoreErrorRow)
    print("H3 reference read, R-010 remeasure runs, exploratory")
    print("errors are network against each reference; medians over seeds")

    for label, configs, seeds in GROUPS:
        stored_runs = [load_run(label, configs, s, rows) for s in seeds]
        levels = band(stored_runs[0].gaps, GAP_SHARE)
        bands = {tuple(band(r.gaps, GAP_SHARE)) for r in stored_runs}
        ids = {
            load_config(Path("configs") / f"h3_rm_{c}.yaml").run_id(s): s
            for c in configs
            for s in seeds
        }
        # seed -> level -> step -> errors
        table: dict[int, dict[float, dict[int, tuple[float, ...]]]] = {
            s: defaultdict(dict) for s in seeds
        }
        for r in rows:
            if r.run_id in ids and r.eval_set == "fresh":
                table[ids[r.run_id]][r.noise_level][r.step] = errors(r)
        if any(len(table[s]) != 16 for s in seeds):
            raise SystemExit(f"{label}: a remeasure run is missing levels")
        d, n = stored_runs[0].d, stored_runs[0].n
        note = "" if len(bands) == 1 else " (band differs by seed; seed shown first)"
        print(f"\n{label} (d {d}, n {n}), band t {levels[0]:.4g} to {levels[-1]:.4g}{note}")
        print(f"  {'t':8} {'at':5} " + " ".join(f"{x:>9}" for x in NAMES) + "   nearest at last")
        if args.bound:
            for t in levels:
                bounds, lasts = [], []
                for s in seeds:
                    by_step = table[s][t]
                    best = min(by_step, key=lambda k: by_step[k][0])
                    e_true, _, e_gauss, _ = by_step[best]
                    bounds.append((e_true**0.5 + e_gauss**0.5) ** 2)
                    lasts.append(by_step[max(by_step)][0])
                print(
                    f"  t {t:<8.4g} true-to-Gaussian at most {max(bounds):.3g};"
                    f" network-to-true at last {statistics.median(lasts):.3g}"
                )
            continue
        shown = sorted(table[seeds[0]]) if args.all_levels else levels
        for t in shown:
            best_rows, last_rows, nearest = [], [], Counter()
            towards = [0, 0, 0, 0]
            for s in seeds:
                by_step = table[s][t]
                best = min(by_step, key=lambda k: by_step[k][0])
                last = max(by_step)
                b, z = by_step[best], by_step[last]
                best_rows.append(b)
                last_rows.append(z)
                nearest[NAMES[min(range(4), key=lambda i: z[i])]] += 1
                for i in range(4):
                    towards[i] += z[i] < b[i]
            mark = "*" if t in levels else " "
            for tag, group in (("best", best_rows), ("last", last_rows)):
                meds = [statistics.median(g[i] for g in group) for i in range(4)]
                text = " ".join(f"{m:9.3g}" for m in meds)
                counts = ", ".join(f"{k} {v}" for k, v in nearest.most_common())
                tail = counts if tag == "last" else ""
                print(f" {mark}{t:<8.4g} {tag:5} {text}   {tail}")
            fell = ", ".join(f"{NAMES[i]} {towards[i]}" for i in range(4))
            print(f"  {'':8} towards (error fell best to last, of {len(seeds)}): {fell}")


if __name__ == "__main__":
    main()
