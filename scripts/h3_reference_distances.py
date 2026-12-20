"""H3 step 1c: does pure noise explain the rest of the low-noise movement?

Implements H3_PLAN.md section 3b (approved 20 Dec 2026, owner: "Approve and run";
D-034). Exploratory. Trains nothing; prints only.

For each run of H3 step 1 and each of the 16 levels, on the run's own "fresh"
points (rebuilt with the functions the stored rows came from), two
reference-to-reference distances in the stored scale c = s_t^2 / (P d):

  D_tn = c |noise - true|^2      pure noise is -x / s_t^2 (B4; D-033)
  D_cn = c |copy - noise|^2

Self-check first: gap = c |copy - true|^2 recomputed here must equal the stored
gap at every run and level to 1e-12 relative, or the script stops.

Reading (derived here). With v = net - true, w = copy - true, u = noise - true:
  c v.w = rho gap,  c v.u = (err_true + D_tn - err_noise) / 2,
  c w.u = (gap + D_tn - D_cn) / 2,
  G = [[gap, c w.u], [c w.u, D_tn]],  b = (c v.w, c v.u),  (alpha, beta) = G^-1 b
  in-plane = alpha c v.w + beta c v.u   (the part of err_true along w and u)
  off-plane share = 1 - in-plane / err_true
  off-line share (F-008) = 1 - rho^2 gap / err_true
  overlap cos = c w.u / sqrt(gap D_tn)
Checked on every row: 0 <= off-plane <= off-line, up to 1e-9.

Rule (section 3b, fixed before the distances existed): per group and D-028 band
level, medians over seeds at the last checkpoint.
  group "explains"  off-plane <= 0.1 and beta > 0 at every band level
  group "does not"  off-plane >= 0.5 x off-line at every band level
  a level with median |cos| > 0.95 is "cannot separate"; its group counts as neither
  overall: "explains" or "does not" if at least 8 of 10 groups say so, else "partly"

    uv run python scripts/h3_reference_distances.py
"""

import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, load_run

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.exact.scores import score_copying, score_pure_noise, score_true
from interlude.measure.score_errors import scaled_error
from interlude.process.schedule import VPSchedule
from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import experiment_of, measured_times, score_eval_sets

GAP_TOLERANCE = 1e-12
ROUNDING = 1e-9
OFF_PLANE_MAX, HALF, COS_MAX, GROUPS_NEEDED = 0.1, 0.5, 0.95, 8


def distances(config_name: str, seed: int) -> dict[float, tuple[float, float, float]]:
    """Level -> (D_tn, D_cn, gap) on the stored run's fresh points."""
    config = load_config(Path("configs") / f"{config_name}.yaml")
    path = RESULTS / "datasets" / config.run_id(seed) / "train.npy"
    if not path.exists():
        raise SystemExit(f"{path} missing; not drawing a new training set")
    mixture = mixture_from_config(config.data.mixture)
    train_set = load_or_draw_training_set(path, mixture, config.data.n, seed, config.data.split)
    experiment = experiment_of(config)
    fresh = score_eval_sets(experiment, mixture, train_set, seed)["fresh"]
    schedule = VPSchedule()
    out = {}
    for t in measured_times(experiment):
        x = fresh.at(t)
        a, s = schedule.a(t), schedule.s(t)
        true = score_true(x, mixture, a, s)
        copy = score_copying(x, train_set, a, s)
        noise = score_pure_noise(x, s)
        out[t] = (
            scaled_error(noise, true, s),
            scaled_error(copy, noise, s),
            scaled_error(copy, true, s),
        )
    return out


def decompose(
    e_true: float, rho: float, gap: float, e_noise: float, d_tn: float, d_cn: float
) -> tuple[float, float, float, float, float]:
    """(off-plane share, off-line share, alpha, beta, cos) for one row."""
    vw = rho * gap
    vu = (e_true + d_tn - e_noise) / 2
    wu = (gap + d_tn - d_cn) / 2
    det = gap * d_tn - wu * wu
    alpha = (d_tn * vw - wu * vu) / det
    beta = (gap * vu - wu * vw) / det
    off_plane = 1 - (alpha * vw + beta * vu) / e_true
    off_line = 1 - rho * rho * gap / e_true
    return off_plane, off_line, alpha, beta, wu / math.sqrt(gap * d_tn)


def main() -> None:
    torch.set_grad_enabled(False)
    rows = read_table(RESULTS, ScoreErrorRow)
    print("H3 step 1c, reference distances, exploratory (H3_PLAN.md 3b, D-034)")
    worst_gap = worst_order = 0.0
    verdicts = []
    for label, configs, seeds in GROUPS:
        stored_runs = [load_run(label, configs, s, rows) for s in seeds]
        levels = band(stored_runs[0].gaps, GAP_SHARE)
        rm_ids = {
            load_config(Path("configs") / f"h3_rm_{c}.yaml").run_id(s): s
            for c in configs
            for s in seeds
        }
        by_seed: dict[int, dict[float, dict[int, ScoreErrorRow]]] = {
            s: defaultdict(dict) for s in seeds
        }
        for r in rows:
            if r.run_id in rm_ids and r.eval_set == "fresh":
                by_seed[rm_ids[r.run_id]][r.noise_level][r.step] = r
        # level -> list over seeds of (off-plane, off-line, alpha, beta, cos)
        table: dict[float, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        for s in seeds:
            dist = distances(configs[0], s)
            for t, (d_tn, d_cn, gap_here) in dist.items():
                for r in by_seed[s][t].values():
                    assert r.gap is not None
                    miss = abs(gap_here - r.gap) / r.gap
                    worst_gap = max(worst_gap, miss)
                    if miss > GAP_TOLERANCE:
                        raise SystemExit(f"{label} seed {s} t {t}: gap {gap_here} vs {r.gap}")
                last = by_seed[s][t][max(by_seed[s][t])]
                assert last.rho is not None and last.gap is not None
                assert last.err_pure_noise is not None
                got = decompose(last.err_true, last.rho, last.gap, last.err_pure_noise, d_tn, d_cn)
                worst_order = max(worst_order, -got[0], got[0] - got[1])
                if got[0] < -ROUNDING or got[0] > got[1] + ROUNDING:
                    raise SystemExit(f"{label} seed {s} t {t}: off-plane {got[0]} out of range")
                table[t].append(got)

        d, n = stored_runs[0].d, stored_runs[0].n
        print(f"\n{label} (d {d}, n {n}), medians over {len(seeds)} seeds, last checkpoint")
        print("  t        off-plane  off-line   copy wt  noise wt   overlap cos")
        explains = does_not = True
        for t in sorted(table):
            med = [statistics.median(g[i] for g in table[t]) for i in range(5)]
            cos_abs = statistics.median(abs(g[4]) for g in table[t])
            mark = "*" if t in levels else " "
            flag = "  cannot separate" if cos_abs > COS_MAX else ""
            print(
                f" {mark}{t:<8.4g} {med[0]:9.3f} {med[1]:9.3f} {med[2]:9.3f}"
                f" {med[3]:9.3f} {med[4]:12.3f}{flag}"
            )
            if t in levels:
                if cos_abs > COS_MAX:
                    explains = does_not = False
                explains &= med[0] <= OFF_PLANE_MAX and med[3] > 0
                does_not &= med[0] >= HALF * med[1]
        verdict = "explains" if explains else "does not" if does_not else "neither"
        verdicts.append(verdict)
        print(f"  group: {verdict}")

    print(f"\nself-check: largest relative gap miss {worst_gap:.1e} (limit {GAP_TOLERANCE:g})")
    print(f"ordering check: largest violation {worst_order:.1e} (limit {ROUNDING:g})")
    n_ex, n_not = verdicts.count("explains"), verdicts.count("does not")
    overall = (
        "explains"
        if n_ex >= GROUPS_NEEDED
        else "does not explain"
        if n_not >= GROUPS_NEEDED
        else "partly"
    )
    print(f"groups: explains {n_ex}, does not {n_not}, neither {len(verdicts) - n_ex - n_not}")
    print(f"overall (rule of H3_PLAN.md 3b): pure noise {overall}")


if __name__ == "__main__":
    main()
