"""H2 cause, half learning rate: is the squeeze, and W's rise, the same size later or smaller?

`H2_LR_PLAN.md`, section 3. For each seed, the half-rate run and its partner at the normal
rate (same seed: same training set, starting network and noise draws) are read with the
frozen code, `h2_dense_read.read_cell`, on the centres 20,126 to 405,038. The partner read
on these centres must give the frozen reader's min and peak (`h2_cause_mean.choose_centres`)
or the script stops. The fall is the first centre after the peak with copy share >= 0.5; a
half-rate run without one stops the script (plan section 8).

At the half-rate run's min, peak and fall (and, reported only, at the partner's own min and
peak steps), the five member sets are redrawn with `h2_trace.draw_traced`; each must equal
its stored W and copy share exactly. c = mean |x_perp|^2 / (d - 1) on the non-copies of the
finished sample (true value 1). The partner's c comes from its stored trace table
(`h2_trace.py`, point "end").

Per seed:
    rise ratio    = (W(peak) - W(min)) half / (W(peak) - W(min)) partner
    squeeze ratio = (c(min) - c(peak)) half / (c(min) - c(peak)) partner
(both 0 if the half-rate run has no dip by the frozen rule, unless --no-zero: D-056 reads
them at the run's own min and peak whatever the dip rule says), each with a standard error
from the five members (delta method), and the peak and fall shift in grid centres.
Category of a median ratio: "smaller" <= 0.5, "partly" 0.5 to 0.75, "same" 0.75 to 1.33,
"larger" above 1.33.

Without --rule it also prints the plan's section 4 chances of passing anyway for a cell of
five: (a) five seeds drawn with replacement from these, ratios taken as exact; (b) the same
with each drawn seed's ratio redrawn from its member-level normal error (seeded).

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_lr_read.py configs/h2_lr_half_d16_n192.yaml \
        --partner configs/h2_conf_d16_n192.yaml --trace results/tables/h2/trace_d16_n192.csv \
        --seeds 20 21 22 23 24 --out results/tables/h2/lr_half_d16_n192
"""

import argparse
import csv
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from h2_cause_mean import choose_centres, run_ids
from h2_dense_read import read_cell
from h2_read_stored import RESULTS, members
from h2_trace import draw_traced, perp_sq

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.measure.copies import nearest_ratio
from interlude.measure.samples import sliced_wasserstein
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train import run as R

CENTRES = [20126, 27172, 36686, 49530, 66872, 90286, 121898, 164578, 222201, 300000, 405038]
FALL_COPY = 0.5
NEEDED = 4
PRIOR_SEED = 20270102
TRIALS = 100_000
CATEGORIES = ("smaller", "partly", "same", "larger")


def category(x: float) -> str:
    return "smaller" if x <= 0.5 else "partly" if x < 0.75 else "same" if x <= 1.33 else "larger"


def ratio_se(a: float, sa: float, b: float, sb: float) -> float:
    """Standard error of a / b by the delta method, a and b independent."""
    return abs(a / b) * math.sqrt((sa / a) ** 2 + (sb / b) ** 2) if a != 0 else sa / abs(b)


def diff_se(x: list[float], y: list[float]) -> float:
    """Standard error of mean(x) - mean(y), five members each."""
    return math.sqrt(statistics.variance(x) / len(x) + statistics.variance(y) / len(y))


def passes(ratios: list[float], cat: str, side: str) -> bool:
    on_side = sum((r < 1) if side == "below" else (r > 1) for r in ratios)
    return category(statistics.median(ratios)) == cat and on_side >= NEEDED


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path, help="the half-rate config")
    parser.add_argument("--partner", type=Path, required=True, help="the normal-rate config")
    parser.add_argument("--trace", type=Path, required=True, help="the partner's trace table")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    parser.add_argument("--check-only", action="store_true", help="partner checks only")
    parser.add_argument(
        "--no-zero",
        action="store_true",
        help="D-056: ratios at each run's own min and peak whatever the dip rule says",
    )
    parser.add_argument("--rule", action="store_true", help="apply the plan's section 6")
    parser.add_argument("--category", choices=CATEGORIES, help="named category (with --rule)")
    parser.add_argument("--side", choices=("below", "above"), help="named side of 1 (--rule)")
    args = parser.parse_args()
    if args.rule and (args.category is None or args.side is None):
        parser.error("--rule needs --category and --side")
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if not args.check_only and (csv_path.exists() or txt_path.exists()):
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    # the partner on the short centre list must match the frozen reader
    frozen = choose_centres(args.partner, args.seeds)
    _, partner = read_cell(args.partner, args.seeds, CENTRES)
    p_at: dict[int, tuple[int, int, int]] = {}
    for curve, _, peak in partner:
        got = (curve.centres[peak.low], curve.centres[peak.top])
        if got != frozen[curve.seed]:
            raise SystemExit(f"partner seed {curve.seed}: {got} differs from frozen {frozen}")
        fall = next(
            i for i in range(peak.top + 1, len(curve.centres)) if curve.copies[i] >= FALL_COPY
        )
        p_at[curve.seed] = (peak.low, peak.top, fall)
    c_partner: dict[tuple[int, int], list[float]] = defaultdict(list)
    with args.trace.open() as f:
        for row in csv.DictReader(f):
            if row["point"] == "end":
                c_partner[(int(row["seed"]), int(row["step"]))].append(float(row["c_not_copies"]))
    for seed, (lo, top, _) in p_at.items():
        for i in (lo, top):
            for step in members(CENTRES[i]):
                if len(c_partner[(seed, step)]) != 1:
                    raise SystemExit(f"partner seed {seed} step {step}: not in the trace table")
    print("partner: min and peak match the frozen reader; trace rows present", flush=True)
    _, half = read_cell(args.config, args.seeds, CENTRES)
    h_at: dict[int, tuple[bool, int, int, int]] = {}
    for curve, dip, peak in half:
        fall = next(
            (i for i in range(peak.top + 1, len(curve.centres)) if curve.copies[i] >= FALL_COPY),
            None,
        )
        if fall is None:
            raise SystemExit(f"half-rate seed {curve.seed}: no fall by 405,038; nothing is read")
        h_at[curve.seed] = (dip, peak.low, peak.top, fall)
    if args.check_only:
        return

    config = load_config(args.config)
    experiment = R.experiment_of(config)
    mixture = mixture_from_config(config.data.mixture)
    schedule = VPSchedule()
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}
    errors = read_table(RESULTS, ScoreErrorRow)
    t_end = experiment.sampler.t_end
    records: list[dict[str, object]] = []
    lines: list[str] = []
    rise_r: dict[int, tuple[float, float]] = {}
    sq_r: dict[int, tuple[float, float]] = {}
    began = time.time()
    p_ids = {s: run_ids(args.partner, s)[1] for s in args.seeds}
    for seed in args.seeds:
        base, ids = run_ids(args.config, seed)
        train = load_or_draw_training_set(
            RESULTS / "datasets" / base / "train.npy",
            mixture,
            config.data.n,
            seed,
            config.data.split,
        )
        d = train.shape[1]
        fixtures = R.build_fixtures(experiment, mixture, train, seed)
        dip, lo, top, fall = h_at[seed]
        plo, ptop, pfall = p_at[seed]
        wanted = {
            "min": CENTRES[lo],
            "peak": CENTRES[top],
            "fall": CENTRES[fall],
            "at_partner_min": CENTRES[plo],
            "at_partner_peak": CENTRES[ptop],
        }
        c_half: dict[str, list[float]] = {}
        w_half: dict[str, list[float]] = {}
        drawn: dict[int, tuple[float, float]] = {}
        for name, centre in wanted.items():
            c_half[name], w_half[name] = [], []
            for step in members(centre):
                if step not in drawn:
                    found = [stored[(i, step)] for i in ids if (i, step) in stored]
                    paths = [
                        q
                        for i in sorted(ids)
                        if (q := R.checkpoint_path(RESULTS, i, step)).exists()
                    ]
                    if len(found) != 1 or len(paths) != 1:
                        raise SystemExit(f"seed {seed} step {step}: rows or checkpoint missing")
                    session = R.new_session(config, seed)
                    R.load_checkpoint(session, paths[0])
                    if session.step != step:
                        raise ValueError(f"checkpoint {step} holds step {session.step}")
                    start = R.sample_start(experiment, d, seed, step)
                    x, _ = draw_traced(
                        network_score(session.model, schedule), experiment, start, [t_end]
                    )
                    w = sliced_wasserstein(x, fixtures.reference, fixtures.directions)
                    copied = nearest_ratio(x, train) < experiment.copy_threshold
                    share = copied.double().mean().item()
                    row = found[0]
                    if w != row.sliced_wasserstein or share != row.copy_share:
                        raise SystemExit(
                            f"seed {seed} step {step}: W / copies differ from stored;"
                            " nothing is read"
                        )
                    drawn[step] = (w, perp_sq(x[~copied]))
                    records.append(
                        {
                            "seed": seed,
                            "step": step,
                            "w": w,
                            "copy_share": share,
                            "c_not_copies": drawn[step][1],
                        }
                    )
                w_half[name].append(drawn[step][0])
                c_half[name].append(drawn[step][1])
        p_rows = {r.step: r for r in stored.values() if r.run_id in p_ids[seed]}
        w_p: dict[str, list[float]] = {}
        for k, i in (("min", plo), ("peak", ptop)):
            values = [p_rows[s].sliced_wasserstein for s in members(CENTRES[i])]
            w_p[k] = [v for v in values if v is not None]
            if len(w_p[k]) != 5:
                raise SystemExit(f"partner seed {seed}: W missing around {CENTRES[i]}")
        c_p = {
            k: [c_partner[(seed, s)][0] for s in members(CENTRES[i])]
            for k, i in (("min", plo), ("peak", ptop))
        }
        rise_p = statistics.fmean(w_p["peak"]) - statistics.fmean(w_p["min"])
        sq_p = statistics.fmean(c_p["min"]) - statistics.fmean(c_p["peak"])
        se_rise_p, se_sq_p = diff_se(w_p["peak"], w_p["min"]), diff_se(c_p["min"], c_p["peak"])
        if dip or args.no_zero:
            rise_h = statistics.fmean(w_half["peak"]) - statistics.fmean(w_half["min"])
            sq_h = statistics.fmean(c_half["min"]) - statistics.fmean(c_half["peak"])
            se_rise_h = diff_se(w_half["peak"], w_half["min"])
            se_sq_h = diff_se(c_half["min"], c_half["peak"])
        else:
            rise_h = sq_h = se_rise_h = se_sq_h = 0.0
        rise_r[seed] = (rise_h / rise_p, ratio_se(rise_h, se_rise_h, rise_p, se_rise_p))
        sq_r[seed] = (sq_h / sq_p, ratio_se(sq_h, se_sq_h, sq_p, se_sq_p))
        sq_matched = statistics.fmean(c_half["at_partner_min"]) - statistics.fmean(
            c_half["at_partner_peak"]
        )
        h_rows = {r.step: r for r in stored.values() if r.run_id in ids}

        def errs(rows_ids: set[str], centre: int) -> dict[float, float]:
            by: dict[float, list[float]] = defaultdict(list)
            for e in errors:
                if e.run_id in rows_ids and e.step in members(centre) and e.eval_set == "fresh":
                    by[e.noise_level].append(e.err_true)
            return {t: statistics.fmean(v) for t, v in sorted(by.items()) if len(v) == 5}

        lines.append(
            f"seed {seed}: half-rate dip {'yes' if dip else 'NO'}; min {CENTRES[lo]:,} peak"
            f" {CENTRES[top]:,} fall {CENTRES[fall]:,} | partner min {CENTRES[plo]:,} peak"
            f" {CENTRES[ptop]:,} fall {CENTRES[pfall]:,} | shift: peak {top - ptop:+d},"
            f" fall {fall - pfall:+d} centres"
        )
        lines.append(
            f"  W: half min {statistics.fmean(w_half['min']):.4f} peak"
            f" {statistics.fmean(w_half['peak']):.4f}, rise {rise_h:+.4f} ± {se_rise_h:.4f};"
            f" partner rise {rise_p:+.4f} ± {se_rise_p:.4f}; rise ratio"
            f" {rise_r[seed][0]:.2f} ± {rise_r[seed][1]:.2f}"
        )
        lines.append(
            f"  c (non-copies): half min {statistics.fmean(c_half['min']):.3f} peak"
            f" {statistics.fmean(c_half['peak']):.3f} fall {statistics.fmean(c_half['fall']):.3f};"
            f" partner min {statistics.fmean(c_p['min']):.3f} peak"
            f" {statistics.fmean(c_p['peak']):.3f}; squeeze half {sq_h:+.3f} ± {se_sq_h:.3f},"
            f" partner {sq_p:+.3f} ± {se_sq_p:.3f}; squeeze ratio {sq_r[seed][0]:.2f} ±"
            f" {sq_r[seed][1]:.2f}; at the partner's own steps {sq_matched / sq_p:.2f}"
        )
        lines.append(
            f"  copy share at peak: half {h_rows[CENTRES[top]].copy_share:.3f}, partner"
            f" {p_rows[CENTRES[ptop]].copy_share:.3f}"
        )
        eh_lo, eh_top = errs(ids, CENTRES[lo]), errs(ids, CENTRES[top])
        ep_lo, ep_top = errs(p_ids[seed], CENTRES[plo]), errs(p_ids[seed], CENTRES[ptop])
        lines.append(
            "  score error (fresh points), min -> peak, half | partner: "
            + "; ".join(
                f"t={t:.3g} {eh_lo[t]:.3f}->{eh_top[t]:.3f} | {ep_lo[t]:.3f}->{ep_top[t]:.3f}"
                for t in eh_lo
                if t in eh_top and t in ep_lo and t in ep_top
            )
        )
        print(f"seed {seed}: all sets reproduce, {time.time() - began:.0f} s", flush=True)

    n = len(args.seeds)
    lines.append("")
    for label, r in (("rise", rise_r), ("squeeze", sq_r)):
        med = statistics.median(v for v, _ in r.values())
        below = sum(v < 1 for v, _ in r.values())
        lines.append(
            f"{label} ratio: median {med:.2f} ({category(med)}); below 1 in {below} of {n};"
            f" dips at half rate {sum(h_at[s][0] for s in args.seeds)} of {n}"
        )
    if args.rule:
        ratios = [sq_r[s][0] for s in args.seeds]
        verdict = "holds" if passes(ratios, args.category, args.side) else "does not hold"
        lines.append(
            f"prediction (squeeze ratio median {args.category}, at least {NEEDED} of {n}"
            f" {args.side} 1): {verdict}"
        )
    else:
        rng = random.Random(PRIOR_SEED)
        seeds = list(args.seeds)
        for label, r in (("rise", rise_r), ("squeeze", sq_r)):
            med = statistics.median(v for v, _ in r.values())
            cat = category(med)
            side = "below" if med < 1 else "above"
            a = b = 0
            for _ in range(TRIALS):
                pick = [rng.choice(seeds) for _ in range(5)]
                a += passes([r[s][0] for s in pick], cat, side)
                b += passes([rng.gauss(r[s][0], r[s][1]) for s in pick], cat, side)
            lines.append(
                f"{label}: category {cat}, side {side}; chance of passing anyway"
                f" (a) {a / TRIALS:.3f} (b) {b / TRIALS:.3f}"
            )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, half learning rate, {args.config.stem} against {args.partner.stem}, seeds"
        f" {' '.join(map(str, args.seeds))} (H2_LR_PLAN.md"
        f"{'; ratios not zeroed, D-056' if args.no_zero else ''})",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
