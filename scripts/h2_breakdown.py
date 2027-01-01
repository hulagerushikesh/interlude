"""H2 cause, full breakdown: the fair share of W's rise carried by each kind of sample error.

Implements `docs/research/H2_BREAKDOWN_PLAN.md`. For each seed, the five member checkpoints of
the min, peak and fall centres (`h2_sample_shape.centres_of`, the frozen readers' choice) are
sampled with the network alone from their stored starts; every set must equal its stored W
and copy share exactly, or nothing is read. Copies are left as they are. With m = (1, ..., 1),
u = m / sqrt(d), p = x . u, x_perp = x - p u and a sample's side = sign of p, four corrections
act on the non-copies:

  Q  blob share: reflect (x -> -x) the needed non-copies of the larger side, chosen by a fixed
     seeded draw, so half the samples (to one) have p > 0;
  P  blob position: shift each side's non-copies so their mean is exactly +m or -m;
  A  spread across: on each side, x_perp's deviation from the side's x_perp mean times one
     number, so its mean square per direction is exactly 1;
  L  spread along: on each side, p's deviation from the side's mean times one number, so its
     variance is exactly 1.

Every subset S is applied in the order Q, P, A, L. With five-member means, the rise after S
is D(S) = W_S(peak) - W_S(min), and correction k's share of the rise is its Shapley value,
phi_k = (1 / D(empty)) * sum over S without k of |S|! (3 - |S|)! / 4! * [D(S) - D(S + k)].
The four shares and the part left, D(QPAL) / D(empty), add up to 1.

With --rule and --named, the prediction holds if in at least 4 of the seeds the largest
share of the four belongs to a named correction.

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_breakdown.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/breakdown_d16_n192
"""

import argparse
import csv
import itertools
import math
import statistics
import time
from pathlib import Path

import torch
from h2_cause_mean import run_ids
from h2_cause_swap import draw
from h2_read_stored import RESULTS, members
from h2_sample_shape import centres_of

from interlude.config import load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import mixture_from_config
from interlude.measure.copies import nearest_ratio
from interlude.measure.samples import sliced_wasserstein
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train import run as R

FIXES = ("Q", "P", "A", "L")
SUBSETS = ["".join(c) for n in range(5) for c in itertools.combinations(FIXES, n)]
NEEDED = 4
SMALL_RISE = 0.01
REFLECT_SEED = 20270101
SECONDS_PER_SET = {False: 10.5, True: 18.5}


def apply(x: torch.Tensor, keep: torch.Tensor, fixes: str, draw_seed: int) -> torch.Tensor:
    """x with the corrections in `fixes` applied to its non-copies (keep True), order Q P A L."""
    d = x.shape[1]
    u = torch.full((d,), 1 / math.sqrt(d), dtype=x.dtype)
    m = torch.ones(d, dtype=x.dtype)
    y = x.clone()
    if "Q" in fixes:
        plus = (y @ u) > 0
        extra = int(plus.sum().item()) - y.shape[0] // 2
        if extra != 0:
            pool = torch.nonzero(keep & (plus if extra > 0 else ~plus)).flatten()
            order = torch.randperm(pool.numel(), generator=torch.Generator().manual_seed(draw_seed))
            chosen = pool[order[: abs(extra)]]
            y[chosen] = -y[chosen]
    plus = (y @ u) > 0
    for side, sign in ((plus, 1.0), (~plus, -1.0)):
        rows = keep & side
        if int(rows.sum()) < 2:
            continue
        z = y[rows]
        if "P" in fixes:
            z = z + (sign * m - z.mean(0))
        p = z @ u
        perp = z - p[:, None] * u[None, :]
        if "A" in fixes:
            centre = perp.mean(0)
            dev = perp - centre
            perp = centre + dev / math.sqrt((dev.pow(2).sum(1) / (d - 1)).mean().item())
        if "L" in fixes:
            mu = p.mean()
            p = mu + (p - mu) / math.sqrt(p.var().item())
        y[rows] = p[:, None] * u[None, :] + perp
    return y


def shapley(delta: dict[str, float]) -> dict[str, float]:
    """Shapley value of each fix on the quantity delta(S), as a share of delta('')."""
    out = {}
    for k in FIXES:
        total = 0.0
        for s in SUBSETS:
            if k in s:
                continue
            with_k = "".join(f for f in FIXES if f in s or f == k)
            weight = math.factorial(len(s)) * math.factorial(3 - len(s)) / math.factorial(4)
            total += weight * (delta[s] - delta[with_k])
        out[k] = total / delta[""]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    parser.add_argument("--dense", action="store_true", help="centres of h2_dense_read.py")
    parser.add_argument("--check-only", action="store_true", help="reproduce, print no measure")
    parser.add_argument("--rule", action="store_true", help="apply the plan's section 6")
    parser.add_argument("--named", nargs="*", default=[], choices=FIXES)
    args = parser.parse_args()
    if args.rule and not args.named:
        raise SystemExit("--rule needs --named")
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if not args.check_only and (csv_path.exists() or txt_path.exists()):
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    config = load_config(args.config)
    shape_cfg = load_config(config.source.config) if config.source is not None else config
    experiment = R.experiment_of(shape_cfg)
    mixture = mixture_from_config(shape_cfg.data.mixture)
    schedule = VPSchedule()
    centres = centres_of(args.config, args.seeds, args.dense)
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}
    print(
        f"{len(args.seeds)} seeds x 15 sample sets, about"
        f" {len(args.seeds) * 15 * SECONDS_PER_SET[args.dense] / 60:.0f} minutes",
        flush=True,
    )

    records: list[dict[str, object]] = []
    lines: list[str] = []
    largest: list[str] = []
    began = time.time()
    for seed in args.seeds:
        base, ids = run_ids(args.config, seed)
        train = load_or_draw_training_set(
            RESULTS / "datasets" / base / "train.npy",
            mixture,
            shape_cfg.data.n,
            seed,
            shape_cfg.data.split,
        )
        d = train.shape[1]
        fixtures = R.build_fixtures(experiment, mixture, train, seed)
        low, top, fall = centres[seed]
        w: dict[str, dict[str, float]] = {}
        for label, centre in (("min", low), ("peak", top), ("fall", fall)):
            per: dict[str, list[float]] = {s: [] for s in SUBSETS}
            for step in members(centre):
                found = [stored[(i, step)] for i in ids if (i, step) in stored]
                paths = [
                    q for i in sorted(ids) if (q := R.checkpoint_path(RESULTS, i, step)).exists()
                ]
                if len(found) != 1 or len(paths) != 1:
                    raise SystemExit(
                        f"seed {seed} step {step}: {len(found)} rows, {len(paths)} files"
                    )
                session = R.new_session(shape_cfg, seed)
                R.load_checkpoint(session, paths[0])
                if session.step != step:
                    raise ValueError(f"checkpoint {step} holds step {session.step}")
                start = R.sample_start(experiment, d, seed, step)
                x = draw(network_score(session.model, schedule), experiment, start)
                w0 = sliced_wasserstein(x, fixtures.reference, fixtures.directions)
                copied = nearest_ratio(x, train) < experiment.copy_threshold
                share = copied.double().mean().item()
                row = found[0]
                if w0 != row.sliced_wasserstein or share != row.copy_share:
                    raise SystemExit(
                        f"seed {seed} step {step}: W {w0!r} / copies {share!r} differ from stored"
                        f" {row.sliced_wasserstein!r} / {row.copy_share!r}; nothing is read"
                    )
                if args.check_only:
                    continue
                rec: dict[str, object] = {
                    "seed": seed,
                    "centre": label,
                    "step": step,
                    "copy_share": share,
                    "plus_share": ((x.mean(dim=1)) > 0).double().mean().item(),
                }
                for s in SUBSETS:
                    ws = (
                        w0
                        if s == ""
                        else sliced_wasserstein(
                            apply(x, ~copied, s, REFLECT_SEED + step),
                            fixtures.reference,
                            fixtures.directions,
                        )
                    )
                    rec[f"w_{s or 'none'}"] = ws
                    per[s].append(ws)
                records.append(rec)
            if not args.check_only:
                w[label] = {s: statistics.fmean(v) for s, v in per.items()}
        print(f"seed {seed}: all 15 sets reproduce, {time.time() - began:.0f} s", flush=True)
        if args.check_only:
            continue
        rise = {s: w["peak"][s] - w["min"][s] for s in SUBSETS}
        drop = {s: w["peak"][s] - w["fall"][s] for s in SUBSETS}
        phi, phi_fall = shapley(rise), shapley(drop)
        top_fix = max(FIXES, key=lambda k: phi[k])
        largest.append(top_fix)
        mark = "  (rise below 0.01: mostly noise)" if rise[""] < SMALL_RISE else ""
        lines.append(
            f"seed {seed}: min {low:,} peak {top:,} fall {fall:,}; W {w['min']['']:.4f} /"
            f" {w['peak']['']:.4f} / {w['fall']['']:.4f}, rise {rise['']:+.4f}{mark}"
        )
        lines.append(
            "  rise shares: "
            + " ".join(f"{k} {phi[k]:+.3f}" for k in FIXES)
            + f" left {rise['QPAL'] / rise['']:+.3f}; largest {top_fix}"
        )
        lines.append(
            "  alone: "
            + " ".join(f"{k} {(rise[''] - rise[k]) / rise['']:+.3f}" for k in FIXES)
            + "; fall shares: "
            + " ".join(f"{k} {phi_fall[k]:+.3f}" for k in FIXES)
            + f" left {drop['QPAL'] / drop['']:+.3f}"
        )
        lines.append(
            f"  W after all four: {w['min']['QPAL']:.4f} / {w['peak']['QPAL']:.4f} /"
            f" {w['fall']['QPAL']:.4f}"
        )
    if args.check_only:
        return
    n = len(args.seeds)
    lines.append("")
    lines.append(
        "largest share per seed: "
        + " ".join(largest)
        + "; counts "
        + ", ".join(f"{k} {largest.count(k)}" for k in FIXES)
    )
    if args.rule:
        hits = sum(k in args.named for k in largest)
        lines.append(
            f"prediction ({'/'.join(args.named)} largest in at least {NEEDED} of {n}):"
            f" {'holds' if hits >= NEEDED else 'does not hold'} ({hits} of {n})"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, breakdown, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        " (H2_BREAKDOWN_PLAN.md; exploratory unless it says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
