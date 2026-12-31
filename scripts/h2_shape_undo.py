"""H2 cause, undo the shrinking: how much of W's rise is left once the spread is put right.

Implements `docs/research/H2_UNDO_PLAN.md`. For each seed, the five member checkpoints of the
min, peak and fall centres (from `h2_sample_shape.centres_of`, the frozen readers' choice) are
sampled with the network alone from their stored starts; every set must equal its stored W
and copy share exactly, or nothing is read. Copies are left as they are. For the non-copies,
with u = m / sqrt(d), p = x . u and x_perp = x - p u:

  across  x_perp times one number per set, so mean |x_perp|^2 / (d - 1) is exactly 1;
  along   on each side of 0 (p > 0, p <= 0), p's deviation from that side's mean times one
          number per side, so its variance is exactly 1;
  both    the two together.

W of each corrected set uses the stored W's reference set and directions. Per seed, with
five-member means, the share of the rise left is L_k = [W_k(peak) - W_k(min)] / [W(peak) - W(min)]
and the share of the fall left is [W_k(peak) - W_k(fall)] / [W(peak) - W(fall)].

A cell's category by the median of L_both: "most" (at most 0.25), "part" (between), "little"
(at least 0.75). With --rule, the prediction holds if the median lies in --category and at
least 4 of the seeds lie on the --side of 0.5 ("below" or "above").

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_shape_undo.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/undo_d16_n192
"""

import argparse
import csv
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

NEEDED = 4
SMALL_RISE = 0.01
KINDS = ("across", "along", "both")
SECONDS_PER_SET = 12.0


def category(median: float) -> str:
    if median <= 0.25:
        return "most"
    if median >= 0.75:
        return "little"
    return "part"


def corrected(x: torch.Tensor, keep: torch.Tensor, kind: str) -> tuple[torch.Tensor, list[float]]:
    """x with its non-copies (keep True) stretched as `kind` says; returns the factors used."""
    d = x.shape[1]
    u = torch.full((d,), 1 / math.sqrt(d), dtype=x.dtype)
    p = x @ u
    perp = x - p[:, None] * u[None, :]
    factors: list[float] = []
    if kind in ("across", "both"):
        f = 1 / math.sqrt((perp[keep].pow(2).sum(1) / (d - 1)).mean().item())
        perp = torch.where(keep[:, None], perp * f, perp)
        factors.append(f)
    if kind in ("along", "both"):
        p = p.clone()
        for side in (p > 0, p <= 0):
            chosen = keep & side
            if int(chosen.sum()) < 2:
                factors.append(1.0)
                continue
            mu = p[chosen].mean()
            g = 1 / math.sqrt(p[chosen].var().item())
            p[chosen] = mu + g * (p[chosen] - mu)
            factors.append(g)
    return p[:, None] * u[None, :] + perp, factors


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    parser.add_argument("--check-only", action="store_true", help="reproduce, print no measure")
    parser.add_argument("--rule", action="store_true", help="apply the plan's section 6")
    parser.add_argument("--category", choices=["most", "part", "little"])
    parser.add_argument("--side", choices=["below", "above"])
    args = parser.parse_args()
    if args.rule and (args.category is None or args.side is None):
        raise SystemExit("--rule needs --category and --side")
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if not args.check_only and (csv_path.exists() or txt_path.exists()):
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    config = load_config(args.config)
    shape_cfg = load_config(config.source.config) if config.source is not None else config
    experiment = R.experiment_of(shape_cfg)
    mixture = mixture_from_config(shape_cfg.data.mixture)
    schedule = VPSchedule()
    centres = centres_of(args.config, args.seeds, False)
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}
    print(
        f"{len(args.seeds)} seeds x 15 sample sets, about"
        f" {len(args.seeds) * 15 * SECONDS_PER_SET / 60:.0f} minutes",
        flush=True,
    )

    records: list[dict[str, object]] = []
    lines: list[str] = []
    left: list[float] = []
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
            per: dict[str, list[float]] = {k: [] for k in ("none", *KINDS)}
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
                    "w": w0,
                }
                per["none"].append(w0)
                for kind in KINDS:
                    xk, factors = corrected(x, ~copied, kind)
                    wk = sliced_wasserstein(xk, fixtures.reference, fixtures.directions)
                    rec[f"w_{kind}"] = wk
                    rec[f"factors_{kind}"] = " ".join(f"{v:.4f}" for v in factors)
                    per[kind].append(wk)
                records.append(rec)
            if not args.check_only:
                w[label] = {k: statistics.fmean(v) for k, v in per.items()}
        print(f"seed {seed}: all 15 sets reproduce, {time.time() - began:.0f} s", flush=True)
        if args.check_only:
            continue
        rise = w["peak"]["none"] - w["min"]["none"]
        drop = w["peak"]["none"] - w["fall"]["none"]
        mark = "  (rise below 0.01: mostly noise)" if rise < SMALL_RISE else ""
        lines.append(
            f"seed {seed}: min {low:,} peak {top:,} fall {fall:,};"
            f" W {w['min']['none']:.4f} / {w['peak']['none']:.4f} / {w['fall']['none']:.4f},"
            f" rise {rise:+.4f}{mark}"
        )
        for kind in KINDS:
            lk = (w["peak"][kind] - w["min"][kind]) / rise
            fk = (w["peak"][kind] - w["fall"][kind]) / drop
            if kind == "both":
                left.append(lk)
            lines.append(
                f"  {kind:<6} W {w['min'][kind]:.4f} / {w['peak'][kind]:.4f} /"
                f" {w['fall'][kind]:.4f}; rise left {lk:+.3f}; fall left {fk:+.3f}"
            )
    if args.check_only:
        return
    median = statistics.median(left)
    below = sum(v < 0.5 for v in left)
    lines += [
        "",
        f"L_both per seed: {' '.join(f'{v:+.3f}' for v in left)}",
        f"median L_both {median:+.3f}: category {category(median)};"
        f" below 0.5 in {below} of {len(left)} seeds",
    ]
    if args.rule:
        on_side = below if args.side == "below" else len(left) - below
        ok = category(median) == args.category and on_side >= NEEDED
        lines.append(
            f"prediction (category {args.category}, at least {NEEDED} of {len(left)}"
            f" {args.side} 0.5): {'holds' if ok else 'does not hold'}"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, undo the shrinking, {args.config.stem}, seeds"
        f" {' '.join(map(str, args.seeds))}"
        " (H2_UNDO_PLAN.md; exploratory unless it says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
