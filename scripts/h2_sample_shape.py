"""H2 cause, read in the samples: how the samples are wrong across the dip (`H2_SAMPLES_PLAN.md`).

For each seed, the five member checkpoints of the min, the peak and the fall centre (the
first centre after the peak with copy share at least 0.5) are sampled with the network
alone from their stored starts. Every set must equal its stored W and copy share exactly,
or nothing is read. Centres, min and peak come from the frozen readers: `h2_confirm_read.py`
on the grid (checked against `choose_centres`), or `h2_dense_read.py` with `--dense`.

The data are two round unit-spread blobs at +m and -m, m = (1, ..., 1). With
u = m / sqrt(d), each sample splits into p = x . u (true: near +-sqrt(d), spread 1) and
x_perp = x - p u (true: centred, spread 1 in each of the other d - 1 directions).
Five measures, each as a distance from its true value (larger is worse), averaged over
the five members:

  M1 blob imbalance       |share with p > 0 - 0.5|
  M2 blob position        |mean |p| - sqrt(d)|
  M3 spread along axis    |variance of |p| - 1|
  M4 spread across axis   |mean |x_perp|^2 / (d - 1) - 1|
  M5 between the blobs    share with |p| < sqrt(d)/2, minus its true share

A measure follows the dip in a seed if up = M(peak) - M(min) > 0 and
down = M(fall) - M(peak) < 0. Reported, deciding nothing: each measure's signed value,
the five measures on the samples that are not copies, and W of p alone and of x_perp alone.

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_sample_shape.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/shape_d16_n192
"""

import argparse
import csv
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from h2_cause_mean import choose_centres, run_ids
from h2_cause_swap import draw
from h2_confirm_read import find_dip, on_grid
from h2_dense_read import DENSE_CENTRES, read_cell
from h2_read_stored import RESULTS, Curve, members, read_curve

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
from interlude.train.run import source_run_id

FALL_COPY = 0.5
NEEDED = 4
SECONDS_PER_SET = {False: 10.5, True: 27.0}
NAMES = ("M1", "M2", "M3", "M4", "M5")


def between_true(d: int) -> float:
    """P(|p| < sqrt(d)/2) for p from the true mixture: half N(sqrt d, 1), half N(-sqrt d, 1)."""
    r = math.sqrt(d)

    def phi(z: float) -> float:
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    return phi(r / 2 - r) - phi(-r / 2 - r)


def shape(x: torch.Tensor, d: int) -> dict[str, float]:
    """Signed shape values of one sample set (true values: 0.5, sqrt d, 1, 1, between_true)."""
    u = torch.full((d,), 1 / math.sqrt(d), dtype=x.dtype)
    p = x @ u
    perp = x - p[:, None] * u[None, :]
    a = p.abs()
    return {
        "plus_share": (p > 0).double().mean().item(),
        "abs_p_mean": a.mean().item(),
        "abs_p_var": a.var().item(),
        "perp_sq": (perp.pow(2).sum(1) / (d - 1)).mean().item(),
        "between": (a < math.sqrt(d) / 2).double().mean().item(),
    }


def badness(v: dict[str, float], d: int) -> list[float]:
    """M1 to M5: each signed value's distance from its true value."""
    return [
        abs(v["plus_share"] - 0.5),
        abs(v["abs_p_mean"] - math.sqrt(d)),
        abs(v["abs_p_var"] - 1),
        abs(v["perp_sq"] - 1),
        v["between"] - between_true(d),
    ]


def centres_of(config_path: Path, seeds: list[int], dense: bool) -> dict[int, tuple[int, int, int]]:
    """(min, peak, fall) per seed, by the frozen readers."""
    if dense:
        _, results = read_cell(config_path, seeds, DENSE_CENTRES)
        triples = [(c, peak) for c, _, peak in results]
    else:
        config = load_config(config_path)
        joined = config.source is not None and config.source.kind == "continue"
        shape_path = config.source.config if config.source is not None else config_path
        samples = read_table(RESULTS, SampleMetricRow)
        errors = read_table(RESULTS, ScoreErrorRow)
        curves: list[Curve] = []
        for seed in seeds:
            ids = {config.run_id(seed)} | ({source_run_id(config, seed)} if joined else set())
            rows = {r.step: r for r in samples if r.run_id in ids}
            errs = [r for r in errors if r.run_id in ids]
            curves.append(on_grid(read_curve(shape_path, seed, list(rows.values()), errs)))
        spread = statistics.median(
            max(v) - min(v) for v in zip(*(c.quality for c in curves), strict=True)
        )
        triples = [(c, find_dip(c, spread)[1]) for c in curves]
        check = choose_centres(config_path, seeds)
        for c, peak in triples:
            if (c.centres[peak.low], c.centres[peak.top]) != check[c.seed]:
                raise SystemExit(f"seed {c.seed}: min/peak differ from the frozen reader's")
    out = {}
    for c, peak in triples:
        fall = next(
            (i for i in range(peak.top + 1, len(c.centres)) if c.copies[i] >= FALL_COPY),
            len(c.centres) - 1,
        )
        out[c.seed] = (c.centres[peak.low], c.centres[peak.top], c.centres[fall])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="path stem for .csv and .txt")
    parser.add_argument("--dense", action="store_true", help="centres of h2_dense_read.py")
    parser.add_argument("--check-only", action="store_true", help="reproduce, print no measure")
    parser.add_argument("--rule", action="store_true", help="apply the plan's section 6")
    parser.add_argument("--named", nargs="*", default=[], help="measures named in section 6")
    args = parser.parse_args()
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
    follows: dict[str, int] = defaultdict(int)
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
        u = torch.full((d,), 1 / math.sqrt(d), dtype=fixtures.reference.dtype)
        ref_p = (fixtures.reference @ u)[:, None]
        ref_perp = fixtures.reference - ref_p * u[None, :]
        axis = u[None, :]
        low, top, fall = centres[seed]
        means: dict[str, list[float]] = {}
        for label, centre in (("min", low), ("peak", top), ("fall", fall)):
            per: list[list[float]] = []
            per_kept: list[list[float]] = []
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
                w = sliced_wasserstein(x, fixtures.reference, fixtures.directions)
                copied = nearest_ratio(x, train) < experiment.copy_threshold
                share = copied.double().mean().item()
                row = found[0]
                if w != row.sliced_wasserstein or share != row.copy_share:
                    raise SystemExit(
                        f"seed {seed} step {step}: W {w!r} / copies {share!r} differ from stored"
                        f" {row.sliced_wasserstein!r} / {row.copy_share!r}; nothing is read"
                    )
                if args.check_only:
                    continue
                v = shape(x, d)
                kept = x[~copied]
                vk = shape(kept, d) if kept.shape[0] >= 100 else None
                p = (x @ u)[:, None]
                perp = x - p * u[None, :]
                rec: dict[str, object] = {
                    "seed": seed,
                    "centre": label,
                    "step": step,
                    "w": w,
                    "copy_share": share,
                    "w_axis": sliced_wasserstein(p * u[None, :], ref_p * u[None, :], axis),
                    "w_perp": sliced_wasserstein(perp, ref_perp, fixtures.directions),
                    **v,
                }
                bad = badness(v, d)
                for name, b in zip(NAMES, bad, strict=True):
                    rec[name] = b
                bad_k = badness(vk, d) if vk is not None else [float("nan")] * 5
                for name, b in zip(NAMES, bad_k, strict=True):
                    rec[f"{name}_not_copies"] = b
                records.append(rec)
                per.append(bad)
                per_kept.append(bad_k)
            if not args.check_only:
                means[label] = [statistics.fmean(col) for col in zip(*per, strict=True)]
                means[f"{label}_kept"] = [
                    statistics.fmean(col) for col in zip(*per_kept, strict=True)
                ]
        print(f"seed {seed}: all 15 sets reproduce, {time.time() - began:.0f} s", flush=True)
        if args.check_only:
            continue
        lines.append(f"seed {seed}: min {low:,} peak {top:,} fall {fall:,}")
        for k, name in enumerate(NAMES):
            up = means["peak"][k] - means["min"][k]
            down = means["fall"][k] - means["peak"][k]
            ok = up > 0 and down < 0
            follows[name] += ok
            upk = means["peak_kept"][k] - means["min_kept"][k]
            downk = means["fall_kept"][k] - means["peak_kept"][k]
            lines.append(
                f"  {name}: min {means['min'][k]:.4f} peak {means['peak'][k]:.4f}"
                f" fall {means['fall'][k]:.4f} up {up:+.4f} down {down:+.4f}"
                f"{'  follows' if ok else ''} | not copies up {upk:+.4f} down {downk:+.4f}"
            )
    if args.check_only:
        return
    n = len(args.seeds)
    lines.append("")
    for name in NAMES:
        lines.append(f"{name}: follows the dip in {follows[name]} of {n} seeds")
    if args.rule:
        if args.named:
            for name in args.named:
                verdict = "holds" if follows[name] >= NEEDED else "does not hold"
                lines.append(f"prediction ({name} follows in {NEEDED} of {n}): {verdict}")
        else:
            hit = [m for m in NAMES if follows[m] >= NEEDED]
            verdict = "holds" if not hit else "does not hold"
            lines.append(
                f"prediction (no measure follows in {NEEDED} of {n}): {verdict};"
                f" at {NEEDED} or more: {hit or 'none'}"
            )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, sample shape, {args.config.stem}, seeds {' '.join(map(str, args.seeds))}"
        " (H2_SAMPLES_PLAN.md; exploratory unless the plan says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
