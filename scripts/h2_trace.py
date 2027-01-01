"""H2 cause, traced along sampling: where does the peak's squeeze start? (`H2_TRACE_PLAN.md`).

For each seed, the five member checkpoints of the min, the peak and the fall centre
(`h2_sample_shape.centres_of`, the frozen readers' choice) are sampled with the network
from their stored starts, keeping the points at 18 places along the sampling path: the 16
score-error noise levels (already on the sampler's grid), the last sampler time and the
finished (denoised) sample. Every finished set must equal its stored W and copy share
exactly, or nothing is read.

With m = (1, ..., 1), u = m / sqrt(d), p = x . u and x_perp = x - p u, the measure is

    c(t) = mean of |x_perp(t)|^2 / (d - 1),

whose true value is 1 at every t (derived in the plan, section 2: both blob centres lie on
u and a_t^2 + s_t^2 = 1). c is taken on the samples that are not copies at the end, and on
all samples (reported). Five-member means per seed and centre; g(t) = c_min(t) - c_peak(t),
g_end its value on the finished sample. The onset is the first kept point, walking from
t = 3 towards the end, from which g >= g_end / 2 there and at every later point; its band
by s_t: high (s_t >= 0.8), middle (0.3 <= s_t < 0.8), low (s_t < 0.3, and the end).

Trains nothing, changes no stored row, refuses to overwrite its output.

    uv run python scripts/h2_trace.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24 \
        --out results/tables/h2/trace_d16_n192
    uv run python scripts/h2_trace.py --self-test
"""

import argparse
import csv
import math
import statistics
import time
from collections.abc import Sequence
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
from interlude.sample.ode import ScoreFn, denoise, sample_ode_keeping
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table
from interlude.train import run as R

NEEDED = 4
S_HIGH, S_LOW = 0.8, 0.3
END = "end"
SECONDS_PER_SET = {False: 10.5, True: 27.0}
BANDS = ("high", "middle", "low")


def s_of(t: float) -> float:
    """Noise scale s_t = sqrt(1 - exp(-2t))."""
    return math.sqrt(1 - math.exp(-2 * t))


def band(point: float | str) -> str:
    """The noise band of a kept point (the finished sample is low noise)."""
    if point == END:
        return "low"
    s = s_of(float(point))
    return "high" if s >= S_HIGH else "middle" if s >= S_LOW else "low"


def perp_sq(x: torch.Tensor) -> float:
    """c = mean |x_perp|^2 / (d - 1), the spread per direction across the blob axis."""
    d = x.shape[1]
    u = torch.full((d,), 1 / math.sqrt(d), dtype=x.dtype)
    perp = x - (x @ u)[:, None] * u[None, :]
    return (perp.pow(2).sum(1) / (d - 1)).mean().item()


def along(x: torch.Tensor) -> tuple[float, float]:
    """Mean and variance of |p| (true at t: about a_t sqrt d and about 1)."""
    d = x.shape[1]
    a = (x @ torch.full((d,), 1 / math.sqrt(d), dtype=x.dtype)).abs()
    return a.mean().item(), a.var().item()


def draw_traced(
    score: ScoreFn, experiment: R.TrainExperimentConfig, start: torch.Tensor, keep: Sequence[float]
) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """`h2_cause_swap.draw` (same arithmetic), also returning the points at the times in keep."""
    schedule = VPSchedule()
    end, kept = sample_ode_keeping(score, start, R.sampler_grid(experiment), keep)
    t1 = experiment.sampler.t_end
    return denoise(end, score(end, t1), schedule.a(t1), schedule.s(t1)), kept


def onset(points: Sequence[float | str], g: Sequence[float]) -> float | str | None:
    """First point (path order) from which g >= g_end / 2 throughout; None if g_end <= 0."""
    g_end = g[-1]
    if g_end <= 0:
        return None
    for i in range(len(g)):
        if all(v >= g_end / 2 for v in g[i:]):
            return points[i]
    raise AssertionError("unreachable: the last point always qualifies")


def label(point: float | str | None) -> str:
    return "none" if point is None else END if point == END else f"t={float(point):.4g}"


def self_test() -> None:
    """Checks on made-up data (plan section 5)."""
    schedule = VPSchedule()
    gen = torch.Generator().manual_seed(1)
    for d in (16, 32):
        m = torch.ones(d, dtype=torch.float64)
        sign = torch.where(torch.rand(40000, 1, generator=gen) < 0.5, 1.0, -1.0).double()
        x0 = sign * m + torch.randn(40000, d, generator=gen, dtype=torch.float64)
        for t in [0.0001, 0.001, 0.0419, 0.3547, 1.0316, 3.0]:
            c = perp_sq(schedule.noise(x0, t, gen))
            se = math.sqrt(2 / (d - 1)) / math.sqrt(40000)
            assert abs(c - 1) < 5 * se, (d, t, c)
    print("self-test 1: true noised draws give c within 5 SE of 1 at every t (d = 16, 32)")

    config = load_config(Path("configs/h2_conf_d16_n192.yaml"))
    experiment = R.experiment_of(config)

    def made_up(x: torch.Tensor, t: float) -> torch.Tensor:
        return -x * (1 + 0.1 * t) + 0.05 * torch.tanh(3 * x)

    start = torch.randn(500, 16, generator=gen, dtype=torch.float64)
    keep = [*R.measured_times(experiment), experiment.sampler.t_end]
    traced, kept = draw_traced(made_up, experiment, start, keep)
    assert torch.equal(traced, draw(made_up, experiment, start))
    assert sorted(kept) == sorted(keep)
    print("self-test 2: the traced finished sample equals the sampler's own bit for bit")

    pts: list[float | str] = [3.0, 1.0, 0.1, 0.01, END]
    assert onset(pts, [0.0, 0.0, 0.0, 0.3, 0.4]) == 0.01
    assert onset(pts, [0.0, 0.3, 0.1, 0.3, 0.4]) == 0.01
    assert onset(pts, [0.0, 0.3, 0.25, 0.3, 0.4]) == 1.0
    assert onset(pts, [0.5, 0.5, 0.5, 0.5, 0.4]) == 3.0
    assert onset(pts, [0.0, 0.0, 0.0, 0.0, 0.4]) == END
    assert onset(pts, [0.1, 0.2, 0.1, 0.0, -0.1]) is None
    assert [band(p) for p in (3.0, 0.6049, 0.3547, 0.0715, 0.0419, 0.001, END)] == [
        "high",
        "high",
        "middle",
        "middle",
        "low",
        "low",
        "low",
    ]
    print("self-test 3: onset rule and bands on hand-made curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path, help="path stem for .csv and .txt")
    parser.add_argument("--dense", action="store_true", help="centres of h2_dense_read.py")
    parser.add_argument("--check-only", action="store_true", help="reproduce, print no measure")
    parser.add_argument("--self-test", action="store_true", help="made-up data checks only")
    parser.add_argument("--rule", action="store_true", help="apply the plan's section 6")
    parser.add_argument("--named", nargs="*", default=[], choices=BANDS, help="band(s) named")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.config is None or not args.seeds or args.out is None:
        parser.error("config, --seeds and --out are required")
    if args.rule and not args.named:
        parser.error("--rule needs --named")
    csv_path, txt_path = args.out.with_suffix(".csv"), args.out.with_suffix(".txt")
    if not args.check_only and (csv_path.exists() or txt_path.exists()):
        raise SystemExit(f"{csv_path} or {txt_path} exists; results are never overwritten")

    config = load_config(args.config)
    shape_cfg = load_config(config.source.config) if config.source is not None else config
    experiment = R.experiment_of(shape_cfg)
    mixture = mixture_from_config(shape_cfg.data.mixture)
    schedule = VPSchedule()
    times = [*R.measured_times(experiment), experiment.sampler.t_end]
    grid = R.sampler_grid(experiment)
    if any(t not in grid for t in times):
        raise SystemExit("a kept time is not on the sampler grid")
    points: list[float | str] = [*sorted(times, reverse=True), END]
    centres = centres_of(args.config, args.seeds, args.dense)
    stored = {(r.run_id, r.step): r for r in read_table(RESULTS, SampleMetricRow)}
    print(
        f"{len(args.seeds)} seeds x 15 sample sets, about"
        f" {len(args.seeds) * 15 * SECONDS_PER_SET[args.dense] / 60:.0f} minutes",
        flush=True,
    )

    records: list[dict[str, object]] = []
    lines: list[str] = []
    onsets: dict[int, float | str | None] = {}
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
        # per centre: member-level c on non-copies, one list per member
        c_kept: dict[str, list[list[float]]] = {}
        c_all: dict[str, list[list[float]]] = {}
        for name, centre in (("min", low), ("peak", top), ("fall", fall)):
            c_kept[name], c_all[name] = [], []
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
                x, kept = draw_traced(
                    network_score(session.model, schedule), experiment, start, times
                )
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
                ck, ca = [], []
                for pt in points:
                    y = x if pt == END else kept[float(pt)]
                    yk = y[~copied]
                    vk, va = perp_sq(yk), perp_sq(y)
                    am, av = along(yk)
                    t = experiment.sampler.t_end if pt == END else float(pt)
                    records.append(
                        {
                            "seed": seed,
                            "centre": name,
                            "step": step,
                            "point": label(pt),
                            "t": t,
                            "s_t": s_of(t),
                            "c_not_copies": vk,
                            "c_all": va,
                            "abs_p_mean_not_copies": am,
                            "abs_p_true": schedule.a(t) * math.sqrt(d),
                            "abs_p_var_not_copies": av,
                            "copy_share": share,
                            "w": w,
                        }
                    )
                    ck.append(vk)
                    ca.append(va)
                c_kept[name].append(ck)
                c_all[name].append(ca)
        print(f"seed {seed}: all 15 sets reproduce, {time.time() - began:.0f} s", flush=True)
        if args.check_only:
            continue

        def mean5(rows: list[list[float]]) -> list[float]:
            return [statistics.fmean(col) for col in zip(*rows, strict=True)]

        cm, cp, cf = (mean5(c_kept[k]) for k in ("min", "peak", "fall"))
        g = [a - b for a, b in zip(cm, cp, strict=True)]
        gf = [a - b for a, b in zip(cm, cf, strict=True)]
        on = onset(points, g)
        onsets[seed] = on
        on_fall = onset(points, gf)
        loo = []
        for k in range(5):
            mk = mean5([r for j, r in enumerate(c_kept["min"]) if j != k])
            pk = mean5([r for j, r in enumerate(c_kept["peak"]) if j != k])
            o = onset(points, [a - b for a, b in zip(mk, pk, strict=True)])
            loo.append("none" if o is None else band(o))
        am_, ap_ = mean5(c_all["min"]), mean5(c_all["peak"])
        g_all = [a - b for a, b in zip(am_, ap_, strict=True)]
        lines.append(
            f"seed {seed}: min {low:,} peak {top:,} fall {fall:,}; g_end {g[-1]:+.4f};"
            f" onset {label(on)} ({'none' if on is None else band(on)});"
            f" leaving one member out: {' '.join(loo)};"
            f" fall onset {label(on_fall)} ({'none' if on_fall is None else band(on_fall)});"
            f" all-samples onset {label(onset(points, g_all))}"
        )
        for i, pt in enumerate(points):
            step_share = (g[i] - (g[i - 1] if i else 0.0)) / g[-1] if g[-1] != 0 else math.nan
            s_pt = s_of(experiment.sampler.t_end if pt == END else float(pt))
            lines.append(
                f"  {label(pt):>10} s_t {s_pt:.3f}"
                f"  c min {cm[i]:.4f} peak {cp[i]:.4f} fall {cf[i]:.4f}"
                f"  g {g[i]:+.4f} ({g[i] / g[-1] if g[-1] else math.nan:+.2f} of end,"
                f" step {step_share:+.2f})  all-samples g {g_all[i]:+.4f}"
            )
    if args.check_only:
        return
    n = len(args.seeds)
    lines.append("")
    counts = {b: sum(o is not None and band(o) == b for o in onsets.values()) for b in BANDS}
    none = sum(o is None for o in onsets.values())
    lines.append(
        "onset bands: " + ", ".join(f"{b} {counts[b]}" for b in BANDS) + f", none {none} of {n}"
    )
    if args.rule:
        hits = sum(o is not None and band(o) in args.named for o in onsets.values())
        verdict = "holds" if hits >= NEEDED else "does not hold"
        lines.append(
            f"prediction (onset in {' or '.join(args.named)} in {NEEDED} of {n}):"
            f" {hits} of {n}, {verdict}"
        )
    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    header = [
        f"H2 cause, trace along sampling, {args.config.stem}, seeds"
        f" {' '.join(map(str, args.seeds))} (H2_TRACE_PLAN.md; exploratory unless the plan"
        " says otherwise)",
        "",
    ]
    text = "\n".join(header + lines) + "\n"
    with txt_path.open("x") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
