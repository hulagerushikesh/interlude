"""H3 step 1d: describe the leftover direction of the network's low-noise movement.

Implements H3_PLAN.md section 3c (approved 20 Dec 2026, owner: "Approve and run";
D-035). Exploratory and descriptive; decides nothing about H3's predictions.
Trains nothing; reads stored checkpoints; prints only.

Per point, with the exact scores at the noised point x:
  v = net - true,  w = copy - true,  u = noise - true   (noise = -x / s_t^2)
  leftover r = v - alpha w - beta u, alpha and beta the least-squares weights
  over all of a run's points (the step 1c fit, from the vectors themselves).

Self-check first: err_true and err_pure_noise recomputed at the last checkpoint
on the run's own fresh points equal the stored remeasure rows to 1e-12 relative.

Three descriptions, per group and D-028 band level, medians over seeds:
  1 shared       cosine between two seeds' leftovers on the same points (each
                 seed's network on the other's points, with its own training
                 set), mean of the two orders, median over the 10 pairs.
                 >= 0.5 shared, <= 0.1 seed-specific, else mixed. The same for v.
  2 direction    share of sum |r|^2 along the blob axis (1, ..., 1)/sqrt(d), and
                 along the radial direction from the nearer noised blob centre
                 a_t mu_k; about 1/d with no preferred direction. > 3/d
                 concentrated, else no preference. Also the rank correlation
                 over points of |r| with the distance to the nearest a_t x_i.
  3 steady       cosine between the leftover at the last checkpoint and at the
                 stored checkpoint nearest the geometric middle of the run's
                 steps, same points. >= 0.5 steady, <= 0.1 wandering, else mixed.

    uv run python scripts/h3_leftover.py
"""

import math
import statistics
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, load_run

from interlude.config import RunConfig, load_config
from interlude.data.draws import load_or_draw_training_set
from interlude.data.mixtures import GaussianMixture, mixture_from_config
from interlude.exact.scores import score_copying, score_pure_noise, score_true
from interlude.measure.score_errors import scaled_error
from interlude.models.mlp import network_score
from interlude.process.schedule import VPSchedule
from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table
from interlude.train.run import (
    EvalPoints,
    checkpoint_path,
    experiment_of,
    load_checkpoint,
    measured_times,
    new_session,
    score_eval_sets,
)

TOLERANCE = 1e-12
SHARED, SPECIFIC = 0.5, 0.1
SCHEDULE = VPSchedule()
NetFn = Callable[[torch.Tensor, float], torch.Tensor]


def network_at(config: RunConfig, seed: int, step: int) -> NetFn:
    session = new_session(config, seed)
    path = checkpoint_path(RESULTS, config.run_id(seed), step)
    if not path.exists():
        raise SystemExit(f"{path} missing")
    load_checkpoint(session, path)
    return network_score(session.model, SCHEDULE)


def leftover(
    net: NetFn, train: torch.Tensor, mixture: GaussianMixture, x: torch.Tensor, t: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(r, v) at the points x, both (P, d)."""
    a, s = SCHEDULE.a(t), SCHEDULE.s(t)
    true = score_true(x, mixture, a, s)
    v = net(x, t) - true
    w = score_copying(x, train, a, s) - true
    u = score_pure_noise(x, s) - true
    basis = torch.stack([w.flatten(), u.flatten()], dim=1)
    coef = torch.linalg.lstsq(basis, v.flatten()).solution
    return v - coef[0] * w - coef[1] * u, v


def cosine(p: torch.Tensor, q: torch.Tensor) -> float:
    return ((p * q).sum() / (p.norm() * q.norm())).item()


def ranks(z: torch.Tensor) -> torch.Tensor:
    """Ranks 0..P-1, centred at zero, so their cosine is the rank correlation."""
    order = torch.argsort(z)
    out = torch.empty_like(z)
    out[order] = torch.arange(len(z), dtype=z.dtype)
    return out - (len(z) - 1) / 2


def label(c: float, high: str, low: str) -> str:
    return high if c >= SHARED else low if c <= SPECIFIC else "mixed"


class Seed:
    """One seed of a group: its points, training set and networks."""

    def __init__(self, configs: list[RunConfig], seed: int) -> None:
        self.seed = seed
        steps = {st: c for c in configs for st in experiment_of(c).checkpoint_steps}
        last = max(steps)
        middle = math.sqrt(min(steps) * last)
        mid = min(steps, key=lambda st: abs(math.log(st / middle)))
        first = configs[0]
        self.mixture = mixture_from_config(first.data.mixture)
        path = RESULTS / "datasets" / first.run_id(seed) / "train.npy"
        if not path.exists():
            raise SystemExit(f"{path} missing; not drawing a new training set")
        self.train = load_or_draw_training_set(
            path, self.mixture, first.data.n, seed, first.data.split
        )
        self.points: EvalPoints = score_eval_sets(
            experiment_of(first), self.mixture, self.train, seed
        )["fresh"]
        self.last_step, self.last_config = last, steps[last]
        self.net_last = network_at(steps[last], seed, last)
        self.net_mid = network_at(steps[mid], seed, mid)
        self.times = measured_times(experiment_of(first))


def main() -> None:
    torch.set_grad_enabled(False)
    rows = read_table(RESULTS, ScoreErrorRow)
    stored = {(r.run_id, r.step, r.noise_level): r for r in rows if r.eval_set == "fresh"}
    print("H3 step 1d, leftover direction, exploratory and descriptive (H3_PLAN.md 3c, D-035)")
    worst = 0.0
    tally: dict[str, Counter[str]] = {k: Counter() for k in ("shared", "axis", "radial", "steady")}
    for label_g, names, seed_list in GROUPS:
        configs = [load_config(Path("configs") / f"{c}.yaml") for c in names]
        levels = band(load_run(label_g, names, seed_list[0], rows).gaps, GAP_SHARE)
        seeds = [Seed(configs, s) for s in seed_list]
        d = configs[0].data.mixture.dimension
        axis = torch.ones(d, dtype=torch.float64) / math.sqrt(d)
        means = seeds[0].mixture.means
        print(f"\n{label_g} (d {d}, n {configs[0].data.n}), medians over seeds; 1/d = {1 / d:.3f}")
        print(
            "  t        cos r  cos v  (pairs)          axis  radial  (shares)"
            "      rank |r|~dist   steady cos"
        )
        for t in levels:
            a, s = SCHEDULE.a(t), SCHEDULE.s(t)
            own: dict[int, torch.Tensor] = {}
            axis_sh, radial_sh, rank_c, steady = [], [], [], []
            for sd in seeds:
                x = sd.points.at(t)
                r, _ = leftover(sd.net_last, sd.train, sd.mixture, x, t)
                own[sd.seed] = r
                net = sd.net_last(x, t)
                rm = load_config(
                    Path("configs") / f"h3_rm_{names[configs.index(sd.last_config)]}.yaml"
                )
                row = stored[(rm.run_id(sd.seed), sd.last_step, t)]
                assert row.err_pure_noise is not None
                for here, there in (
                    (scaled_error(net, score_true(x, sd.mixture, a, s), s), row.err_true),
                    (scaled_error(net, score_pure_noise(x, s), s), row.err_pure_noise),
                ):
                    worst = max(worst, abs(here - there) / there)
                    if abs(here - there) / there > TOLERANCE:
                        raise SystemExit(f"{label_g} seed {sd.seed} t {t}: {here} vs {there}")
                total = r.pow(2).sum()
                axis_sh.append(((r @ axis).pow(2).sum() / total).item())
                centre = a * means  # (K, d)
                nearer = torch.cdist(x, centre).argmin(dim=1)
                radial = x - centre[nearer]
                radial = radial / radial.norm(dim=1, keepdim=True)
                radial_sh.append(((r * radial).sum(dim=1).pow(2).sum() / total).item())
                dist = torch.cdist(x, a * sd.train).min(dim=1).values
                rank_c.append(cosine(ranks(r.norm(dim=1)), ranks(dist)))
                r_mid, _ = leftover(sd.net_mid, sd.train, sd.mixture, x, t)
                steady.append(cosine(r, r_mid))
            pair_r, pair_v = [], []
            for i, p in enumerate(seeds):
                for q in seeds[i + 1 :]:
                    both_r, both_v = [], []
                    for home, guest in ((p, q), (q, p)):
                        x = home.points.at(t)
                        r_home, v_home = leftover(home.net_last, home.train, home.mixture, x, t)
                        r_guest, v_guest = leftover(
                            guest.net_last, guest.train, guest.mixture, x, t
                        )
                        both_r.append(cosine(r_home, r_guest))
                        both_v.append(cosine(v_home, v_guest))
                    pair_r.append(statistics.fmean(both_r))
                    pair_v.append(statistics.fmean(both_v))
            m = [statistics.median(z) for z in (pair_r, pair_v, axis_sh, radial_sh, rank_c, steady)]
            labels = (
                label(m[0], "shared", "seed-specific"),
                "concentrated" if m[2] > 3 / d else "no preference",
                "concentrated" if m[3] > 3 / d else "no preference",
                label(m[5], "steady", "wandering"),
            )
            for key, lab in zip(tally, labels, strict=True):
                tally[key][lab] += 1
            print(
                f"  {t:<8.4g} {m[0]:6.3f} {m[1]:6.3f}  {labels[0]:13}  {m[2]:6.3f} {m[3]:6.3f}"
                f"  {labels[1][:4]}/{labels[2][:4]}  {m[4]:+10.3f}   {m[5]:6.3f} {labels[3]}"
            )
    print(f"\nself-check: largest relative miss {worst:.1e} (limit {TOLERANCE:g})")
    for key, counts in tally.items():
        print(
            f"{key:7} labels over group-levels: " + ", ".join(f"{k} {v}" for k, v in counts.items())
        )


if __name__ == "__main__":
    main()
