"""H2 cause from stored score errors: does any level's error rise and then fall with the dip?

`H2_ERROR_PLAN.md`, amended 31 December 2026 (D-050). Same centres, min, peak and fall
centre as `h2_error_track.py` (the frozen reader's code; it stops if they differ), and
the same E_t(c): err_true(t) on fresh points averaged over the five member checkpoints.
A level **follows the dip** in a seed if

    up   = E_t(peak) - E_t(min)  > 0   (worse while W rises), and
    down = E_t(fall) - E_t(peak) < 0   (better while W falls back).

Prints, per seed and level, up and down; per level, in how many seeds it follows the dip;
and, if `--rule` is given, the verdict of the plan's amended section 6 (with `--named t`
for a named level, otherwise the "no single level" form). Reads stored
tables only; prints only.

    uv run python scripts/h2_error_rule.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24
"""

import argparse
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
NEEDED = 4


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--rule", action="store_true", help="apply the amended section 6")
    parser.add_argument("--named", type=float, help="the level named in section 6, if any")
    args = parser.parse_args()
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

    follows: dict[float, int] = defaultdict(int)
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
        fresh = {(r.step, r.noise_level): r.err_true for r in errs if r.eval_set == "fresh"}
        levels = sorted({t for (_, t) in fresh})

        def e(c: int, t: float, fresh: dict = fresh, seed: int = seed) -> float:
            vals = [fresh.get((s, t)) for s in members(c)]
            if any(v is None for v in vals):
                raise SystemExit(f"seed {seed}: err_true missing near step {c} level {t}")
            return statistics.fmean(float(v) for v in vals if v is not None)

        cmin, cpk, cfall = curve.centres[low], curve.centres[top], curve.centres[fall]
        print(
            f"seed {seed}: min {cmin:,} peak {cpk:,} fall {cfall:,};"
            f" W {curve.quality[low]:.4f} -> {curve.quality[top]:.4f} -> {curve.quality[fall]:.4f}"
        )
        for t in levels:
            up = e(cpk, t) - e(cmin, t)
            down = e(cfall, t) - e(cpk, t)
            ok = up > 0 and down < 0
            follows[t] += ok
            print(f"  t {t:<8.4g} up {up:+.4f} down {down:+.4f}{'  follows' if ok else ''}")
    n = len(args.seeds)
    print()
    for t, k in sorted(follows.items()):
        print(f"t {t:<8.4g}: follows the dip in {k} of {n} seeds")
    if args.rule:
        if args.named is None:
            named = [t for t, k in follows.items() if k >= NEEDED]
            verdict = "holds" if not named else "does not hold"
            print(
                f"\nprediction (no level follows the dip in {NEEDED} of {n} seeds): {verdict};"
                f" levels at {NEEDED} or more: {sorted(named) or 'none'}"
            )
        else:
            match = [t for t in follows if abs(t - args.named) < 1e-3 * args.named]
            if len(match) != 1:
                raise SystemExit(f"level {args.named} is not one of the stored levels")
            k = follows[match[0]]
            verdict = "holds" if k >= NEEDED else "does not hold"
            print(
                f"\nprediction (level {match[0]:.4g} follows in {NEEDED} of {n}): {verdict} ({k})"
            )


if __name__ == "__main__":
    main()
