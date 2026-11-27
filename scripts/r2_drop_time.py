"""Candidate tau_gen readings that do not use the wobble tolerance (exploratory).

B1 (G1_OPTIONS.md, section 4b) showed that the D-024 tau_gen slope is set mostly
by the tolerance, which shrinks as n grows. This script tries readings for the
confirmation plan that use no tolerance at all. They are read on single
checkpoints of the early runs (every 200 steps, 200 to 6,000), because the big
fall in W is many times larger than the checkpoint wobble, so groups are not
needed for it and would blur it.

  S        W at the first early checkpoint (step 200)
  P        the D-024 level: mean group W over the grouped run's grid centres
           (20,126 on) before the tau_mem bracket
  fall-to-P f
           threshold exp(log P + (1 - f) * (log S - log P)): the point that is
           a fraction f of the way from S down to P, on a log scale
  fall-by k
           threshold S / k: W has fallen k times from where it started. Does
           not use P, so it cannot inherit P's dependence on n
  time     the first checkpoint whose W is at or below the threshold and stays
           there for the next two checkpoints, with the crossing placed by
           straight-line interpolation of log W between that checkpoint and the
           one before. A single number, not a bracket

Slopes and the seed bootstrap are as in `r2_slopes.py` (1,000 draws, generator
seed 0). Exploratory, chosen after the five-seed G1 reading and B1; reads stored
rows only, saves nothing, prints only.

    uv run python scripts/r2_drop_time.py --seeds 0 1 2 3 4
"""

import argparse
import math
from pathlib import Path

import numpy as np
from r2_read_early import read_early
from r2_slopes import DRAWS, slope

NS = [256, 512, 1024, 2048]
GUARD = 2


def crossing(steps: list[int], w: list[float], thr: float) -> float | None:
    """Interpolated step where W first falls to `thr` and stays for GUARD more."""
    for i in range(len(w) - GUARD):
        if all(w[i + j] <= thr for j in range(GUARD + 1)):
            if i == 0:
                return float(steps[0])
            a, b = math.log(w[i - 1]), math.log(w[i])
            frac = (a - math.log(thr)) / (a - b) if a != b else 1.0
            return steps[i - 1] + frac * (steps[i] - steps[i - 1])
    return None


def readings(s: float, p: float) -> dict[str, float]:
    out = {}
    for f in (0.5, 0.75, 0.9):
        out[f"fall-to-P {f}"] = math.exp(math.log(p) + (1 - f) * (math.log(s) - math.log(p)))
    for k in (4, 8):
        out[f"fall-by {k}"] = s / k
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    table: dict[str, dict[int, list[float | None]]] = {}
    for seed in args.seeds:
        for n in NS:
            e = read_early(
                Path(f"configs/r2_early_n{n}.yaml"),
                Path(f"configs/r2_stage2g_n{n}.yaml"),
                seed,
                args.results,
            )
            steps = sorted(e.w)
            w = [e.w[t] for t in steps]
            for name, thr in readings(w[0], e.level).items():
                table.setdefault(name, {}).setdefault(seed, []).append(crossing(steps, w, thr))

    for name, by_seed in table.items():
        print(name)
        for seed, taus in by_seed.items():
            cells = "  ".join(f"{t:7,.0f}" if t else "   none" for t in taus)
            print(f"  seed {seed}: {cells}   (n = {', '.join(map(str, NS))})")
        if any(t is None for taus in by_seed.values() for t in taus):
            print("  slope: not fitted; some n never crosses")
            continue
        per_seed = [[float(t) for t in taus if t] for taus in by_seed.values()]
        b = slope(NS * len(per_seed), [t for ts in per_seed for t in ts])
        print(f"  slope {b:.2f}", end="")
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(DRAWS):
            pick = [per_seed[i] for i in rng.integers(0, len(per_seed), len(per_seed))]
            draws.append(slope(NS * len(pick), [t for ts in pick for t in ts]))
        lo95, hi95 = np.percentile(draws, [2.5, 97.5])
        print(f"; 95% seed-bootstrap interval {lo95:.2f} to {hi95:.2f}")


if __name__ == "__main__":
    main()
