"""Gate G1 slopes: how the two R2 times grow with n, from the grouped runs (D-023).

For each config (one per n) and each seed, reads tau_mem and tau_gen with
`r2_read_groups.py` and takes each bracket (a, b] as one number, its geometric
middle sqrt(a * b). A bracket "later than" the last checkpoint is a lower bound;
a bracket starting at 0 (the rule already held at the first group centre) is an
upper bound only, and has no middle. A slope is fitted only when every n has a
middle; otherwise the script says which n is missing and why.

  slope   least-squares straight line through log(tau) against log(n); the power
          of n (about 1 for tau_mem in the source, Fig. 9 inset; about 0 for
          tau_gen). Also fitted through the low ends and the high ends of the
          brackets, to show how much the bracket width alone can move it.

With --early (one early config per grouped config, same order), tau_gen is read
with D-024 from the early runs (`r2_read_early.py`) instead of D-023; tau_mem
is unchanged.

With --common-tol (B1 in G1_OPTIONS.md, needs --early; exploratory, chosen after
the five-seed G1 reading), every n within a seed reads tau_gen at one shared
tolerance instead of its own: "largest-n" uses that seed's tolerance at the
largest n, "mean" the mean of that seed's tolerances. The D-023/D-024
tolerance shrinks with n, which by itself makes tau_gen read earlier at small
n; this removes that.

With one seed there is no bootstrap interval (R2_DESIGN, "How Gate G1 is read");
with several, whole seeds are resampled 1,000 times (fixed generator seed 0).

Exploratory; reads stored rows only, saves nothing, prints only.

    uv run python scripts/r2_slopes.py configs/r2_stage2g_n256.yaml \\
        configs/r2_stage2g_n512.yaml configs/r2_stage2g_n1024.yaml \\
        configs/r2_stage2g_n2048.yaml --seeds 0
"""

import argparse
import math
from pathlib import Path

import numpy as np
from r2_read_early import read_early
from r2_read_groups import read_groups

from interlude.config import load_config

DRAWS = 1000


def ends(steps: list[int], index: int | None) -> tuple[float | None, float | None]:
    """(low, high) of the bracket ending at `index`; None where it is open."""
    if index is None:
        return float(steps[-1]), None
    return (float(steps[index - 1]) if index > 0 else None), float(steps[index])


def slope(ns: list[int], taus: list[float]) -> float:
    return float(np.polyfit(np.log(ns), np.log(taus), 1)[0])


def common_tol(rule: str | None, ns: list[int], tols: list[float]) -> float | None:
    """One tolerance shared by every n of a seed (B1), or None to keep each n's own."""
    if rule is None:
        return None
    if rule == "largest-n":
        return tols[ns.index(max(ns))]
    return float(np.mean(tols))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--early", type=Path, nargs="+")
    parser.add_argument("--common-tol", choices=["largest-n", "mean"])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.early and len(args.early) != len(args.configs):
        raise SystemExit("--early needs one early config per grouped config")
    if args.common_tol and not args.early:
        raise SystemExit("--common-tol needs --early")

    table: dict[str, dict[int, list[tuple[int, float | None, float | None]]]] = {
        "tau_mem": {},
        "tau_gen": {},
    }
    for seed in args.seeds:
        ns = [load_config(path).data.n for path in args.configs]
        groups = [read_groups(path, seed, args.results) for path in args.configs]
        shared = common_tol(args.common_tol, ns, [g.tol for g in groups])
        if shared is not None:
            print(f"seed {seed}: shared tolerance ({args.common_tol}) {shared:.4f}")
        for k, path in enumerate(args.configs):
            n, g = ns[k], groups[k]
            low, high = ends(g.centres, g.mem_at)
            table["tau_mem"].setdefault(seed, []).append((n, low, high))
            if args.early:
                e = read_early(args.early[k], path, seed, args.results)
                low, high = ends(e.centres, e.gen_at(g.tol if shared is None else shared))
            else:
                low, high = ends(g.centres, g.gen_at(g.tol))
            table["tau_gen"].setdefault(seed, []).append((n, low, high))

    for name, by_seed in table.items():
        print(name)
        for seed, rows in by_seed.items():
            for n, low, high in rows:
                if low is not None and high is not None:
                    mid = math.sqrt(low * high)
                    print(
                        f"  seed {seed} n {n:>5}: ({low:,.0f}, {high:,.0f}]  "
                        f"middle {mid:,.0f}  tau/n {mid / n:.0f}"
                    )
                elif high is None:
                    print(f"  seed {seed} n {n:>5}: later than {low:,.0f} (lower bound)")
                else:
                    print(
                        f"  seed {seed} n {n:>5}: at or before {high:,.0f} "
                        "(first group; upper bound)"
                    )
        closed = {s: rows for s, rows in by_seed.items() if all(lo and hi for _, lo, hi in rows)}
        if len(closed) < len(by_seed):
            print("  slope: not fitted; some n has an open bracket (above)")
            print()
            continue
        per_seed = []
        for rows in closed.values():
            ns = [n for n, _, _ in rows]
            mids = [math.sqrt((lo or 0) * (hi or 0)) for _, lo, hi in rows]
            per_seed.append(
                (ns, mids, [lo or 0.0 for _, lo, _ in rows], [hi or 0.0 for _, _, hi in rows])
            )
        ns_all = [n for ns, *_ in per_seed for n in ns]
        print(
            "  slope through middles "
            f"{slope(ns_all, [t for _, m, _, _ in per_seed for t in m]):.2f}",
            end="",
        )
        print(
            f"; through low ends {slope(ns_all, [t for *_, lo, _ in per_seed for t in lo]):.2f}"
            f"; through high ends {slope(ns_all, [t for *_, hi in per_seed for t in hi]):.2f}"
        )
        if len(per_seed) > 1:
            rng = np.random.default_rng(0)
            draws = []
            for _ in range(DRAWS):
                pick = [per_seed[i] for i in rng.integers(0, len(per_seed), len(per_seed))]
                draws.append(
                    slope([n for ns, *_ in pick for n in ns], [t for _, m, _, _ in pick for t in m])
                )
            lo95, hi95 = np.percentile(draws, [2.5, 97.5])
            print(f"  95% seed-bootstrap interval {lo95:.2f} to {hi95:.2f}")
        else:
            print("  one seed: no bootstrap interval")
        print()


if __name__ == "__main__":
    main()
