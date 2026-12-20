"""Check the R-010 remeasure runs against the stored runs they read (D-033).

For every remeasure run made from configs/h3_rm_*.yaml and seeds 0-4, 10-14 or
20-24 as in H3 step 1, the four stored numbers (err_true, err_copy, gap, rho) on
the "fresh" points must equal the stored run's at every checkpoint and noise
level, every stored checkpoint must be present, and the two new errors must be
finite. Prints one line per config and a total. Saves nothing.

    uv run python scripts/h3_check_remeasure.py
"""

import math
from pathlib import Path

import duckdb

from interlude.config import load_config

TABLE = Path("results/tables/score_errors")
SEEDS = {"r2": [0, 1, 2, 3, 4], "h2_more_n": [0, 1, 2, 3, 4], "c1": [10, 11, 12, 13, 14]}
SEEDS |= {"h2_more_d16": [10, 11, 12, 13, 14], "h2_conf": [20, 21, 22, 23, 24]}
FIELDS = ("err_true", "err_copy", "gap", "rho")


def seeds_of(stored: str) -> list[int]:
    return next(v for k, v in SEEDS.items() if stored.startswith(k))


def rows(run_id: str, new: bool) -> dict[tuple[int, float], tuple[float, ...]]:
    # Stored rows predate the two new columns, so only remeasure rows are asked for them.
    cols = ", ".join(FIELDS + (("err_gaussian_fit", "err_pure_noise") if new else ()))
    query = (
        f"select step, noise_level, {cols} from read_parquet('{TABLE / run_id}/*.parquet',"
        " union_by_name=true) where eval_set = 'fresh'"
    )
    return {(r[0], r[1]): r[2:] for r in duckdb.execute(query).fetchall()}


def main() -> None:
    total_runs = total_rows = bad = 0
    for path in sorted(Path("configs").glob("h3_rm_*.yaml")):
        config = load_config(path)
        assert config.source is not None
        parent = load_config(config.source.config)
        stored = path.stem.removeprefix("h3_rm_")
        n_rows, worst = 0, 0.0
        for seed in seeds_of(stored):
            new, old = rows(config.run_id(seed), True), rows(parent.run_id(seed), False)
            if set(new) != set(old):
                bad += 1
                print(f"  {path.name} seed {seed}: checkpoints or levels differ")
                continue
            for key, values in new.items():
                for a, b in zip(values[:4], old[key][:4], strict=True):
                    worst = max(worst, abs(a - b))
                if not all(math.isfinite(v) for v in values[4:]):
                    bad += 1
                    print(f"  {path.name} seed {seed} {key}: new error not finite")
            n_rows += len(new)
            total_runs += 1
        total_rows += n_rows
        print(f"{path.name:32} rows {n_rows:6}  largest difference {worst:.1e}")
        bad += worst > 0
    print(f"{total_runs} runs, {total_rows} rows, problems: {bad}")


if __name__ == "__main__":
    main()
