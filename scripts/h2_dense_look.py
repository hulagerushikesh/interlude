"""Sceptic look at H2 widening cells D and F on the dense checkpoints. Exploratory; decides nothing.

The frozen dip rule of `h2_confirm_read.py` (rise > S, fall > max(S, tol)) is applied to every
full five-checkpoint group from 20,126 on, including the every-1,000 checkpoints that the plan
keeps for P2c only. It asks whether the fixed grid of centres misses a short dip. The frozen
reader and its verdicts are not changed; S is copied from each cell's stored read
(`results/tables/h2/wide_*_seeds30-34.txt`). Written by the 29 Dec sceptic pass on F-015 and F-017.

Run from the repo root:
    uv run python scripts/h2_dense_look.py | tee results/tables/h2/dense_look_cells_d_f.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, "scripts")

from h2_read_more import late  # noqa: E402
from h2_read_stored import RESULTS, peaks, read_curve  # noqa: E402

from interlude.config import load_config  # noqa: E402
from interlude.store.records import SampleMetricRow, ScoreErrorRow  # noqa: E402
from interlude.store.tables import read_table  # noqa: E402
from interlude.train.run import source_run_id  # noqa: E402

# The continue config of each cell (it joins the two-part seed) and S from the cell's stored read.
CELLS = [
    ("configs/h2_wide_d32_n128_s33_more.yaml", 0.0342),
    ("configs/h2_wide_w256_d16_n192_s30_more.yaml", 0.0353),
]
SEEDS = range(30, 35)


def main() -> None:
    sys.argv = [sys.argv[0]]
    samples = read_table(RESULTS, SampleMetricRow)
    errors = read_table(RESULTS, ScoreErrorRow)
    print(
        "Exploratory, decides nothing: the frozen dip rule on every full group, "
        "dense checkpoints included."
    )
    for path, s in CELLS:
        config = load_config(Path(path))
        assert config.source is not None
        shape = config.source.config
        print(f"\n{path}  (S = {s})")
        for seed in SEEDS:
            ids = {config.run_id(seed), source_run_id(config, seed)}
            curve = late(
                read_curve(
                    shape,
                    seed,
                    [r for r in samples if r.run_id in ids],
                    [r for r in errors if r.run_id in ids],
                )
            )
            every = peaks(curve)
            dips = [p for p in every if p.rise > s and p.fall > max(s, curve.tol)]
            best = max(dips or every, key=lambda p: p.rise)
            print(
                f"  seed {seed}: dense dip {'yes' if dips else 'no'}; "
                f"low {curve.quality[best.low]:.3f} at {curve.centres[best.low]:,}, "
                f"peak {curve.quality[best.top]:.3f} at {curve.centres[best.top]:,}, "
                f"rise {best.rise:.3f}, fall {best.fall:.3f}, tol {curve.tol:.3f}"
            )


if __name__ == "__main__":
    main()
