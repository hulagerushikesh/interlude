"""H2 widening: read a length pilot once, by H2_WIDEN_PLAN.md section 3.

Approved 21 Dec 2026 (owner: "Approve and run"; D-038). Exploratory. Trains nothing,
saves nothing, prints only.

  rule 1  the first grid centre (checkpoints from 20,126 on) with copy share at least
          0.9 is c; the cell's runs end at the next centre after c, with its group of five
  rule 2  if the copy share never reaches 0.9, the cell does not start
  rule 3  W (sliced Wasserstein) at the centres, with the copying floor and the
          perfect-sample floor, is shown and changes nothing

    uv run python scripts/h2_widen_pilot_read.py configs/h2_pilot_adam_d16_n192.yaml
"""

import argparse
from pathlib import Path

from interlude.config import load_config
from interlude.store.records import SampleMetricRow
from interlude.store.tables import read_table

RESULTS = Path("results")
SEED = 100
COPY_LINE = 0.9
GRID_FROM = 20_126


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    run_id = load_config(args.config).run_id(SEED)
    rows = {m.step: m for m in read_table(RESULTS, SampleMetricRow) if m.run_id == run_id}
    if not rows:
        raise SystemExit(f"{run_id}: no sample metrics stored")
    centres = sorted(s for s in rows if s >= GRID_FROM)
    print(f"H2 widening length pilot, exploratory (H2_WIDEN_PLAN.md section 3): {run_id}")
    print(f"perfect-sample floor (sw_floor) {rows[centres[0]].sw_floor:.4f}")
    print("     step   copy share   W")
    for s in centres:
        m = rows[s]
        if m.copy_share is None or m.sliced_wasserstein is None:
            raise SystemExit(f"{run_id} step {s}: copy share or W missing")
        print(f"  {s:>9,}   {m.copy_share:.3f}       {m.sliced_wasserstein:.4f}")
    first = next((s for s in centres if (rows[s].copy_share or 0.0) >= COPY_LINE), None)
    if first is None:
        print(
            f"Rule 2: copy share never reached {COPY_LINE} by {centres[-1]:,}; "
            "the cell does not start"
        )
        return
    later = [s for s in centres if s > first]
    beyond = "beyond the pilot's last checkpoint (grid carried on one step)"
    end = f"{later[0]:,}" if later else beyond
    print(
        f"Rule 1: first reached {COPY_LINE} at {first:,} ({rows[first].copy_share:.3f}); "
        f"runs end at {end}"
    )


if __name__ == "__main__":
    main()
