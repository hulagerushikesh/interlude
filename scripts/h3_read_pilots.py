"""H3 step 2: read the two pilots once, by the rules fixed in H3_PLAN.md section 4.

Approved 21 Dec 2026 (owner: "Approve and run"; D-036). Exploratory. Trains nothing,
saves nothing, prints only. Band and crossing rules are those of step 1, imported
unchanged from scripts/h3_read_stored.py.

Self-check first: the stored d = 8, n = 256, seed 0 block of step 1 is printed again
and must match results/tables/h3/step1_read_stored.txt exactly, or nothing is read.

Pilot 2a (configs/h3_lr_pilot_d8_n256.yaml, learning rate 0.0015, seed 100):
  rule 1  at least one band level crosses (rho > 1/2) by the last checkpoint: "yes";
          otherwise "no"
  rule 2  per band level, the pilot's rho at its last checkpoint against the range over
          stored seeds 0 to 4 (d8-n256 group, learning rate 0.006) of the larger rho at
          stored steps 546,853 and 738,322, which bracket the equal learning rate x steps
          (0.0015 x 2,453,267 = 0.006 x 613,317). Above the range at 4 or 5 of the 5 band
          levels: "the rate matters"; below at 4 or 5: "the smaller rate does worse";
          otherwise "unclear"

Pilot 2b (configs/h3_d32_pilot_n128.yaml, d = 32, learning rate 0.006, seed 100):
  the first grid centre (checkpoints from 20,126 on) with copy share at least 0.9; the
  run length of a d = 32 set is the next centre. If never, that is reported.

    uv run python scripts/h3_read_pilots.py
"""

import contextlib
import io
from pathlib import Path

from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, crossing, load_run, show_run

from interlude.config import load_config
from interlude.store.records import SampleMetricRow, ScoreErrorRow
from interlude.store.tables import read_table

STEP1_OUTPUT = RESULTS / "tables" / "h3" / "step1_read_stored.txt"
LR_PILOT = "h3_lr_pilot_d8_n256"
D32_PILOT = "h3_d32_pilot_n128"
PILOT_SEED = 100
MATCHED = (546_853, 738_322)  # stored checkpoints around step 613,317
NEEDED = 4  # of the 5 band levels
COPY_LINE = 0.9
GRID_FROM = 20_126


def self_check(rows: list[ScoreErrorRow]) -> None:
    label, configs, _ = GROUPS[0]
    if label != "d8-n256":
        raise SystemExit("GROUPS[0] is not d8-n256")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        show_run(load_run(label, configs, 0, rows))
    block = buf.getvalue().strip("\n")
    if block not in STEP1_OUTPUT.read_text():
        raise SystemExit("self-check failed: seed 0 block differs from step 1; nothing read")
    print("Self-check: stored d8-n256 seed 0 block reproduced exactly.")


def pilot_2a(rows: list[ScoreErrorRow]) -> None:
    print(f"\nPilot 2a: {LR_PILOT}, seed {PILOT_SEED}")
    pilot = load_run("lr-pilot", [LR_PILOT], PILOT_SEED, rows)
    show_run(pilot)
    levels = band(pilot.gaps, GAP_SHARE)
    last = max(next(iter(pilot.rho.values())))
    crossed = [t for t in levels if crossing(pilot.rho[t]) is not None]
    print(f"\n  Rule 1: {len(crossed)} of {len(levels)} band levels crossed by step {last:,}")
    print(f"  Rule 1 reading: {'yes' if crossed else 'no'}")

    label, configs, seeds = GROUPS[0]
    stored = [load_run(label, configs, s, rows) for s in seeds]
    above = below = 0
    print(f"\n  Rule 2: pilot rho at step {last:,} against stored seeds {seeds[0]} to {seeds[-1]}")
    print(f"  (larger rho at stored steps {MATCHED[0]:,} and {MATCHED[1]:,})")
    for t in levels:
        here = pilot.rho[t][last]
        ref = [max(r.rho[t][MATCHED[0]], r.rho[t][MATCHED[1]]) for r in stored]
        lo, hi = min(ref), max(ref)
        side = "above" if here > hi else "below" if here < lo else "inside"
        above += side == "above"
        below += side == "below"
        print(f"    t {t:<7.4g} pilot {here:.3f}  stored {lo:.3f} to {hi:.3f}  {side}")
    if len(levels) != 5:
        print(f"  note: the pilot's band has {len(levels)} levels, not 5")
    if above >= NEEDED:
        verdict = "the rate matters"
    elif below >= NEEDED:
        verdict = "the smaller rate does worse"
    else:
        verdict = "unclear"
    print(f"  Rule 2 reading: {verdict} (above {above}, below {below}, of {len(levels)})")


def pilot_2b(rows: list[ScoreErrorRow], metrics: list[SampleMetricRow]) -> None:
    print(f"\nPilot 2b: {D32_PILOT}, seed {PILOT_SEED}")
    run_id = load_config(Path("configs") / f"{D32_PILOT}.yaml").run_id(PILOT_SEED)
    share = {m.step: m.copy_share for m in metrics if m.run_id == run_id}
    if not share or any(v is None for v in share.values()):
        raise SystemExit(f"{run_id}: copy share missing")
    centres = sorted(s for s in share if s >= GRID_FROM)
    print("  copy share at the grid centres:")
    for s in centres:
        print(f"    {s:>9,}  {share[s]:.3f}")
    first = next((s for s in centres if (share[s] or 0.0) >= COPY_LINE), None)
    if first is None:
        print(f"  Reading: copy share never reached {COPY_LINE} by step {centres[-1]:,}")
    else:
        later = [s for s in centres if s > first]
        length = f"{later[0]:,}" if later else "beyond the pilot's last checkpoint"
        print(f"  Reading: first reached {COPY_LINE} at {first:,} ({share[first]:.3f});")
        print(f"  run length of a d = 32, n = 128 set: {length}")
    pilot = load_run("d32-pilot", [D32_PILOT], PILOT_SEED, rows)
    show_run(pilot)


def main() -> None:
    rows = read_table(RESULTS, ScoreErrorRow)
    print("H3 step 2 pilots, exploratory (H3_PLAN.md section 4, D-036). '*' marks the band.")
    self_check(rows)
    pilot_2a(rows)
    pilot_2b(rows, read_table(RESULTS, SampleMetricRow))


if __name__ == "__main__":
    main()
