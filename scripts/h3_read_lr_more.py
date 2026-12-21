"""H3 step 2a, continuation: read the longer learning-rate pilot once.

Rules fixed in H3_PLAN.md section 4 ("Step 2a, continuation") before the run. Exploratory.
Trains nothing, saves nothing, prints only. Band and crossing rules are those of step 1,
imported unchanged from scripts/h3_read_stored.py.

Self-check first: the pilot's own block (configs/h3_lr_pilot_d8_n256.yaml, seed 100) is
printed again and must match results/tables/h3/step2_pilots.txt exactly, or nothing is read.

Then the pilot and its continuation (configs/h3_lr_more_d8_n256.yaml) are joined by step
and read as one run:
  rule 1  at least one band level crosses (rho > 1/2) by step 3,987,316: "yes";
          otherwise "no"
  rule 2  per band level, the joined run's rho at 3,987,316 against the range over stored
          seeds 0 to 4 (d8-n256 group, learning rate 0.006) of rho at stored step 996,829,
          the same learning rate x steps (0.0015 x 3,987,316 = 0.006 x 996,829). Above the
          range at 4 or 5 of the band levels: "the rate matters"; below at 4 or 5: "the
          smaller rate does worse"; otherwise "unclear"

    uv run python scripts/h3_read_lr_more.py
"""

import contextlib
import io

from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, crossing, load_run, show_run

from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table

STEP2_OUTPUT = RESULTS / "tables" / "h3" / "step2_pilots.txt"
LR_PILOT = "h3_lr_pilot_d8_n256"
LR_MORE = "h3_lr_more_d8_n256"
PILOT_SEED = 100
LAST = 3_987_316
MATCHED = 996_829  # stored step with the same learning rate x steps as LAST
NEEDED = 4  # of the 5 band levels


def self_check(rows: list[ScoreErrorRow]) -> None:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        show_run(load_run("lr-pilot", [LR_PILOT], PILOT_SEED, rows))
    block = buf.getvalue().strip("\n")
    if block not in STEP2_OUTPUT.read_text():
        raise SystemExit("self-check failed: pilot block differs from step 2; nothing read")
    print("Self-check: pilot 2a block of step 2 reproduced exactly.")


def read(rows: list[ScoreErrorRow]) -> None:
    print(f"\nPilot 2a joined with its continuation, seed {PILOT_SEED}")
    run = load_run("lr-more", [LR_PILOT, LR_MORE], PILOT_SEED, rows)
    show_run(run)
    last = max(next(iter(run.rho.values())))
    if last != LAST:
        raise SystemExit(f"last checkpoint is {last:,}, expected {LAST:,}")
    levels = band(run.gaps, GAP_SHARE)
    crossed = [t for t in levels if crossing(run.rho[t]) is not None]
    print(f"\n  Rule 1: {len(crossed)} of {len(levels)} band levels crossed by step {last:,}")
    print(f"  Rule 1 reading: {'yes' if crossed else 'no'}")

    label, configs, seeds = GROUPS[0]
    if label != "d8-n256":
        raise SystemExit("GROUPS[0] is not d8-n256")
    stored = [load_run(label, configs, s, rows) for s in seeds]
    above = below = 0
    print(f"\n  Rule 2: rho at step {last:,} against stored seeds {seeds[0]} to {seeds[-1]}")
    print(f"  at stored step {MATCHED:,}")
    for t in levels:
        here = run.rho[t][last]
        ref = [r.rho[t][MATCHED] for r in stored]
        lo, hi = min(ref), max(ref)
        side = "above" if here > hi else "below" if here < lo else "inside"
        above += side == "above"
        below += side == "below"
        print(f"    t {t:<7.4g} run {here:.3f}  stored {lo:.3f} to {hi:.3f}  {side}")
    if len(levels) != 5:
        print(f"  note: the band has {len(levels)} levels, not 5")
    if above >= NEEDED:
        verdict = "the rate matters"
    elif below >= NEEDED:
        verdict = "the smaller rate does worse"
    else:
        verdict = "unclear"
    print(f"  Rule 2 reading: {verdict} (above {above}, below {below}, of {len(levels)})")


def main() -> None:
    rows = read_table(RESULTS, ScoreErrorRow)
    print("H3 step 2a continuation, exploratory (H3_PLAN.md section 4). '*' marks the band.")
    self_check(rows)
    if not any(r.run_id.startswith("h3-lr-more-") for r in rows):
        print("\nContinuation not run yet; nothing more to read.")
        return
    read(rows)


if __name__ == "__main__":
    main()
