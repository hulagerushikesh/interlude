# Sceptic pass on F-026 and F-027 (sample shape across the H2 dip)

Sceptic role, 31 December 2026. Read: `CLAUDE.md`, `docs/PROGRESS.md` (end), `docs/research/H2_SAMPLES_PLAN.md`, F-024 to F-027 in `docs/research/FINDINGS.md`, D-051, `scripts/h2_sample_shape.py`, the three shape tables (`.csv`, `.txt`) and both run logs. Two short scratch readings were run (nice 10, one at a time, under 6 minutes each, nothing written into the repo; scripts kept in the shared notes folder under `sceptic-F-026-F-027-scripts/`). Nothing in FINDINGS, plans, `src/`, `tests/` or `web/` was changed; nothing committed.

## 1. Verdict per finding

**F-026 (exploratory): passes with changed wording.** Every count and range in it checks out from the tables except one: the title's "20 to 38% too small" should be **18 to 38%** (peak per-direction mean square 0.622 to 0.815). Three things need rewording:

1. **"Follows the dip" is the wrong description.** The across-axis narrowing is a one-way change that starts with the rise and never reverses on the samples that are not copies (they keep shrinking to the fall in 9 of 10 seeds, and in two scratch trajectories they stay 38 to 39% too narrow long after W has returned to its min level). The partial return at the fall is exactly what mixing in the copies gives: the mean square across the axis is linear in the samples, and the copies' share of it, worked out from the table, is 0.83 to 0.93 at the fall against 0.55 to 0.64 for the non-copies. "Narrows with the rise" is supported; "comes back with the fall" is copying, as the finding's own Limits already say.
2. **The narrowing is not specific to the across-axis directions.** The spread *along* the axis (variance of |p|) also shrinks from min to peak in **15 of 15 seeds** (cells A, B and G; 0.78 to 1.37 at the min, 0.55 to 0.96 at the peak; true value 1). M3 misses the rule mainly because at the min it sits on both sides of 1 (cell A seed 22 is 1.37, too wide), so |·−1| does not rise there. The blobs shrink in every direction; M4 is the measure whose starting point happens to be near 1.
3. **The "spread" is a mean square (variance per direction), not a width.** 0.62 to 0.82 as a variance is 10 to 21% narrower as a standard deviation. Either say "variance" or give both.

**F-027 (confirmation): passes as a confirmation of the rise only, with changed wording and a stated prior.** Order is clean (section 2), every number checks out (section 3), and the rule was applied as written: M4 follows in 5 of 5, so the prediction holds. But the pass was likely before any cell G set was drawn (section 3, trend trap): roughly **0.8 to 0.9** given cells A and B, and the mechanism that produces "up" and "down" is generic. Two unnamed measures cleared the same threshold in cell G (M1 5 of 5, M3 4 of 5), so the test cannot single out M4. What F-027 adds is that the min-to-peak shrinkage is seen on a fresh cell at a new width (5 of 5, all three cells 15 of 15). It does not confirm that the spread "follows" the dip, and it carries no causal weight.

## 2. Order

| Check | Result |
|---|---|
| Plan proposed | 8dbe88e, 16:46:47 (pushed 16:46:52) |
| Plan approved and script added | 5cda9b5, 17:11:25, pushed 17:11:32 (origin/main reflog) |
| Step 1 run began | 17:11:37 (log first line), **after** the push |
| Prediction (plan section 6) written | d0cae2b, 17:40:42, pushed 17:40:46; step 1 log ends 17:36 |
| Step 3 (cell G) run began | 19:49:46 (log), **after** the prediction push; `shape_w256_dense.csv` and `.txt` created 20:12, opened in "x" mode (cannot have been written earlier and overwritten) |
| Script unchanged since 5cda9b5 | yes: `git diff 5cda9b5 HEAD -- scripts/h2_sample_shape.py` is empty; only 5cda9b5 touches it; working tree clean |
| Frozen readers | A/B: the script stops unless its min and peak equal `choose_centres` (the frozen reader's); it did not stop. G: `read_cell` on `DENSE_CENTRES` directly; centres in the log (min 10,000 to 20,000, peak 25,000 to 55,000, fall 55,000 or 60,000) match the plan header written before step 1. Fall rule matches `H2_ERROR_PLAN.md` (copy share at the centre step ≥ 0.5); e.g. cell B seed 22's fall centre 90,286 has copy share 0.5215 at the centre step, 0.494 as a five-member mean |
| All sets reproduce | 150 + 75 sets, "all 15 sets reproduce" for every seed in both logs; exit 0 |

Two notes, neither a breach. (a) One cell G set (seed 40 at 30,000, a peak member) was drawn in the timing pass before the prediction; the plan discloses it and says no measure was printed, which cannot be checked from the repo (scratch). (b) The result tables and logs are under `results/`, which is git-ignored, so the order evidence for the tables is file times and the logs, not commits.

## 3. Numbers

Recomputed from the three CSVs (scratch `agg.py`, `ud.py`); five-member means.

**Counts (all match the `.txt` files and the findings).** Cell A: M1 5, M2 0, M3 2, M4 4, M5 0. Cell B: M1 2, M2 1, M3 4, M4 5, M5 0. So A+B: M1 7, M2 1, M3 6, M4 9, M5 0 ✔. Cell G: M1 5, M2 1, M3 4, M4 5, M5 0 ✔. A23 is the A/B miss (mean square 0.815 → 0.796, still shrinking) ✔.

**M4 ranges.** F-026: min 0.039 to 0.100, peak 0.185 to 0.378, fall 0.204 to 0.310 → "0.04 to 0.10, 0.18 to 0.38, 0.20 to 0.31" ✔. F-027: min 0.041 to 0.156, peak 0.192 to 0.303, fall 0.183 to 0.249 → "0.04 to 0.16, 0.19 to 0.30, 0.18 to 0.25" ✔.

**Signed mean square across the axis (`perp_sq`, true 1).** A/B: min 0.904 to 1.040, peak 0.622 to 0.815, fall 0.690 to 0.796 → "0.90 to 1.04, 0.62 to 0.82, 0.69 to 0.80" ✔. G: min 0.844 to 1.057, peak 0.697 to 0.808, fall 0.751 to 0.817 → "0.84 to 1.06, 0.70 to 0.81, 0.75 to 0.82" ✔. Largest standard error of a five-member mean: 0.035 (cell B seed 22, min) ✔. Title "20 to 38% too small" ✘ → 18.5 to 37.8%, i.e. **18 to 38%**.

**W of the across-axis part (`w_perp`).** A/B min 0.137 to 0.164, peak 0.181 to 0.252, up in 10 of 10 ✔ ("0.14–0.16 to 0.18–0.25").

**Non-copies claims.** M4 on non-copies worse at the fall than the peak: cell A 5 of 5, cell B 4 of 5 (seed 21 −0.0017) → 9 of 10 ✔; cell G 5 of 5 ✔. F-027's down values −0.009 (seed 41) and −0.002 (seed 43) ✔; seed 41 peak 55,000 with copy share 0.541 ✔; fall copy share 0.522 to 0.592 ✔.

**Definitions.** M1 to M5 in `shape()`/`badness()` match plan section 3: M4 is |mean of |x⊥|²/(d−1) − 1| with x⊥ = x − (x·u)u, u = m/√d; M5's true share is P(|p| < √d/2) = Φ(−√d/2) − Φ(−3√d/2), 0.0228 at d = 16 and 0.0072 at d = 24 ✔. The truth is right: both configs have means ±(1,…,1) and stds 1.0, so the per-direction variance across the axis is 1; the reference sets give 0.996 (cell A seed 20) and 1.002 (cell G seed 40). M3's target 1 is the variance of |p|, which equals 1 up to a negligible fold at √d ≥ 4.

**New numbers this pass found (scratch, from the CSVs).**
- Along-axis variance of |p| falls from min to peak in **15 of 15** seeds (cells A, B, G).
- `w_perp` rises min→peak in 15 of 15 and falls peak→fall in 15 of 15; `w_axis` rises in 12 of 15 (cell B only 2 of 5) and falls in 15 of 15. In cell B, where `w_axis` mostly *falls* during the rise, W still rises: there the rise is carried by the across-axis part. In all cells the large drop of `w_axis` at the fall (−0.10 to −0.63) is the bigger mover of W's fall.
- The copies' across-axis mean square, from the exact mixing identity all = c·copies + (1−c)·non-copies: **0.83 to 0.94 at the fall** (all 15 seeds), against 0.55 to 0.64 for the non-copies. (Sign of the non-copies' value taken as below 1, since M4 on non-copies is 0.26 to 0.45 at the peak and fall; a committed reader should check this.)
- W at the fall is below W at the min in 4 of 15 seeds (cell B seed 23; cell G seeds 40, 43, 44), while the samples there are still 22 to 25% too narrow (as variance).

**Trajectories (scratch, single sets, not citable).** One set per checkpoint, cell A seed 20 (18 steps) and cell G seed 40 (12 steps):

| | cell A seed 20 | cell G seed 40 |
|---|---|---|
| very early | 1.47 at 1,000 (too wide) | 1.06 at 2,000 |
| plateau | 0.99 to 1.04 from 3,000 to 20,126 | 1.05 to 1.08 from 2,000 to 13,000 |
| drop | 0.97 at 25,000 → 0.72 at 46,000 | 0.93 at 18,000 → 0.75 at 28,000 |
| non-copies afterwards | 0.64 at 66,872 (peak) → 0.61 at 121,898 → 0.61 at 300,000 | 0.72 at 28,000 (peak) → 0.63 at 53,000 → 0.62 at 60,000 |
| all samples afterwards | 0.73 → 0.78 → 0.82 as copy share goes 0.31 → 0.56 → 0.74 | 0.75 → 0.79 → 0.79 as copy share goes 0.08 → 0.52 → 0.58 |

The training sets have mean square 0.985 (A20) and 1.001 (G40), so copies carry roughly the right spread. Single-set W is too noisy here to read point by point (A20: 0.251 at 25,000, 0.151 at 30,000), but W at A20's 300,000 (0.164) and G40's 60,000 (0.169) is at or below its min-centre level (0.177, 0.196) while the non-copies are still 38% too narrow.

**Trend trap (point 3 of the task).** Not F-025's form (a measure that trends one way the whole window), but its cousin:
- "Up" comes from a one-way change: the spread sits near 1 on a plateau, drops during the rise, and never returns on non-copies. Once that drop lines up with the rise in 10 of 10 A/B seeds, "up" in a new cell is close to certain. The min sits on the plateau, not on a crossing of 1 (the early too-wide phase ends by about 3,000 steps), so M4's small value at the min is not an artefact of |·−1|; cell G seed 44's min (0.844) is already inside the drop.
- "Down" comes from the fall centre's own definition (copy share ≥ 0.5) and the copies having near-true spread. Any measure that the copies fix passes "down" when the copy share rises enough from peak to fall; it fails only when the peak already has many copies or the non-copies keep shrinking hard (A23: peak copy share 0.014, non-copies 0.81 → 0.63).
- Pass probability given A/B: per-seed follow rate 9/10. Plug-in, P(at least 4 of 5) = 0.92; with a flat prior on the rate (Beta(10, 2) after 9 of 10), 0.79. So **about 0.8 to 0.9 before cell G was drawn.** The plan's own trend check (section 6) tested the opposite risk (a monotone measure that would *fail*); its remark that "cell G copies earlier, so this is a real risk" was reasonable but the risk was small. The confirmation is a fair test of "narrows during the rise" and a weak one of anything about the fall.
- "Monotone shrinkage plus copying onset" explains both findings without any part of the spread tracking W's fall: on non-copies the spread is monotone (shrinking) through min, peak and fall in 9 of 10 A/B seeds and 5 of 5 G seeds.

**Is narrowing what raises W? (point 4).** Partly supported, not shown. `w_perp` rises with W in 15 of 15, and in cell B it carries W's rise against a falling `w_axis`. But along-axis variance also shrinks in 15 of 15, the blob share (M1) also worsens (5 of 5 in G), and W returns to its min level while the non-copies stay narrow. Narrowing is a strong candidate for part of the rise; it is not specific to the dip window and does not explain the fall.

## 4. Replacement wording

**F-026**

Title: *From the min to the peak of the dip the samples shrink: their variance across the blob axis drops from about right to 18 to 38% too small in 10 of 10 seeds of cells A and B; the partial return at the fall comes from the copies (H2 cause, sample-shape plan step 1)*

Claim: The samples of the min, peak and fall members were redrawn (all 150 sets reproduce their stored W and copy share exactly) and five fixed measures read, each as a distance from its true value and averaged over five members. By the plan's rule (worse at the peak than the min, better at the fall than the peak), M4, the variance across the blob axis, passes in 9 of 10 seeds (cell A 4 of 5, cell B 5 of 5; seed A23 misses); M1 7 of 10, M3 6, M2 1, M5 0. M4 is 0.04 to 0.10 at the min, 0.18 to 0.38 at the peak and 0.20 to 0.31 at the fall. Read signed (true value 1), the mean square per direction across the axis is 0.90 to 1.04 at the min and **0.62 to 0.82 at the peak, lower than at the min in 10 of 10 seeds** (standard error of a five-member mean at most 0.035); as a standard deviation that is 10 to 21% too narrow. Over the same stretch the sliced distance of that part alone rises in 10 of 10 seeds (0.14–0.16 to 0.18–0.25). The variance along the axis (of |p|) also drops from min to peak in 10 of 10 seeds: **the blobs shrink in every direction**, not only across the axis; M3 misses the rule because at the min it lies on both sides of 1.

Limits: exploratory; both cells were seen for other questions. **The rule's "follows the dip" is not a fit description**: on the samples that are not copies the across-axis variance keeps falling from the peak to the fall in 9 of 10 seeds, and the whole return at the fall is the copies (0.83 to 0.93 per direction at the fall, worked out from the table, against 0.55 to 0.63 for non-copies). What is shown is that the samples shrink while W rises; that the shrinking reverses, or that it causes the rise, is not shown. W at the fall is below its min level in 1 of 10 seeds (cell B seed 23) while the samples there are still 24% too narrow as variance. Five measures fixed in advance; one data family, SGD, width 128. The signed values come from a one-off read of the CSV and need a committed reader before citation.

Sceptic: passed with changed wording, 31 Dec 2026 (`docs/research/sceptic-F-026-F-027.md`): every count and range reproduces from the tables except the title's "20" (the table gives 18); the spread is a variance; the narrowing is in every direction (along-axis variance falls min→peak in 10 of 10) and is one-way on non-copies, so "follows the dip" is replaced by "shrinks during the rise; the fall's partial return is the copies".

**F-027**

Title: *Confirmed at width 256: from the min to the peak the samples shrink across the blob axis in 5 of 5 cell G seeds; the predicted rule (M4 follows the dip in at least 4 of 5) holds, but was likely to (H2 cause, sample-shape plan step 3, cell G)*

Claim: All 75 sets reproduce their stored W and copy share exactly. By the rule fixed before any cell G set was drawn, **M4 follows the dip in 5 of 5 seeds; the prediction (at least 4 of 5) holds.** M4 is 0.04 to 0.16 at the min, 0.19 to 0.30 at the peak and 0.18 to 0.25 at the fall. Read signed (true value 1), the mean square per direction across the axis is 0.84 to 1.06 at the min and 0.70 to 0.81 at the peak, lower in 5 of 5 seeds; the variance along the axis is also lower at the peak in 5 of 5. With cells A and B, the samples shrink from min to peak in 15 of 15 seeds across three cells and two widths. Reported, deciding nothing: M1 5 of 5, M3 4 of 5, M2 1 of 5, M5 0 of 5.

Limits: **The pass was likely before the run**: given 9 of 10 in cells A and B, a pass had a probability of about 0.8 to 0.9, and two measures that were not named (M1, M3) also reached 4 of 5, so the rule does not single out M4. Its "up" follows from a one-way drop in spread that lines up with the rise; its "down" follows from the fall centre being defined by copy share ≥ 0.5, with copies near the true spread (0.88 to 0.94 per direction at the fall, from the table) and non-copies still shrinking to the fall in 5 of 5 seeds (0.60 to 0.64). The down part is small in two seeds (−0.009 seed 41, −0.002 seed 43); seed 41's peak already has copy share 0.54. So this confirms that the samples shrink while W rises, on a fresh cell; it does not show that the spread follows W back down, that the shrinking is specific to the dip, or why the network shrinks them. One data family, SGD; five measures fixed in advance; signed values from a one-off read, to be scripted before citation.

Sceptic: passed with changed wording, 31 Dec 2026 (`docs/research/sceptic-F-026-F-027.md`): order clean (script 5cda9b5 pushed before step 1, prediction d0cae2b pushed two hours before the cell G run, script unchanged); every number reproduces; the confirmation stands for the min-to-peak shrinkage only, with a prior pass probability of about 0.8 to 0.9.

**Plan section 9 (suggested):** replace "The rise is what is confirmed" sentence with: "What is confirmed is that the samples shrink from the min to the peak (15 of 15 seeds over three cells, along and across the axis); the partial return at the fall is the copies, and the pass was likely (about 0.8 to 0.9) given cells A and B. Sceptic: passed with changed wording."

## 5. What a committed reader must print before citation

A reader script (from the three CSVs only; no sets redrawn) should print, per cell and seed, at min, peak and fall (five-member means and standard errors):

1. Signed `perp_sq` (all samples) and its standard error; the min→peak count of seeds where it falls, and the peak→fall count where it rises.
2. Signed across-axis mean square of the non-copies, with an explicit check that its sign is below 1 (or, better, store signed non-copy columns in any future run).
3. The copies' across-axis mean square from the mixing identity, at peak and fall, with the copy share.
4. Signed `abs_p_var` (along-axis variance) and the min→peak count where it falls (expected 15 of 15).
5. `w`, `w_perp`, `w_axis` with up and down counts per cell (expected `w_perp` up 15/15, `w_axis` up 12/15, both down 15/15), and the count of seeds where W at the fall is below W at the min (expected 4 of 15).
6. The five rule counts per cell (must equal the `.txt` files), and the peak-variance percentages "18 to 38%" (A/B) and "19 to 30%" (G).

Optional, needs a plan and the owner's yes: the spread trajectory over every stored checkpoint for a few seeds (about 10.5 s per set at width 128, 27 s at width 256), to replace the scratch table in section 3 with a citable one.
