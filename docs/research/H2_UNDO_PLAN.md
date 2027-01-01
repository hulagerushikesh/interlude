# H2 cause, undo the shrinking: does putting the samples' spread right remove the rise in W?

Research track, 31 December 2026. **Status: approved 31 December 2026, binding (owner: "Approve, run step 1"; D-052).** `scripts/h2_shape_undo.py` was written and pushed before step 1; on made-up data each correction sets its target exactly to 1 and leaves the copies unchanged, and its `--check-only` on cell A seed 20 reproduced all 15 sets exactly and printed no measure. Before approval nothing had been run for this plan. Only the cell D centres were read (by the frozen reader's code, no set drawn): min 20,126 in all five seeds, peak 27,172 to 49,530, fall 90,286.

Owner, 31 December 2026: "Lay out options", then "Write that plan".

## 1. Why

F-026 and F-027 (sceptic-passed) show that from the min to the peak of the dip the network's samples shrink, across the blob axis and along it, in 15 of 15 seeds over cells A, B and G. Whether that shrinking is *what* makes W (the sliced Wasserstein distance to the true distribution, lower is better) rise is not shown: W also depends on the blob share and position, and W gets back to its min level in 4 of 15 seeds while the samples are still too narrow. This plan asks: **if each sample set's spread is put right and nothing else is changed, how much of W's rise is left?**

## 2. The correction

Notation as in `H2_SAMPLES_PLAN.md`: the blob axis u = m/√d, m = (1, …, 1); each sample x has p = x · u (its position along the axis) and x⊥ = x − p u (the rest). True: p is ±√d plus spread 1; x⊥ has mean square 1 in each of the other d − 1 directions.

Copies (samples nearer a training point than the copy threshold, as in the stored copy share) are left as they are: they sit on training points, which already have about the right spread. For the non-copies of a set, three corrected versions are made:

- **across:** x⊥ is multiplied by one number per set, chosen so the non-copies' mean of \|x⊥\|²/(d − 1) becomes exactly 1;
- **along:** on each side of 0 (p > 0 and p ≤ 0 separately), p's deviation from that side's mean is multiplied by one number per side, chosen so its variance becomes exactly 1;
- **both:** the two together.

Each correction keeps every sample's blob, the blob shares and the blob positions; it only stretches. W of each corrected set is computed with the same reference set and directions as the stored W. Before any correction, each set must reproduce its stored W and copy share exactly, or the script stops and nothing is read.

## 3. The measure

For each seed, five-member means at the min, peak and fall centres (as in `H2_SAMPLES_PLAN.md`). The rise is r = W(peak) − W(min). For each correction k, the **share of the rise left** is

  L_k = [W_k(peak) − W_k(min)] / r,

with the min corrected too, so a correction that just lowers W everywhere does not count. L near 0: the spread accounts for the rise. L near 1: it does not. L below 0 is possible and is reported.

**Categories, for a cell**, by the median of L_both over seeds:
- **accounts for most:** median L_both ≤ 0.25;
- **accounts for part:** 0.25 < median L_both < 0.75;
- **accounts for little:** median L_both ≥ 0.75.

Reported, deciding nothing: L_across and L_along; the same shares for the fall (how much of W's fall is left after correction); the correction factors; W after correction against the stored perfect-sample floor.

## 4. Order

- **Step 1, exploratory: cells A and B** (seeds 20 to 24). Seen for the dip, the swaps, the errors and the sample shapes; never corrected.
- **Step 2, fix the prediction.** From step 1 alone, the category of cells A and B together (median over the 10 seeds). The prediction for cell D is that its median L_both lies in the same category **and** at least 4 of its 5 seeds lie on the same side of 0.5 as that median. If cells A and B fall in different categories, the prediction is written as "part" with the side-of-0.5 condition taken from the pooled median. Written into section 6 and pushed **before** any cell D set is drawn for this question.
- **Step 3, confirmation: cell D** (d = 32, n = 128, width 128, seeds 30 to 34; seed 33 joined to its continued run as before). Seen for the dip, the swaps, the placebo and the errors; its sample shape has never been read, and it is a different dimension from A, B and G. Read once by the rule.

**Trend trap (as hit F-025 and F-027).** Before writing section 6 the research session works out, from step 1, how likely the cell D outcome is anyway, and writes that number into section 6. A pass that was close to certain is reported as such, not as a test. Correcting a too-narrow set almost always lowers its W, so "W goes down after correction" is not the question; the question is how much of the *rise* is left, which needs the peak to improve more than the min.

## 5. Cost and laptop

| Step | Sets | Time per set | Time |
|---|---|---|---|
| 1, cells A and B | 10 seeds × 15 = 150 | about 10 s (sample-shape step 1: 150 sets in 25 minutes) | **about 25 to 30 minutes** |
| 3, cell D | 5 seeds × 15 = 75 | about 11 to 15 s (placebo run, cell D) | **about 15 to 20 minutes** |

Corrections and extra W values add well under a second per set. Memory under 1 GB. One job at a time, nice 10, the heat and load guard as before. Step 1 is near 30 minutes of steady load, so it is asked for with this plan; step 3 is asked for separately. A new `scripts/h2_shape_undo.py` (importing `h2_sample_shape.py`'s pieces, which stay unchanged) is written with this plan's approval, checked on one seed with no measure printed, and pushed before step 1; the rule is applied by the same script with `--rule`.

## 6. The prediction for cell D

Written 1 January 2027 from step 1 alone (F-028, exploratory), before any cell D set was drawn for this question (only its centres were read). The share of the rise left after the "both" correction, L_both, has median 0.51 in cell A (category "part") and 0.15 in cell B ("most"). **The cells fall in different categories, so by section 4 the prediction is "part"**, with the side of 0.5 taken from the pooled median, 0.32: below.

**Prediction for cell D** (d = 32, n = 128, width 128, seeds 30 to 34, seed 33 joined), read once: the median of L_both over the five seeds lies between 0.25 and 0.75, **and** L_both is below 0.5 in at least 4 of the 5 seeds. The command: `uv run python scripts/h2_shape_undo.py configs/h2_wide_d32_n128_s33_more.yaml --seeds 30 31 32 33 34 --rule --category part --side below --out results/tables/h2/undo_d32_n128`; the script is unchanged since 2066b6a.

**Chance of passing anyway (section 4).** Drawing five seeds at random, with replacement, from the ten step-1 values, the prediction passes in 0.27 of draws (0.32 from cell B's five alone, 0.06 from cell A's alone). So this is a real test, not a near-certain pass, and it can fail either way: by cell D's correction accounting for nearly all of the rise (median at most 0.25, which cell B's trend with d makes plausible at d = 32), or for little of it.

## 7. What this would and would not show

- **Would:** how much of W's rise the samples' wrong spread accounts for, on a cell whose sample shape has never been read.
- **Would not:** that the shrinking causes the dip in any deeper sense, or why training makes the network shrink its samples. A correction applied after sampling is an accounting of W, not a change to the network. Showing why needs a training change (hours to days, its own plan).
- **Limits that stay:** one stretch number per set (or per side) cannot fix a shape that is wrong in a more complicated way; the copies are left as they are; the fall centre is where copying reaches half the samples; one data family, SGD.

## 8. What would change this plan

- A set does not reproduce its stored row: stop and report; nothing is read.
- The script's min or peak differs from the frozen reader's: stop and report.
- A cell's rise r is below 0.01 in a seed (the share left is then mostly noise): that seed is reported with its L but marked, and still counts.
- The owner asks for another correction or another cell before step 1: change this file first.

## 9. Result

Step 1 (cells A and B, exploratory): F-028. Step 3 (cell D, confirmation, read once, 1 January 2027): **the prediction does not hold.** The median share of the rise left, 0.52, lies in the predicted category, but only 2 of 5 seeds are below 0.5 (4 needed) (F-029); the three seeds above 0.5 (0.52 to 0.57) are within their own noise of it. With cells A and B: the across-axis spread carries a real part of W's rise in every cell, and one stretch number per set leaves about half the rise in cells A and D. The share left depends on which other errors are corrected (sceptic scratch redraw), so it does not identify a second cause. Sceptic: passed with changed wording, 1 Jan 2027 (`sceptic-F-028-F-029.md`).
