# H2 cause, read from stored score errors: which noise level's error rises and falls with the dip?

Research track, 31 December 2026. **Status: approved 31 December 2026, binding (owner: "Approve, run step 1"; D-049).** `scripts/h2_error_track.py` was written and pushed before step 1; it stops unless its min and peak equal the frozen reader's for every seed.

Owner, 31 December 2026: "Lay out options", then "Write that plan".

## 1. Why

The swap studies (F-019 to F-023) tried to find where in the noise the rise in W is made. W is the sliced Wasserstein distance from the network's samples to the true distribution (lower is better); the rise is the part of the dip where W gets worse before copying begins. The placebo (F-023, sceptic-passed with changed wording) showed that a band swap cannot tell the rise apart from ordinary differences between checkpoints: at high noise a swap hands over about 87% of *any* W difference between the two networks. So swaps of single checkpoint pairs are the wrong tool.

The harness already stored, at every checkpoint of every run, how wrong the network's score is at 16 noise levels. A *score* is the direction the sampler is pushed in at each noise level; the network learns to approximate the *true score* of the data. This plan reads those stored errors along the whole training curve, not one swapped pair, and asks: **at which noise level does the network's error against the true score get worse during the rise and better during the fall, in step with W?**

## 2. What has been seen already

- The W curves, the frozen reader's min and peak centres, and the swap results of cells A, B and D (F-004, F-005, F-015, F-019 to F-023).
- The stored score errors were read before for H3 (F-007 to F-011): rho (how far the network has moved towards copying) and the low-noise errors. **No one has read the score errors against W or the dip.** That relation is unseen in every cell.

## 3. Design

**Stored data used** (no training, no sampling). For each run: `SampleMetricRow` (W and copy share per checkpoint) and `ScoreErrorRow` (per checkpoint and noise level). The 16 noise levels t are 0.001, 0.0017, 0.0029, 0.005, 0.0085, 0.0144, 0.0246, 0.0419, 0.0715, 0.122, 0.208, 0.3547, 0.6049, 1.0316, 1.7592 and 3.0. The error that decides is `err_true` on the **fresh** points (new draws from the true distribution, noised to level t):

err_true(t) = s_t² · (1/P) Σ_j |network score(x_j) − true score(x_j)|² / d

(defined in `src/interlude/measure/score_errors.py`; s_t² puts every noise level on the same scale, / d puts every dimension on one scale).

**Averaged like W.** For grid centre c, E_t(c) is the mean of err_true(t) over the same five member checkpoints that give C(c), the frozen reader's mean W (c, c ± 1,000, c ± 2,000). The centres, min and peak come from the frozen reader's own code (`h2_confirm_read.py`, `h2_read_stored.py`, used as a library, not changed); seed 33 of cell D is joined to its continued run as the frozen reader does.

**The window.** From the min centre to the fall centre: the first centre after the peak where copy share reaches 0.5 (the fall checkpoint of `H2_CAUSE_PLAN.md`), or the last centre if none. Inside it W rises and then falls; after it copying takes over.

**Two numbers per seed and noise level:**

- **ΔE_t** = E_t(peak) − E_t(min): does the error get worse during the rise?
- **κ_t** = the Spearman rank correlation between E_t(c) and C(c) over the window's centres: does the error rise *and* fall with W? A plain trend with training time (errors falling as the network learns, or rising as it copies) gives a weak κ on a rise-then-fall shape, which is why κ, not ΔE alone, decides.

**Reported, deciding nothing:** the same two numbers on the train and path point sets; err_copy, rho, err_gaussian_fit and err_pure_noise at every level, to say which way the network is wrong (towards copying, towards a single Gaussian, towards pure noise); the correlation of each level's E_t with the centre's position in time, as a control for trends.

## 4. Order

- **Step 1, exploratory: cells A and B** (d = 16, n = 192 and d = 24, n = 160, seeds 20 to 24). Seen for H2 and the swaps, never for this relation. One exploratory finding.
- **Step 2, fix the prediction.** From step 1 alone, write section 6: the named noise level, or at most three neighbouring levels whose E_t is averaged, and a threshold κ*. κ* is the smaller of the two cells' median κ for the named level(s), halved and rounded down to the nearest 0.05. If no level has ΔE_t > 0 and κ_t > 0 in at least 8 of the 10 seeds, section 6 says "no single level" and step 3 checks that instead (no level reaches κ = 0.5 in 4 of 5 seeds). Commit and push **before** cell D's score errors are read for this question.
- **Step 3, confirmation: cell D** (d = 32, n = 128, seeds 30 to 34; F-015, F-022). Read once by the rule below.

**Rule for confirmation (fixed now; level and κ* filled in at step 2).** The prediction holds if, in at least 4 of 5 cell D seeds, (a) ΔE > 0 at the named level(s) and (b) κ ≥ κ*. All five seeds count, including seed 30, whose rise the frozen rule did not pass; its window uses its own min and peak like the others.

## 5. Cost and laptop

Reading only: the stored tables are loaded once (about a minute and about 1 GB), then a few seconds per cell. Steps 1 and 3 together take **a few minutes of light load**, no heat to speak of, so nothing here passes the 30-minute line. A new script, `scripts/h2_error_track.py`, is written with this plan's approval, checked against the frozen reader (its C, min and peak must equal the reader's for every seed, or it stops) and pushed before step 1. A small rule script for step 3 is written before step 3.

## 6. The prediction for cell D

Not written. 31 December 2026, after step 1 (F-024, exploratory): the step-2 screen of section 4 is passed by every level from t = 0.001 to 0.6, but only because those errors rise steadily with training time through the whole window, and κ then measures the correlation of time with W, not a level that follows the dip. Writing section 6 by the recipe (a level up to 0.6, κ* = 0.05) would confirm a time trend. The owner is asked before anything is written here; cell D has not been read for this question.

**Amendment, 31 December 2026 (owner: "Yes, change the test"; D-050), written before cell D is read for this question.** The deciding test changes from κ to a rise-then-fall check. A level **follows the dip** in a seed if its E_t is higher at the peak than at the min (up > 0) *and* lower at the fall centre than at the peak (down < 0); the centres and E_t are unchanged. Step 2 is redone with this test on cells A and B (exploratory, `scripts/h2_error_rule.py`): if a level follows the dip in at least 8 of their 10 seeds, it is named and the prediction is that it follows the dip in at least 4 of 5 cell D seeds; otherwise the prediction is "no single level": no level follows the dip in 4 or more of the 5 cell D seeds. The result is written below and pushed before cell D is read. κ and the rest of section 3 stay reported.

**Step 2 redone, 31 December 2026, from cells A and B alone** (`results/tables/h2/error_rule_d16_n192.txt`, `error_rule_d24_n160.txt`; exploratory): no level follows the dip in more than 2 of the 10 seeds (t = 0.6049 and t = 1.032 in 2 of 10; t = 0.0419, 0.0715, 0.208, 1.759 and 3 in 1 of 10; every other level in 0 of 10). **Prediction for cell D: "no single level".** Read once by `uv run python scripts/h2_error_rule.py configs/h2_wide_d32_n128_s33_more.yaml --seeds 30 31 32 33 34 --rule`, it holds if no noise level follows the dip (up > 0 and down < 0) in 4 or more of the 5 seeds. All five seeds count, including seed 30.

## 7. What this would and would not show

- **Would:** which noise level's network error moves with the dip across the whole training curve, on averaged checkpoints, confirmed on a cell held back for this question; and, from the reported errors, which way the network is wrong there.
- **Would not:** that this error *causes* the dip. Two things that move together over training can both follow a third. Showing cause would need a training change that removes this error and checks whether the dip goes (option 4 of the owner's choices, hours to days per run, its own plan).
- **Limits that stay:** the score errors are measured on fixed point sets, not on the network's own samples; one data family, SGD, width 128; the frozen grid's centres are 1,000 to about 30,000 steps apart, so the window has few centres in some seeds (κ on few points is coarse; the script reports how many).

## 8. What would change this plan

- The script's C, min or peak differs from the frozen reader's for any seed: stop and report; nothing is read.
- A cell D window has fewer than four centres in a seed: report it; the seed is still counted as the rule says.
- The owner asks for other cells (for example the width-256 dense cell of F-018), other levels or another threshold before step 1: change this file first.

## 9. Result

31 December 2026. Step 1 (cells A and B, exploratory, F-024): the plan's κ followed training time, not the dip; the owner changed the test (D-050). Step 2, redone: "no single level". Step 3 (cell D, confirmation, F-025), read once by the amended rule: **the prediction holds**; no level follows the dip in more than 1 of 5 seeds. The network's error against the true score at any one noise level, on fixed points, does not rise and then fall back with the dip; at most levels it moves one way with training time through the whole window, which made this outcome close to certain once step 1 was seen (`sceptic-F-024-F-025.md`). A part of the error that rises with the dip on top of those trends is not ruled out. Recorded as it stands.
