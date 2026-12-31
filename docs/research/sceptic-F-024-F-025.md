# Sceptic pass on F-024 and F-025 (31 Dec 2026), verdicts: both pass with changed wording

Role: sceptic. Checked at 14d9fb0, branch research/r2-c1, tree clean. Nothing was trained or sampled; everything below is read from the stored tables through `read_table` with `SampleMetricRow` and `ScoreErrorRow`. Read-only scratch scripts (run from the repo root with `nice -n 10 uv run python <path>`; the loader takes about 40 s and 1.2 GB once, the rest a few seconds): `sceptic_err_cache.py` (keeps the three cells' rows and the frozen reader's centres, C, copy share, min and peak), `sceptic_err_check.py` (independent recomputation of centres, C, fall centre, E_t on all three point sets, up/down, κ, time correlation, Δrho, every quoted number, and a cell-by-cell comparison with the stored CSVs and rule TXTs), `sceptic_err_shape.py`, `sceptic_err_interior.py` and `sceptic_err_path.py` (post-hoc shape checks, decide nothing). Copies and their full output are in the shared notes folder under `sceptic-F-024-F-025-scripts/`; they are not in the repository.

Words used: W is the sliced Wasserstein distance to the true distribution (lower is better); C(c) its mean over the five member checkpoints c, c ± 1,000, c ± 2,000. E_t(c) is the network's error against the true score at noise level t, averaged over the same five members. "up" = E_t(peak) − E_t(min), "down" = E_t(fall) − E_t(peak); a level *follows the dip* in a seed if up > 0 and down < 0. The fresh set is new draws from the true distribution noised to t; the train set is the training points noised to t; the path set is where the network's own probability-flow sampler passes at t, from 1,024 fixed starts, at each checkpoint (`train/run.py`, `measure_scores`).

## 1. What was checked and holds

- **Order (TRACKS check 3).** From the commit times and the remote-tracking log:
  - `scripts/h2_error_track.py` committed at 2d6d5c7 (15:49:37), pushed 15:49:42.
  - Fix 06d8472 committed 15:50:44, pushed 15:50:49. The log's first two lines are the two failed attempts (cell A, then cell B, both "seed 20: err_gaussian_fit missing at fresh step …"). The script raised before it printed or wrote anything, and the checks of min and peak had passed by then. Step-1 outputs and the log are dated 15:51:07 and 15:51:24, after the fix was pushed.
  - Amendment and `scripts/h2_error_rule.py` committed at fef1509 (15:58:03), pushed 15:58:09. The cell A and B rule outputs are dated 15:58:29 and 15:58:47.
  - Prediction committed at 9c08895 (15:58:59), pushed 15:59:01. The cell D output is dated 15:59:20.
  - `git diff fef1509 HEAD -- scripts src configs` is empty, so neither script changed after it was pushed. The frozen readers last changed before the plan: `h2_confirm_read.py` (f00b03c), `h2_read_stored.py` (572d25a) and `h2_read_more.py` (3517d0a) on 17 Dec, and `h2_cause_mean.py` at bb6cbea, an ancestor of 2d6d5c7. No step-1 CSV exists for cell D, so the κ script was never run on it.
- **E_t is the five-member mean.** Rebuilt from raw rows with members found by step offset. It equals the stored CSV to the last bit for E_min, E_peak, ΔE and κ on all three sets, κ_time and Δrho (80 rows per cell, largest difference 0). It equals the rule TXTs to their four printed decimals, and the follows flags agree in all 240 seed-levels.
- **Centres, C, min and peak.** My own centres, C and copy shares equal the frozen reader's (`read_curve` + `on_grid`) exactly in all 15 seeds. The min and peak printed by both scripts equal `choose_centres` in every seed. No (run, step) is stored twice in either table.
- **Fall centre as written.** In all 15 seeds the fall centre is the first centre after the peak with copy share ≥ 0.5, never the "last centre" fallback. Copy share is 0.52 to 0.59 at the fall centre and 0.34 to 0.49 at the centre before it. The fall centre is 121,898 in 9 seeds of A and B, 90,286 in cell B seed 22 and 90,286 in all five cell D seeds.
- **Seed 33 join.** Base run plus the continuation, no step stored twice. Seed 33's window (20,126 to 90,286) lies wholly inside the base run, which ends at 120,898, so the continued run contributes no member to any number in F-024 or F-025. The join is correct and does not matter here.
- **Fresh points decide.** `h2_error_rule.py` keeps only `eval_set == "fresh"`. All five cell D seeds are counted, seed 30 included.
- **Every number in F-024 reproduces**, with one exception (§2.1):
  - E_t grows from the min to the peak in 10 of 10 seeds at all 13 levels from t = 0.001 to 0.6.
  - Its time correlation has a lowest single-seed value of +0.64 (t = 0.6049).
  - Median Δrho is +0.09 to +0.31 per cell (cell A +0.092 to +0.313, cell B +0.090 to +0.274).
  - Time-correlation medians above t = 1 are −0.86, −0.86, −0.89 (cell A) and −0.94, −0.96, −0.96 (cell B).
  - E_peak < E_min in 8 of 10 seeds at t = 1.03 and 9 of 10 at t = 1.76 and 3.
  - κ medians below t = 0.6 are +0.29 to +0.43 (cell A) and +0.18 at every level (cell B); above t = 1 they are −0.18 to +0.14.
  - The step-2 screen (ΔE > 0 and κ > 0) passes 5 of 5 in cell A and 3 of 5 in cell B at every level up to 0.6.
  - Windows have 6 or 7 centres.
- **Every number in F-025 and plan sections 6 and 9 reproduces**:
  - Cells A and B: t = 0.6049 and 1.032 follow the dip in 2 of 10 seeds; t = 0.0419, 0.0715, 0.208, 1.759 and 3 in 1 of 10; every other level in 0 of 10.
  - Cell D: t = 0.355, 0.605 and 1.03 follow the dip in 1 of 5 seeds; the other 13 levels in 0 of 5.
  - All three cells together: at most 3 of 15 seeds (t = 0.605 and 1.03).
  - W rises then falls back in all 15 seeds; seed 34 reads 0.259, 0.318, 0.257.
  - The rule's verdict, "holds; levels at 4 or more: none", reproduces.

## 2. What does not hold as written

1. **"+1.00 in the median of both cells" (F-024 Claim).** True at every level from t = 0.001 to 0.35 in both cells and at 0.6 in cell B. At t = 0.6049 the cell A median is +0.94. The "lowest +0.64" is that level's lowest single seed.
2. **The confirmation could hardly fail, and F-025 does not say so.** F-025 says the sign test "makes finding a level easier, not harder, so it does not favour this result". That is true against noise, but noise is not what decides here. The changes are large compared with checkpoint wobble: |up| exceeds two standard errors of the five-member means in 228 of 240 seed-levels, |down| in 217. What decides is the trend. Step 1 had already shown that the errors at 13 of 16 levels move one way through the whole window in A and B. Up and down share a sign in 73 of 80 seed-levels in cell A and 78 of 80 in cell B, and a level like that cannot follow the dip. So once the test was changed to a sign test on raw E_t, "no single level" was the safe outcome. The prediction could fail only if cell D broke those trends. It did not: up and down share a sign in 75 of 80 cell D seed-levels.
   - At every level from 0.001 to 0.208 and at 1.76 and 3, all five cell D seeds are monotone through the three centres. Only t = 0.355, 0.605 and 1.03 had any chance.
   - Taking A and B's best rate as p = 0.2 per seed, P(4 or more of 5) is 0.007 for one level.
   - Even with no trend at all (three exchangeable values, p = 1/3), it is 0.045 per level.
   - Cell D had also been seen for something close: the frozen reader's P2c printed rho at the onset and the peak for every cell D seed (`wide_d32_n128_seeds30-34.txt`; rho 0.09 to 0.11 at onset, 0.10 to 0.15 at the peak), so the low-noise move towards copying in D was known in kind.

   The confirmation is valid by its rule: the test was changed by the owner before cell D, the prediction was pushed first, and the script was unchanged. But what it confirms is mainly that cell D shows the same steady trends as A and B. It is weak evidence beyond F-024.
3. **"Not on its own samples" (F-025 Limits) is not quite right.** The path set is measured where the network's own sampler passes, at each checkpoint. Both scripts compute it, and the step-1 CSV stores ΔE and κ on it; only the rule script ignored it. On the path set no level follows the dip in 4 of 5 seeds in any cell either. The most is 3 of 5 (cell B, t = 0.0085) and, in cell D, 2 of 5 (t = 0.0085, 0.0144, 1.03); the three-cell count at t = 0.0085 is 5 of 15. This was read after the fact, decides nothing, and the counts are not pre-registered. The limit that remains is that path points move with the network, so a path-set error mixes a change of score with a change of place.
4. **"So the dip is not a level-by-level worsening of the network's score on fixed points: the low- and middle-noise error keeps growing towards copying straight through the recovery" (PROGRESS.md, 31 Dec, F-025 line).** This is stronger than either finding. The sign test cannot see a part of the error that rises with the dip on top of a growing trend.
   - **Post hoc, exploratory, decides nothing:** at every level from t = 0.005 to 0.6, E_t at the peak lies above the straight line from the min to the fall centre in 15 of 15 seeds. The test was run on fresh and path sets, in step and in log-step, and so does W.
   - In log-step, the growth slows from the rise to the fall at t = 0.014 to 0.6 in 15 of 15 seeds. It speeds up again after the fall centre in only 1 to 3 of 5 seeds per cell.
   - Any growth that steadily slows would give the same picture, so this does not show a dip-linked part. It does show that the data cannot rule one out.
   - What F-024 and F-025 support is narrower: no single level's error rises *and falls back* with the dip, and the errors at most levels move one way with training time through the window.
5. **The "fall" is copying onset (both findings).** The fall centre is where copy share first reaches 0.5 (0.52 to 0.59 in all 15 seeds). Between the peak and the fall, copy share climbs from 0.01–0.43 to that value. So "down" compares a network that half copies with the peak network, and the recovery of W cannot be told apart from copying onset here. Neither finding hides this, but neither says it.
6. **F-024 Evidence: "read from the two CSVs with a one-off command; to be added under `scripts/` before they are cited."** The numbers are right (§1), and my own script reproduces them. No committed script prints them yet, so the condition stands.

## 3. What a hostile reviewer would also raise (no wording change asked beyond section 4)

- **Three centres per seed.** The rule uses min, peak and fall; the 3 or 4 centres between them are not used. A level whose turn is one centre off W's peak fails the test. Read post hoc on every window centre, the fresh-set error has an interior maximum in at most 2 of 5 seeds per cell at t = 0.001 to 0.35 (cell B, t = 0.208). At t = 1.03 it has one in 5, 3 and 4 of 5 (cells A, B, D), within one centre of W's peak in 3, 1 and 1.
- **On the path set the low-noise error levels off near W's peak, while on fresh points it keeps rising.** At t = 0.0085 the path error has an interior maximum in 5 of 5 seeds in cells B and D, within one centre of W's peak in 5 and 3. This is mostly a plateau after a steep rise: cell D seed 30 goes 0.405 → 2.478 over the rise, then falls back to 2.173 (−12%); cell B seed 20 goes 0.063 → 2.049, peaks at 2.143, ends at 2.025. With 16 levels × 3 sets × 3 cells looked at after the fact, this is a lead for a plan, not a finding. It is the clearest place where "fixed points vs own samples" might matter.
- **Averaging levels into bands** was not done here: the rule is level by level, and neighbouring levels move almost identically (Δrho, κ and the sign patterns are shared across t = 0.001 to 0.35). A band average would not change any count.
- **Fresh vs path vs train.** Fresh decides by the plan; train gives at most 1 of 5 in any cell; path is above.
- **The amendment was made after step 1 was seen.** It was made by the owner, recorded as D-050 and pushed before cell D was read. The plan as written would have confirmed a time trend (κ* = 0.05), so the change made the test harder to pass for a wrong reason, not easier. But see §2.2: it also made the outcome close to certain.
- **Five seeds per cell, three cells, one data family, SGD, width 128, one sampler.** Both findings say so.
- **Post hoc.** Everything in §2.4, §3 and the probabilities in §2.2 was computed by this pass after seeing the data. It is exploratory and decides nothing, and no committed script prints it.

## 4. Verdicts and replacement wording

### F-024: passes with changed wording

Every number reproduces from the stored rows. The script was pushed and fixed before anything was read, and its min and peak are the frozen reader's.

In Claim, replace "its rank correlation with time is +1.00 in the median of both cells (lowest +0.64)" with:

> its rank correlation with time has a median of +1.00 in both cells at every level up to t = 0.35 and at t = 0.6 in cell B, +0.94 at t = 0.6 in cell A (lowest single seed +0.64)

Add to the end of Limits:

> The window's last centre is where copy share first reaches 0.5 (0.52 to 0.59 in all 10 seeds), so the fall in W cannot be told apart from the onset of copying here. On the path set (where the network's own sampler passes) the step-1 CSV holds ΔE and κ too; they were not used to decide.

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-024-F-025.md). Order, five-member means, centres, fall rule and every number checked against an independent recomputation; one median corrected (t = 0.6, cell A: +0.94); fall centre = copying onset added. The one-off medians still need a committed script before they are cited.`

### F-025: passes with changed wording

The rule was applied as pushed: all five seeds were counted, the fresh set decided, nothing changed after the prediction, and every count reproduces. But the finding should say that the test could hardly have failed.

In Limits, replace "the sign test counts tiny changes the same as large ones, which makes finding a level easier, not harder, so it does not favour this result. The test was changed after step 1 was seen, by the owner and before cell D was read." with:

> The test was changed after step 1 was seen, by the owner and before cell D was read. By step 1 the errors at 13 of 16 levels move one way through the whole window (up and down share a sign in 151 of 160 seed-levels of cells A and B), and such a level cannot follow the dip. So "no single level" was close to certain unless cell D broke those trends. It did not: 75 of 80 cell D seed-levels are monotone, and only t = 0.355, 0.605 and 1.03 could have passed. Found by the sceptic pass, exploratory: at A and B's best rate (2 of 10) a level reaches 4 of 5 with probability about 0.007, and even with no trend at all, 0.045. This confirmation mainly shows that cell D has the same steady trends as A and B. The sign test also cannot see a part of the error that rises with the dip on top of a trend: at t = 0.005 to 0.6, E_t at the peak lies above the straight line from the min to the fall centre in 15 of 15 seeds, as any steadily slowing growth would give, so such a part is neither shown nor ruled out.

In Limits, replace "the measure is the network's error at fixed noisy points (fresh draws from the true distribution), not on its own samples; a change in the samples that this average does not see is not ruled out." with:

> the deciding measure is the network's error at fixed noisy points (fresh draws from the true distribution). On the path set, where the network's own sampler passes, no level follows the dip in 4 of 5 seeds in any cell either (at most 3 of 5, cell B, t = 0.0085; in cell D at most 2 of 5). This was read by the sceptic pass after the fact and decides nothing. Path points move with the network, so that error mixes a change of score with a change of place. At t = 0.0085 the path error stops rising near W's peak in cells B and D and falls back by up to 12%, a lead for a plan and not a finding. The fall centre is where copy share first reaches 0.5 (0.52 to 0.59 in all five seeds), so "down" compares a network that half copies with the peak network.

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-024-F-025.md). Order, rule, five-member means, centres, fall rule, seed-33 join (not used: its window ends before the join) and every count checked. Added that the outcome was close to certain given F-024's trends, that a dip-linked part on top of a trend is not ruled out, the path-set counts, and that the fall centre is copying onset.`

### Plan section 9

Replace "The network's error against the true score, at any one noise level and on fixed points, does not rise and fall with the dip." with:

> The network's error against the true score at any one noise level, on fixed points, does not rise and then fall back with the dip; at most levels it moves one way with training time through the whole window, which made this outcome close to certain once step 1 was seen (`sceptic-F-024-F-025.md`). A part of the error that rises with the dip on top of those trends is not ruled out.

Section 9 is the plan's result paragraph, so a dated sentence there does not change the approved prediction.

### PROGRESS.md, the 31 Dec F-025 line (research track's file; for the research session to apply)

Replace "So the dip is not a level-by-level worsening of the network's score on fixed points: the low- and middle-noise error keeps growing towards copying straight through the recovery, and the high-noise error keeps shrinking straight through the rise." with:

> So no single noise level's error, on fixed points, rises and falls back with the dip: the low- and middle-noise error keeps growing towards copying straight through the recovery, and the high-noise error keeps shrinking straight through the rise. Given step 1 this outcome was close to certain, and a part of the error that rises with the dip on top of those trends is not ruled out (sceptic pass).

## 5. Before anything is published

No committed script prints:
- F-024's per-level medians of the time correlation and Δrho;
- the monotone counts and chance figures in §2.2;
- the straight-line and slope checks in §2.4;
- the path-set counts in §2.3 and §3.

Add them to a committed reader before any appears on the site or in the preprint; the scratch scripts can serve as a starting point. If the research track wants to test whether a dip-linked part rides on the trend, or whether the path-set plateau at low noise is real, it needs a new plan with a detrended test and a prediction written before a held-back cell is read; nothing here asks for a run.
