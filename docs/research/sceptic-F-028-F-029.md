# Sceptic pass on F-028 and F-029 (undo the shrinking: share of W's rise left)

Sceptic role, 1 January 2027. Read: `CLAUDE.md`, `docs/PROGRESS.md` (end), `docs/research/H2_UNDO_PLAN.md`, F-026 to F-029 in `docs/research/FINDINGS.md`, D-052, `docs/research/sceptic-F-026-F-027.md`, `scripts/h2_shape_undo.py`, the three undo tables (`.csv`, `.txt`) and both run logs. Three scratch readings were run (nice 10, one at a time; two read only the CSVs in seconds, one redrew the min and peak member sets of four seeds in 8 minutes, well under 1 GB; it finished and nothing is left running). Nothing was written into the repo except this file. Scratch scripts and the redraw log are in the shared notes folder under `sceptic-F-028-F-029-scripts/` (`recompute.py`, `delta.py`, `alt.py`, `alt.log`). Nothing in FINDINGS, plans, `src/`, `tests/` or `web/` was changed; nothing committed.

Notation as in the plan: L = [W_k(peak) − W_k(min)] / [W(peak) − W(min)], five-member means, k the correction, min corrected too. "Within-seed SE" is the standard error of one seed's L from its five members per centre (delta method for a ratio, with the paired none/both covariance; `delta.py`).

## 1. Verdict per finding

**F-028 (exploratory): passes with changed wording.** Order is clean and every number reproduces except one range: the across-axis correction alone leaves **0.16** to 0.84, not 0.18 to 0.84 (cell B seed 22 leaves 0.161, seed 20 0.162). "The corrections barely move W at the min (0.000 to 0.004)" is true of the "both" correction (0.0002 to 0.0044) and should say so. Two things must be added: (a) one seed's L is noisy: its within-seed SE is 0.10 to 0.74 in cells A and B, because the rise itself is measured with an SE of 0.011 to 0.045 against a rise of 0.044 to 0.082; (b) L is a property of this one correction, not of the samples: on the four seeds redrawn here, a fuller per-side correction moves L a long way in both directions (section 3.4). The title's "removes about half to most" is fair as a description of this correction.

**F-029 (confirmation): the failure stands; passes with changed wording.** Order is clean (prediction pushed 00:15:09, cell D run began 01:53:21, script unchanged since 2066b6a), every number reproduces, and the rule in the script is the plan's rule. The prediction fails by its own side-of-0.5 condition, and that must be reported as a failure. But three rewordings are needed:

1. **The failure is not evidence against the predicted side.** The three seeds above 0.5 sit at 0.521, 0.535 and 0.574 with within-seed SEs of 0.41, 0.21 and 0.25 (distance from 0.5 of +0.05, +0.16 and +0.29 SEs). Which side of 0.5 each lies on is not determined by the data; a condition that needs 4 of 5 seeds on one side of a line that three seeds straddle within noise was close to a coin toss once the median landed near 0.5. The part of the prediction that the data can speak to, the median's category, held (and had a prior of about 0.67 from the step-1 values). Report it as "failed by rule, narrowly and within noise", not as "the rise is half something else".
2. **"About half the rise is something else" is not supported.** What is supported: about half of the rise is *not removed by one stretch number per set*. A fuller per-side correction (scratch, four seeds, section 3.4) gives L from −0.47 to +0.98 depending on what else is put right, because W is a root-mean-square distance and the shares of its rise from different errors do not add. The remainder is an artefact-prone quantity, not a second cause.
3. **In cell D the min is already too narrow, and L depends on that.** The "both" correction lowers cell D's min W by 0.016 to 0.029, almost as much as the rise itself in seed 30 (rise 0.032). If the min were left uncorrected, the share left would be −0.40, +0.13, −0.18, −0.06, +0.11: the stretched peak set is at or below the unstretched min's W in 3 of 5 seeds. Correcting the min too is the plan's choice and a fair one, but the finding should say that cell D's L measures "peak improves more than min" on a min that is itself improved, and that this is unlike cells A and B (min moved by at most 0.004).

## 2. Order

| Check | Result |
|---|---|
| Plan proposed | afc9733, 23:34:43 31 Dec (pushed 23:34:47) |
| Plan approved and script added | 2066b6a, 23:49:18, pushed 23:49:25 (origin/main reflog) |
| Step 1 began | 23:49:30 (log first line), **after** the push; cells A then B in one log; tables written 00:01 (A) and 00:14 (B); log ends 00:14:33, exit 0 |
| Prediction (plan section 6) written | 79e089a, 00:15:05 1 Jan, pushed 00:15:09 |
| Step 3 (cell D) began | 01:53:21 (log), **after** the prediction push; `undo_d32_n128.csv/.txt` written 02:06:04, opened in "x" mode (cannot have been written earlier and overwritten) |
| Section 6 unchanged after 79e089a | yes: `git diff 79e089a 9bef4f4 -- docs/research/H2_UNDO_PLAN.md` touches section 9 only; 90e0660 touches FINDINGS only |
| Script unchanged since 2066b6a | yes: only 2066b6a touches `scripts/h2_shape_undo.py`; `git diff 2066b6a HEAD -- scripts/ src/` is empty |
| All sets reproduce | 150 + 75 sets, "all 15 sets reproduce" for every seed in both logs; the script stops otherwise |
| Section 8 small-rise mark | no seed has a rise below 0.01 (smallest 0.0319, cell D seed 30) |

Two notes, neither a breach. (a) Step 1 began 5 seconds after the plan's push; the approval is recorded in D-052 and the plan header, so this is fine, but the gap leaves no time for anyone to read the pushed script before it ran. (b) As before, `results/` is git-ignored, so the order evidence for the tables is file times and logs, not commits.

## 3. Correction and numbers

### 3.1 The correction (`corrected()`)

- **across:** f = 1/√(mean over non-copies of |x⊥|²/(d − 1)); x⊥ of non-copies is multiplied by f. After it, that mean is exactly 1. ✔ Scaling is around 0, not around the non-copies' own x⊥ mean: right, because the true x⊥ has mean 0 and mean square 1 per direction, and the plan specifies a mean square. If the non-copies had a non-zero x⊥ mean, their variance would end slightly below 1; that is what the plan asked for.
- **along:** on each side (p > 0, p ≤ 0, non-copies only), p ← μ_side + g (p − μ_side), g = 1/√var. After it the side's variance is exactly 1. ✔ `torch.var` is the n − 1 (unbiased) variance; with about 5,000 points per side the difference from the n version is about 0.0002, negligible. Rescaling around the side's own mean, not ±√d, is what the plan's question needs ("only stretches; keeps blob positions"). Its consequence is that blob-position errors are left in, and they dominate W's level (section 3.4).
- **both:** order-independent. p and x⊥ are orthogonal parts of x; the across factor is computed from x⊥ only and changes only x⊥, the along factors from p only and change only p. ✔ The script's W_both equals what either order would give.
- **Copies untouched:** does not visibly bias L. Copy share at the peak (0.014 to 0.42) does not track L (cell A seed 23 has the lowest peak copy share, 0.014, and the highest L, 0.82; seed 22 the highest, 0.42, and the lowest L, 0.14). In the redraw, applying the fullest correction to copies as well changed L by at most 0.06 in three of four seeds and by 0.14 in one (cell D seed 31, peak copy share 0.31).
- **The rule:** `category()` uses ≤ 0.25 "most", ≥ 0.75 "little", else "part", as in plan section 3; `--rule` needs the median's category to equal `--category` and at least 4 seeds strictly below 0.5 (`--side below`), as in sections 4 and 6. ✔ The command in the log matches section 6's command.

### 3.2 Numbers (recomputed from the three CSVs, `recompute.py`)

| Figure | Recomputed | In the finding |
|---|---|---|
| A, L_both per seed | 0.532, 0.428, 0.143, 0.818, 0.509 | ✔ |
| B, L_both per seed | 0.142, 0.370, 0.149, 0.135, 0.273 | ✔ |
| Medians A, B | 0.509, 0.149 | 0.51, 0.15 ✔ |
| Pooled median (10), below 0.5 | 0.321; 7 of 10 | 0.32; 7 ✔ |
| L_across, A and B | 0.161 to 0.836 | 0.18 to 0.84 ✘ → **0.16 to 0.84** |
| L_along, A and B | 0.889 to 0.953 | 0.89 to 0.95 ✔ |
| W change at min, "both", A and B | 0.0002 to 0.0044 | 0.000 to 0.004 ✔ (say "both"; "along" alone raises min W slightly in 4 of 10 seeds: A22, A23, B22, B23) |
| W change at peak, "both", A and B | 0.0120 to 0.0616 | 0.012 to 0.062 ✔ |
| Fall left, "both", A and B | 0.191 to 1.191, median 0.691 | 0.19 to 1.19, 0.69 ✔ |
| Prior (5 draws with replacement from the 10, exact enumeration of 10⁵) | 0.268; from A alone 0.058; from B alone 0.317 | 0.27, 0.06, 0.32 ✔ |
| D, L_both per seed | 0.291, 0.574, 0.224, 0.535, 0.521 | ✔ |
| D median; below 0.5 | 0.521; 2 of 5 | 0.52; 2 ✔ |
| D, L_across | 0.240 to 0.583 | 0.24 to 0.58 ✔ |
| D, L_along | 0.925 to 0.988 | 0.93 to 0.99 ✔ |
| D, W change at min / peak, "both" | 0.016 to 0.029 / 0.043 to 0.053 | ✔ |
| "Three seeds 0.52 to 0.57" | 0.521, 0.535, 0.574 | ✔ |

Not in the findings, worth printing: the prior for the median's category alone, from the step-1 values, is "part" 0.67, "most" 0.32, "little" 0.01. Over all 15 seeds the median L_both is 0.370. A Mann-Whitney comparison of cell B with cell A (and of B with D) gives U = 22 of 25 each, two-sided p ≈ 0.06: the "B differs" reading is suggestive, not established.

### 3.3 Noise

One seed's L is a ratio whose denominator, the rise, is itself noisy: the five members at a centre differ in W by a standard deviation of 0.015 to 0.082, so the rise's SE is 0.011 to 0.045 against rises of 0.032 to 0.082. Within-seed SE of L (delta method): cell A 0.10 to 0.53, cell B 0.12 to 0.74, cell D 0.21 to 0.62. Only one seed of 15 (cell A seed 23, L 0.82, SE 0.10) is more than two SEs from 0.5. The spread of L across seeds (SD 0.24 in A, 0.10 in B, 0.16 in D) is no larger than the within-seed noise, so the seed-to-seed differences, and which side of 0.5 each seed falls on, may be noise. A member bootstrap (crude with 5 members, heavy-tailed where the resampled rise nears 0) agrees: for cell D's three seeds above 0.5 the chance of lying below 0.5 is 0.38 to 0.46. The plan's prior of 0.27 treated the ten step-1 values as exact and ignored the trend with d; it is a rough number, reproduced exactly but not precise.

### 3.4 Is the remainder an artefact of one stretch number? (scratch redraw, exploratory, not a finding)

Four seeds, min and peak members only (40 sets; all reproduced their stored W). Per side of 0 (non-copies unless stated): *perside_across* = one across factor per side; *whiten* = full covariance set to the identity around the side's own mean; *white_pos* = that, and the side mean moved to ±(1, …, 1); *+copies* = the same applied to copies too; *replace* = non-copies replaced by fresh true draws for their side (keeps each set's blob share and its copies).

| Seed | L both (script) | perside_across | whiten | white_pos | white_pos +copies | replace |
|---|---|---|---|---|---|---|
| D 31 | 0.574 | 0.624 | 0.555 | 0.982 | 0.845 | 0.957 |
| D 34 | 0.521 | 0.552 | 0.361 | 0.475 | 0.477 | 0.417 |
| A 23 | 0.818 | 0.844 | 0.587 | 0.128 | 0.126 | 0.403 |
| B 22 | 0.149 | 0.168 | −0.264 | −0.408 | −0.472 | −0.265 |

Moving the blob means to their true places, on top of whitening, lowers W far more than any stretch (for example cell D seed 31, min 0.159 → 0.097; cell A seed 23, min 0.151 → 0.093), so blob position is the largest error in W's level at both centres. Once it is fixed, the share of the rise left goes up in one seed (D31, to 0.98) and down in others (A23 to 0.13, B22 below 0). So "the share of the rise left" depends on which other errors are still present; W is a root-mean-square distance, and its rise does not split into additive parts. Full whitening on 5,000 points can over-fit the noise, and these are four seeds chosen after the fact, so this table proves nothing on its own; it shows only that the F-028/F-029 remainder is not a stable quantity and should not be called "something else".

## 4. Replacement wording

### F-028

**Title:** Stretching the non-copies' spread back to the truth after sampling removes about half of W's rise in cell A and most of it in cell B (median share of the rise left 0.51 and 0.15); the across-axis stretch does nearly all of it, the along-axis stretch almost nothing (H2 cause, undo plan step 1)

**Claim:** The samples of the min, peak and fall members were redrawn (all 150 sets reproduce their stored W and copy share exactly) and their non-copies stretched, with one number per set across the blob axis and one per side along it, so the spread across the axis, along it, or both is exactly right; copies were left as they are. The share of W's rise from min to peak that is left after the "both" stretch (min stretched too) is **+0.53, +0.43, +0.14, +0.82, +0.51 in cell A (median 0.51, category "part")** and **+0.14, +0.37, +0.15, +0.14, +0.27 in cell B (median 0.15, category "most")**; pooled median 0.32, below 0.5 in 7 of 10 seeds. The across-axis stretch alone leaves 0.16 to 0.84 (almost the same as "both"); the along-axis stretch alone leaves 0.89 to 0.95. The "both" stretch moves W at the min by 0.000 to 0.004 and lowers it at the peak by 0.012 to 0.062. Reported, deciding nothing: of W's fall from peak to fall centre, the "both" stretch leaves 0.19 to 1.19 (median 0.69).

**Limits:** exploratory; both cells seen before. One seed's share is noisy: the rise is measured with a standard error of 0.011 to 0.045 (five members per centre), so a seed's share has a standard error of 0.10 to 0.74, and only seed A23 (0.82) is clearly on one side of 0.5; the spread between seeds is no larger than this noise. The two cells disagree in category (A "part", B "most"; Mann-Whitney p ≈ 0.06). The share left is a property of this one correction, not of the samples: in a sceptic's scratch redraw of four seeds, fuller per-side corrections (full covariance, blob position) gave shares from −0.47 to +0.98, because W's rise does not split into additive parts; blob position, not spread, is the largest error in W's level. So this says how much of the rise one stretch number per set removes; it does not say what the rest is, or why the network shrinks its samples. Copy share at the peak does not track the share left. One data family, SGD, width 128.

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-028-F-029.md`): order clean (script 2066b6a pushed before step 1); every figure reproduces from the tables except the across-only range (0.16, not 0.18, to 0.84); the "W at the min" range is for "both"; per-seed noise and the dependence of the share on the correction chosen are added; "the rest is something else" is not claimed.

### F-029

**Title:** The cell D prediction fails narrowly: after the one-number stretch, the median share of W's rise left is 0.52, inside the predicted "part" category, but below 0.5 in only 2 of 5 seeds (4 needed); the three seeds above 0.5 (0.52 to 0.57) are within noise of it (H2 cause, undo plan step 3, cell D)

**Claim:** All 75 sets reproduce their stored W and copy share exactly. The share of W's rise left after the "both" stretch is **+0.29, +0.57, +0.22, +0.54, +0.52 (median 0.52)**. The median lies in the predicted category ("part", 0.25 to 0.75), but only 2 of 5 seeds are below 0.5, so **the prediction (both conditions) does not hold**. As in cells A and B, the across-axis stretch does nearly all of it (left 0.24 to 0.58) and the along-axis stretch almost nothing (left 0.93 to 0.99). Unlike cells A and B, the stretch also lowers W at the min, by 0.016 to 0.029 (at the peak by 0.043 to 0.053): in cell D the samples are already too narrow at the min. Left unstretched, the min would sit above the stretched peak in 3 of 5 seeds (share left −0.40 to +0.13).

**Limits:** the prediction was a fair test (prior 0.27) and it failed on its side condition. The failure is narrow and within noise: the three seeds above 0.5 have standard errors of 0.21 to 0.41 from their five members each and lie 0.05 to 0.29 standard errors above 0.5, so the side each falls on is not determined; the median's category, the part the data can speak to, held (prior about 0.67). It is still a failure by the rule fixed in advance. Read with cells A and B (exploratory), the one-number stretch leaves about half the rise in cells A (median 0.51) and D (0.52) and about a seventh in cell B (0.15): **the wrong across-axis spread carries a real part of the rise in every cell, but one stretch number per set does not remove all of it.** The share left is not a fixed "remainder": a sceptic's scratch redraw found that fuller corrections move it a long way in both directions, so it is not evidence of a second cause. This is an accounting of W after sampling, not a change to the network; it does not say why the network shrinks its samples. Seed 33's set is from its stored first run (its window ends before the join). One data family, SGD.

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-028-F-029.md`): order clean (prediction 79e089a pushed 98 minutes before the cell D run; script unchanged since 2066b6a); every figure reproduces; the rule is the plan's; the failure stands but is within per-seed noise, and "about half the rise is something else" is replaced by "one stretch number per set does not remove about half of it".

### Plan section 9

Step 1 (cells A and B, exploratory): F-028. Step 3 (cell D, confirmation, read once, 1 January 2027): **the prediction does not hold.** The median share of the rise left, 0.52, lies in the predicted category, but only 2 of 5 seeds are below 0.5 (4 needed) (F-029); the three seeds above 0.5 (0.52 to 0.57) are within their own noise of it. With cells A and B: the across-axis spread carries a real part of W's rise in every cell, and one stretch number per set leaves about half the rise in cells A and D. The share left depends on which other errors are corrected (sceptic scratch redraw), so it does not identify a second cause. Sceptic: passed with changed wording, 1 Jan 2027 (`sceptic-F-028-F-029.md`).

## 5. What a committed reader must print before citation

A committed script (for example an extension of `scripts/h2_shape_read_all.py`, reading only the three undo CSVs) should print, per cell and seed:

1. L_across, L_along, L_both (three decimals), and the fall shares for each correction.
2. Per cell: the median L_both and its category, the count below 0.5; the pooled A+B median (0.32) and count (7 of 10).
3. The ranges as cited: L_across and L_along per cell and pooled over A and B; W change at the min and at the peak for "both".
4. The fall-share range and median for A+B (0.19 to 1.19, 0.69).
5. The prior: exact enumeration of five draws with replacement from the ten step-1 L_both values, pooled (0.27) and per cell (0.06, 0.32), and the category-only prior (part 0.67).
6. Cell D's share left with the min unstretched (−0.40 to +0.13), if the "min already too narrow" sentence is kept.
7. Each seed's rise, its standard error and the standard error of its L from the five members (delta method), if the noise sentences are kept.
8. Copy share per centre (five-member mean), if the "copies do not track L" sentence is kept.

The scratch corrections in section 3.4 are not stored results. If F-028 or F-029 cite them by number, they must first be rerun by a committed script under a plan, all seeds, labelled exploratory; otherwise cite them only as "a sceptic's scratch redraw found the share depends on the correction".

## Summary

F-028 passes with changed wording (one range wrong: across-only leaves 0.16, not 0.18, to 0.84). F-029's failure stands and passes with changed wording. Order is clean for both, the correction code matches the plan (both corrections exact, "both" order-independent, rule as written) and every other figure reproduces. Two substantive changes: one seed's share of the rise left has a standard error of 0.10 to 0.74, so cell D's three seeds at 0.52 to 0.57 are within noise of 0.5 and the failure is narrow; and the "about half is something else" reading is not supported, because fuller corrections on four redrawn seeds move the share from −0.47 to +0.98.
