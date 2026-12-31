# Sceptic pass on F-023 (31 Dec 2026), verdict: passes with changed wording

Role: sceptic. Checked at 51b70d1, branch research/r2-c1, tree clean. Nothing was trained or sampled; everything below is read from the stored tables. Read-only scratch scripts (run from the repo root with `nice -n 10 uv run python <path>`, a few seconds and well under 1 GB each): `sceptic_placebo.py` (centres, partners, reproduction against the stored results table, every quoted number, leave-one-member-out) and `sceptic_transfer.py` (how much of the donor's W a band swap hands over; the partner rule's imbalance). Copies and their full output are in the shared notes folder under `sceptic-F-023-scripts/`; they are not in the repository.

Words used: W is the sliced Wasserstein distance to the true distribution (lower is better). R_k is the share of the rise in W removed when band k uses the pre-rise (min) network; P_k the same with another peak member's network (the placebo). Both divide by the same bottom line, Σ_j [W(peak_j) − W(min_j)]. "Rises" as a unit means the seed's mean rise per member pair. Band 6 is t from 1 to 3, the highest noise.

## 1. What was checked and holds

- **Order (TRACKS check 3).** Section 5 (prediction and outcome categories) was written at a51a987 (12:20:48) and not changed at 508f121, which only changed the status line and added both scripts. 508f121 was committed 12:29:37 and pushed 12:29:46; the log starts 12:30:00 and ends 13:25:15; the placebo CSV and TXT are dated 13:24:45. After 508f121 only `docs/PROGRESS.md`, `FINDINGS.md` and plan section 9 changed; no file under `scripts/`, `src/`, `tests/` or `configs/`. The cell D earlier-network CSV used for R is dated 10:13:29, before the plan existed. `h2_cause_mean.py`, `h2_cause_swap.py` and `h2_read_stored.py` last changed at bb6cbea, 5780824 and before; the placebo script imports them unchanged.
- **The rule script applies exactly section 5.** (a) median R6 − P6 ≥ 0.10, (b) R6 > P6 in ≥ 4 of 5, all five seeds counted; the "fails, P6 at least half" branch uses median P6 ≥ 0.5 × median R6. Re-run here: (a) −0.009, (b) 2 of 5, "fails otherwise: inconclusive". My independent recomputation agrees to every digit.
- **The "half" line.** Median R6 0.43444, half 0.21722, median P6 0.21404: margin 0.0032. The plan's own written figure is "0.215 or more"; against it the margin is 0.0010. Both give the same category.
- **Partner rule.** Every placebo row's `partner_step` equals the plan's rule (offsets −2,000→0, −1,000→+1,000, 0→+2,000, +1,000→−1,000, +2,000→0), checked from the frozen centres rather than from the script's index arithmetic.
- **Same denominator.** I rebuilt Σ_j [W(peak_j) − W(min_j)] from the stored results table (not from either CSV), with members found by step offset from the frozen centres; R and P from it equal the rule script's.
- **Reproduction is against stored rows.** The script draws each of the ten members without a swap and stops unless W and copy share equal the stored `SampleMetricRow` exactly; the log shows it passed for all five seeds. Independently, all 50 network rows in the placebo CSV and in the earlier-network CSV equal the stored table bit for bit. The log's printed table equals the stored TXT.
- **The real and placebo swaps use the same machinery:** same `swapped` function, same stored start of the peak member, same seven bands.
- **Every number in F-023, plan section 9 and the new Limits sentences reproduces**: P6 0.21, −0.23, 0.14, 0.36, 0.68 (seed 32 is 0.145, rounds to 0.14 as printed); R6 0.43, 0.67, 0.04, 0.32, 0.67; R6 − P6 +0.22, +0.90, −0.10, −0.04, −0.01; median −0.009; 2 of 5; P6 > R6 in 3 of 5 (seeds 32 to 34, by 0.10, 0.04 and 0.01); median P6 0.214 against 0.434; per-member band-6 placebo range −1.93 to +3.08 rises (seed 30); medians of P in bands 0 to 5 are 0.003, 0.002, 0.007, 0.021, 0.027, 0.091 ("0.00 to 0.09"); bands 4 and 5 positive in 5 of 5; min-to-peak distances 7,046 (seeds 30, 34), 16,560 (32, 33), 29,404 (31).
- **The failure is recorded as it stands**, with the fixed category, nothing re-run.

## 2. What does not hold as written

1. **"About as much" (F-023 title, plan section 9).** The median P6 is 0.21 against 0.43, about half, as F-023's own Limits-sentence copies in F-021 and F-022 say. "About as much" holds for 3 of 5 seeds, not for the median.
2. **The placebo is not measuring the cost of a swap.** Found after the run by this pass (exploratory): a band-6 swap hands over most of the W difference between the two networks, whatever the donor. Over the 25 peak members, regressing the drop in W on W(own) − W(donor) gives slope 0.87, r = 0.98 for the placebo and slope 0.86, r = 0.88 for the earlier network. In bands 0 to 4 the same slope is 0.00 to 0.01 for both. So band 6 sets most of a sample set's W in this setup, for any two checkpoints.
3. **The partner rule is not one-to-one, so that handed-over part does not cancel.** The centre member donates twice and the −2,000 member never. Summed over the five members, Σ_j [W(peak_j) − W(partner_j)] = W(−2,000 member) − W(centre member). Divided by the rise this is −0.44, −0.49, +0.15, +0.20, +0.57 for seeds 30 to 34, against P6 +0.21, −0.23, +0.15, +0.36, +0.68: same sign in 4 of 5, close in seeds 32 to 34. P6 is therefore largely one checkpoint-to-checkpoint W difference at the peak, which by design has no reason to be zero, plus a remainder. The plan did not foresee this; the asymmetry was in the approved plan (section 3), so the run is valid by its rule, but the reading "a same-stage swap does about what the earlier-network swap does" is mostly a reading of which of two peak checkpoints happened to have the higher W.
4. **F-021/F-022 Limits: "it may be how much the high-noise output changes between any two checkpoints".** Close, and now measurable: what moves is W, and a band-6 swap passes on nearly all of the W difference between donor and receiver. That also changes how F-022 should be read: R6 > 0 in 15 of 15 seeds follows largely from the donor (the min) having the lower W. It shows band 6 carries the rise, as it carries most W differences between checkpoints; not that band 6 is special to the rise.
5. **F-021/F-022 Limits: "In bands 0 to 5 the same-stage swap barely moves W".** True for bands 0 to 4 (median P at most 0.03). Band 5 lowers W in 5 of 5 seeds, median 0.09, up to 0.25 (seed 30), per member up to +0.59 rises.
6. **"The negative R of the middle bands comes from putting in a score that differs more ..., not from the join alone" (F-023) and "the middle-band negatives come from swapping in a more different score" (F-021, F-022).** The placebo shows that joining two nearly equal networks does not make W worse in bands 3 to 5 (P > 0 in 14 of 15 seed-band pairs; R < 0 in 12 of 15 in cell D). It does not show *why* the earlier network's swap is worse there: this run did not measure how different the scores are, and the true-score swaps in the middle bands (the evidence for a cost of joining unlike scores) were drawn in cells A and B, not cell D. "Comes from" should be "needs"; the two explanations (a cost of joining unlike scores, or the earlier network being worse there) are not separated.
7. **The seed-31 remark (F-023 Limits).** Seed 31's R6 − P6 of +0.90 is mostly its P6 of −0.23, which is mostly its −2,000 member having lower W than its centre member (−0.49 rises handed over, point 3). Seed 30, at the *nearest* min (7,046 steps), also has R6 > P6 (+0.22), and seeds 32 and 33 at 16,560 have R6 < P6. Five seeds show no pattern with distance; the remark invites a reading the data do not support.
8. **"It removes the evidence that band 6 is where it comes from" (F-023 Limits)** is a little too strong in one direction and misses the other: band 6 still carries most of the rise as measured (R6 0.04 to 0.67), because it carries most W differences. What is gone is the evidence that it is *specific* to the rise.

## 3. What a hostile reviewer would also raise (no wording change asked beyond section 4)

- **Power.** Per-seed standard error of P6 (per-member spread / √5) is 0.23 to 0.86; of R6, 0.19 to 0.51. A per-seed margin of 0.10 cannot be resolved at that noise, and (b) asks for 4 of 5. Leaving out one member per seed, the rule would hold in 260 of 3,125 choices (8%) and the count of R6 > P6 runs from 1 to 5 of 5. "Inconclusive" is the right word; the test could hardly have come out otherwise unless band 6's specific effect were large.
- **Symmetry with the real swap.** The real swap pairs each peak member with its own min member, one to one, always an earlier donor. The placebo has later donors for three members and earlier for two, and is not one to one (point 3). A cyclic rule (j → j + 2 counted round the five members) would cancel the handed-over part exactly. Separately, beyond the handed-over part the regressions leave an offset per member of about +0.010 W for the placebo and −0.019 W for the earlier network; the earlier-network offset is an extrapolation (its W differences are all rises, none near zero) and should not be read as a measured cost.
- **Distance.** The placebo partner is 2,000 steps away; the min is 7,046 to 29,404. Because a band-6 swap hands over the donor's W, the distance matters only through how different the two W values are; at the peak, neighbouring members already differ by up to about 3 rises.
- **Regression to the mean.** The peak centre is chosen as the highest five-member average, so the peak members' W is selected on its noise. Any swap that re-draws part of that noise lowers W on average. Mean W after the placebo band-6 swap is below C_peak in 4 of 5 seeds. This may be part of the positive remainder in P6 and of the small positive P in bands 4 and 5; nothing here separates it.
- **Five seeds, one cell, one data family, SGD, width 128, one sampler.** F-023 says so.
- **Post hoc.** The transfer slopes in points 2 to 4 were found by this pass after seeing the data. They are exploratory and decide nothing; no committed script prints them.

## 4. Verdict and replacement wording

### F-023: passes with changed wording

The verdict itself stands: the prediction and categories were pushed before the run, the scripts did not change, the rule applies exactly section 5, every quoted number reproduces, and the outcome is "inconclusive" by 0.003 (0.001 against the plan's written 0.215).

Replace the title with:

> ## F-023  The placebo prediction fails: a same-stage band-6 swap removes a median 0.21 of the rise, about half of the pre-rise network's 0.43, and more than it in 3 of 5 seeds; band 6's effect in cell D is not shown to be specific to the rise (H2 cause, placebo, cell D)

In Claim, replace "The median P6 (0.214) is just under half the median R6 (0.217), so by section 5's fixed categories the outcome is "fails otherwise: inconclusive", by 0.003; read plainly, a swap between two checkpoints of the same stage does at high noise about what the earlier-network swap does." with:

> The median P6 (0.214) is just under half the median R6 (0.217; the plan's written figure is 0.215), so by section 5's fixed categories the outcome is "fails otherwise: inconclusive", by 0.003 (0.001 against the written figure).

In Claim, replace "Single same-stage swaps in band 6 move W by −1.93 to +3.08 rises per member, so the high-noise output changes a lot from one checkpoint to the next." with:

> Single same-stage swaps in band 6 move W by −1.93 to +3.08 times the seed's rise per member (the earlier-network swap: −1.17 to +2.51). Found after the run by the sceptic pass (exploratory, deciding nothing): a band-6 swap hands over most of the W difference between the two networks, whichever the donor. Over the 25 members, the drop in W regressed on W(own) − W(donor) has slope 0.87 (r = 0.98) for the placebo and 0.86 (r = 0.88) for the earlier network; in bands 0 to 4 the slope is 0.00 to 0.01. The plan's partner rule is not one-to-one (the centre member donates twice, the −2,000 member never), so the handed-over part does not cancel over the five members: it equals the W difference between the −2,000 and centre members, −0.44, −0.49, +0.15, +0.20, +0.57 rises for seeds 30 to 34, against P6 +0.21, −0.23, +0.15, +0.36, +0.68. P6 is therefore largely one checkpoint-to-checkpoint W difference at the peak, not the cost of a swap, and its per-seed standard error is 0.23 to 0.86.

In Claim, replace "so the join itself does not make W worse there; the negative R of the middle bands (F-021, F-022) comes from putting in a score that differs more from the peak network's (the earlier network or the exact true score), not from the join alone." with:

> so joining two nearly equal networks does not make W worse there (bands 3 to 5 positive in 14 of 15 seed-band pairs). The negative R of the middle bands (F-021, F-022; 12 of 15 cell D seed-band pairs in bands 3 to 5) therefore needs a donor that differs more, such as the earlier network or the exact true score. Whether that is a cost of joining unlike scores or the earlier network being worse there is not separated: this run did not measure how different the scores are, and the true-score middle-band swaps were drawn in cells A and B, not cell D.

In Limits, replace "and seed 31 (the farthest min, R6 − P6 = +0.90) is the one seed where the earlier network clearly beats the placebo." with:

> Seed 31 (the farthest min, 29,404 steps) has the largest R6 − P6 (+0.90), but mostly because its −2,000 peak member has a lower W than its centre member; seed 30, at the nearest min (7,046 steps), also has R6 > P6 (+0.22). Five seeds show no pattern with distance. Leaving out one member per seed, the prediction would hold in 260 of 3,125 choices (8%). A one-to-one partner rule (for example j → j + 2 counted round the five members) would cancel the handed-over part exactly; none was run. The transfer slopes in Claim were computed after the run and need a committed script before they appear on the site or in the preprint.

In Limits, replace "It does not show where the rise comes from; it removes the evidence that band 6 is where it comes from." with:

> It does not show where the rise comes from. It also does not show band 6 is special to the rise: in this setup most of the W difference between any two checkpoints is carried by band 6, and the rise is one such difference.

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-023.md). Order, rule, categories, partners, denominator, reproduction and every number checked; "about as much" corrected to about half; added that a band-6 swap hands over most of the donor's W and that the partner rule does not cancel it; middle-band and seed-31 readings qualified.`

### The placebo sentence in F-021 and F-022 Limits: change in both

Replace, in both entries, "Placebo (F-023, 31 Dec, confirmation): ... not from the join alone." with:

> Placebo (F-023, 31 Dec, confirmation, inconclusive): a band-6 swap between two peak checkpoints of the same stage removes a median 0.21 of the cell D rise, about half of R6, and more than R6 in 3 of 5 seeds, so band 6's effect is not shown to be specific to the rise. A band-6 swap hands over most of the W difference between the two networks whatever the donor (sceptic pass, exploratory), so band 6 carries W differences between checkpoints in general, and R6 > 0 follows largely from the pre-rise network having the lower W. In bands 0 to 4 the same-stage swap barely moves W (median P at most 0.03) and in band 5 it lowers W a little (median 0.09, positive in 5 of 5), so joining two nearly equal networks does not make W worse there; the middle-band negatives need a donor that differs more, and whether that is a cost of joining unlike scores or the earlier network being worse there is not separated.

### Plan section 9

Replace "Read plainly: a same-stage swap at high noise removes about as much of the rise as the earlier-network swap, so band 6's effect is not shown to be about the rise." with:

> Read plainly: a same-stage swap at high noise removes about half as much of the rise as the earlier-network swap in the median, and more than it in 3 of 5 seeds, so band 6's effect is not shown to be specific to the rise. The sceptic pass found after the run that a band-6 swap hands over most of the W difference between the two networks and that this plan's partner rule does not cancel that part, so P6 is largely one checkpoint-to-checkpoint W difference (`sceptic-F-023.md`).

Section 9 is the plan's result paragraph, so a dated sentence there does not change the approved prediction.

## 5. Before anything is published

No committed script prints the transfer slopes, the partner-imbalance figures, the per-seed standard errors or the leave-one-member-out count. Add them to `scripts/h2_cause_read_all.py` (or a new reader) before any appears on the site or in the preprint; the scratch scripts can serve as a starting point. If the research track wants a cleaner placebo, it needs a new plan with a one-to-one partner rule and a prediction written against the transfer reading above; nothing here asks for a run.
