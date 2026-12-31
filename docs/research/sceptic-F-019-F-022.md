# Sceptic pass on F-019, F-020, F-021 and F-022 (31 Dec 2026), verdict: all four pass with changed wording

Role: sceptic. Checked at ff73d74, branch research/r2-c1, tree clean for `scripts/`, `src/`, `configs/` and `docs/`. Nothing was trained or sampled; everything below is read from the stored tables. Read-only scratch scripts (run from the repo root with `nice -n 10 uv run python <path>`, about 20 s and 1 GB each): `sceptic_h2_cause.py` (every quoted number, the frozen centres, the reproduction and denominator checks), `sceptic_fall.py` (band 6 at min, peak and fall; spread definitions; leave-one-pair-out), `sceptic_null.py` (rough null for the cell D rule; true-score swaps at middle noise). Copies and their full output are in the shared notes folder under `sceptic-F-019-F-022-scripts/`; they are not in the repository.

Words used: W is the sliced Wasserstein distance to the true distribution (lower is better). C is the mean W over five checkpoints. R_k is the share of the rise in W removed when band k of the noise uses the earlier network. Band 6 is t from 1 to 3, the highest noise.

## 1. What was checked and holds

- **Order (TRACKS check 3).** First plan: section 6 committed 63d56f4 21:08:25 and pushed 21:08:27 on 30 Dec; cell B log runs to 22:00:15 and the cell B start commit 5838f7b is 21:23:45. Revised plan: section 6 committed 9eac599 05:29:41 and pushed 05:29:43 on 31 Dec; the cell D log starts 09:27:07 and ends 10:13:49; the cell D CSV is dated 10:13:29. The step 1 outputs (04:52 and 05:28) come before 9eac599. `h2_cause_mean.py` last changed at bb6cbea, `h2_cause_swap.py` at 5780824, the frozen readers `h2_confirm_read.py` and `h2_read_stored.py` on 17 Dec. The only file added after the cell D run is the rule script (ff73d74).
- **The rule script applies exactly section 6.** Band 6, θ = 0.10, at least 4 of 5, (b) as "no other band larger" (a tie would pass; there are none). θ = 0.27 / 2 = 0.135, rounded down to 0.10, as section 4 says. Re-run: 4 of 5, seed 32 fails both (a) and (b). My independent recomputation gives the same.
- **Denominator.** For all 15 seeds, Σ_j [W(peak_j) − W(min_j)] from the CSV equals 5 × (C_peak − C_min) from the frozen reader's own `read_curve`, `on_grid` and `find_dip` to within 1e-12.
- **Centres.** The min and peak centres in every CSV equal the ones the frozen reader picks when re-run here (cell S: 0.0268 A, 0.0228 B, 0.0342 D). Seed 30's P2a miss is reproduced (rise 0.0319 below S).
- **Reproduction check.** Every no-swap row in all five CSVs (100 member sets in step 1, 50 in cell D, 20 min/peak sets in F-019/F-020) has W and copy share bit-for-bit equal to the stored row.
- **Joined seed 33.** The cause script joins the stored run and its continuation exactly as the frozen reader does; no step appears twice across the two run ids; seed 33's members (18,126 to 38,686) all come from the original run, so the continuation does not touch the numbers.
- **Every number quoted in F-019 to F-022 and plan section 9 reproduces from the CSVs**, except the one labelling slip on "sampling spread" in F-019 and F-020 (section 2). This includes R per band and seed, medians 0.57 / 0.27 / 0.43, 10 of 10, 14 of 15 and 15 of 15, others at most 0.11, bands 3 to 5 negative in 28 of 30 (low −0.63), band 5 negative 5 of 5 in cell D (low −0.57), per-pair ranges −1.78 to +3.71 (B seed 23) and −1.17 to +2.51 (cell D), true-score ranges 0.70 to 1.16 / 0.28 to 1.04 / 0.17 to 1.05, the F-019 blob shares and W of non-copies, and F-020's rises and R6 2.32 and 1.40.
- **F-020's failure is recorded honestly:** the prediction, the rule, the 2 of 5 and the flaw in the plan are all stated, and the plan's section 9 says the same.

## 2. What does not hold as written

1. **"Sampling spread" is a standard deviation, not a spread.** `h2_cause_swap.py` prints the population standard deviation of three W values. F-019's "spreads 0.0005 to 0.0067" and F-020's "0.0007 to 0.0058" reproduce as standard deviations; largest minus smallest is 0.0013 to 0.0158 (cell A) and 0.0017 to 0.0142 (cell B).
2. **F-019's title says "no other band removes any in most seeds".** Band 1's earlier-network R in cell A is −0.01, +0.02, −0.08, +0.20, +0.19: positive in 3 of 5 seeds. Bands 0 to 5 are negative in 21 of 30 seed-band pairs, so "most pairs" is right but "most seeds" is not, for band 1.
3. **F-021's title says band 6 "is the only band that does" carry part of the rise.** Band 1 has R > 0 in 4 of 5 cell A seeds and 2 of 5 cell B seeds (up to 0.10), and cell A seed 23 band 5 is +0.11. Band 6 is the *largest* in 10 of 10, not the only positive one.
4. **F-021's "at middle noise the network improved while the rise built up" is not supported.** In the F-019 and F-020 tables, putting the *exact true score* into bands 3 to 5 at the peak also makes W worse, in 14 of 15 (cell A) and 15 of 15 (cell B) seed-band pairs, by up to 0.056. The true score cannot be worse than the network, so swapping one band carries a cost of its own where it joins the rest of the path. A negative R in the middle bands is at least partly that cost, not evidence that the network got better there.
5. **F-021's "the gap between the cells is real, not wobble" is too strong.** On seed-level R6, 1 of 25 cross-cell pairs is out of order (A seed 20 0.36 below B seed 21 0.39; exact one-sided rank test 2/252). But each seed's R6 is itself noisy: its per-pair mean is more than 2.78 standard errors above zero (t, 4 degrees of freedom) in 3 of 10 seeds only (A 1.1, 3.5, 1.5, 3.2, 3.5; B 0.8, 0.7, 0.3, 0.4, 2.7). Both cells were seen, and they differ in d and n.
6. **Plan section 8 asked for this to be reported in F-022, and it is not:** one checkpoint pair decides three of the five cell D seeds. Leaving out pair 1 of seed 30 or pair 0 of seed 33 turns that seed into a miss; leaving out pair 2 of seed 32 turns it into a pass. Over all 3,125 ways of leaving out one pair per seed, the count runs from 2 to 5 and is at least 4 in 70% of them. F-022 reports the spread but not that a single pair decides a seed.
7. **The confirmation bar is low.** Inside each cell D seed the band-6 per-pair mean is 0.2 to 1.8 standard errors from zero. A rough model (each seed's R6 normal with mean 0 and its observed pair-to-pair spread, other bands as observed) passes the section 6 rule about 6% of the time. The stronger evidence is that R6 > 0 in all 5 cell D seeds (one-sided sign test 1/32) and in 15 of 15 overall. This is also the second confirmation tried for this question: after F-020 failed at θ = 0.5, the measure changed and the bar dropped to 0.10. Both changes are written down in advance and are legitimate. But a reader should be told, and F-022 says only "θ = 0.10 is a low bar".
8. **"About a quarter to two thirds" (F-022 Limits)** leaves out seed 32 (0.04): seed R6 runs 0.04 to 0.67 in cell D and 0.04 to 0.74 over all 15 seeds; the cell medians are 0.27 to 0.57.
9. **Not added to `scripts/` yet:** F-019's blob shares and W of non-copies, F-020's rule count, and the pooled counts (14 of 15, 15 of 15, 28 of 30). No committed script prints them. My scratch script reproduces them all, but under the project's rule they need a committed reader before they appear on the site or in the preprint. F-019 already says so.

## 3. What a hostile reviewer would also raise (no wording change asked; for the research session to weigh)

- **R values do not add up.** Per seed, the sum of R over the seven bands runs from −1.47 to +1.04. So R_k is "what a swap of band k alone does", not a share of the rise that band k owns. "Band 6's share of the rise" should be read that way.
- **The splice cost is uneven across bands.** Band 6 is where the sampler starts, so a band-6 swap has one join (at t = 1); bands 1 to 5 have two. If joins cost W (point 4), the design favours the end bands in part (b). Band 0 also has one join and stays near 0, which argues against this being the whole story, but nothing measured separates the two. The sampler takes 34 score calls in band 6, against 33 to 38 in bands 2 to 5 and 67 to 72 in bands 0 and 1, so band 6 is not favoured by step count.
- **Band 6 is imperfect throughout, not only at the peak.** In the F-019/F-020 tables the true score in band 6 lowers W at the *min* checkpoint too, by 0.013 to 0.154, often as much as at the peak (0.004 to 0.093). The earlier-network swap at the *fall* checkpoint still lowers W in every cell A seed (0.002 to 0.031), while in cell B it raises W in 3 of 5 seeds. So "the network's high-noise answer drifts during the rise" fits cell A. Whether that drift undoes itself in the recovery is not shown, and cell B points the other way.
- **The "min" is the left edge of the reading grid in 14 of 15 seeds** (20,126, the first centre the frozen reader allows; only cell A seed 20 differs). The "pre-rise network" is therefore "the network at about 20,000 steps", not a measured lowest point. This is by the frozen rule and changes nothing computed, but "pre-rise minimum" overstates what is known about it.
- **No placebo swap.** Nothing measures what a band-6 swap between two peak members (same stage, different checkpoint) does. Without that, part of band 6's large per-pair spread (−1.78 to +3.71) could be checkpoint-to-checkpoint sensitivity at high noise rather than the rise.
- **Blob share.** In cell D seeds 31 and 34, the + blob share at the peak (0.536, 0.525) goes back to 0.491 and 0.497 with the band-6 swap, but in cells A and B the averaged blob shares at the peak stay within 0.467 to 0.527. The high-noise effect is not just a blob-share shift. F-019 already says so for seeds 23 and 24.
- **Multiple comparisons.** The confirmation tests one band named in advance, so there is no multiplicity inside step 3. Over the whole question it is two confirmations, seven bands looked at, two measures and two thresholds. The pooled "14 of 15" includes the 10 seeds the band was chosen from.
- **Scope.** One data family (two blobs), SGD, width 128, one sampler (300-step Heun ODE), three (d, n) settings. TRACKS checks 5 and 6 are not met for this question; the findings already say so.
- **Plan section 2 slip (record only):** it names the cell D timing swap as "seed 31, peak centre 27,172", but seed 31's peak centre by the frozen reader is 49,530 (27,172 is the peak of seeds 30 and 34). Either the seed or the centre is misnamed. The swap was not read, so nothing changes; the research session may want to add a dated note rather than edit the approved text.

## 4. Verdicts and replacement wording

### F-019: passes with changed wording

Replace the title with:

> ## F-019  At the single peak checkpoint, the pre-rise network in the highest-noise band (t from 1 to 3) removes 0.47 to 0.78 of the rise, more than any other band in every seed; read on single checkpoints and superseded by F-021 (H2 cause, step 1, cell A)

In Claim, replace "In bands 0 to 5 the earlier-network swap removes at most 0.20 (seed 23, band 1) and is negative in most seed-band pairs, down to -0.74 (seed 24, band 4): there the later network is better than the earlier one." with:

> In bands 0 to 5 the earlier-network swap removes at most 0.20 (seed 23, band 1) and is negative in 21 of 30 seed-band pairs, down to −0.74 (seed 24, band 4); band 1 is positive in 3 of 5 seeds (0.02, 0.20, 0.19).

In Claim, replace "W from sampling alone (three starts) spreads 0.0005 to 0.0067 at the peak." with:

> W from sampling alone (three starts) has a standard deviation of 0.0005 to 0.0067 at the peak (largest minus smallest 0.0013 to 0.0158).

Add to Limits:

> The single-checkpoint R was later found to be flawed (F-020: wobble can be as large as the rise). F-021 re-reads these seeds on five-checkpoint averages and gets band-6 R 0.36 to 0.74. The exact true score put into bands 3 to 5 makes W worse in 14 of 15 seed-band pairs, so a band swap carries a cost of its own, and negative R in the middle bands does not show that the later network is better there (sceptic report, 31 Dec).

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-019-F-022.md). Every number reproduces from the stored CSV; the spread is a standard deviation; band 1 is positive in 3 of 5 seeds; superseded by F-021.`

### F-020: passes with changed wording

Replace the title with:

> ## F-020  The cell B confirmation of the high-noise band fails: band 6 removes about a third of the rise (0.32, 0.32, 0.28) in the three seeds whose single-checkpoint rise is positive, not half; the rule's two passes come from seeds whose single-checkpoint rise is negative, though their five-checkpoint rise is positive (H2 cause, step 3, cell B)

In Claim, replace "Sampling alone spreads W by 0.0007 to 0.0058 at the peak." with:

> Sampling alone gives W a standard deviation of 0.0007 to 0.0058 at the peak (largest minus smallest of three starts 0.0017 to 0.0142).

In Claim, after "(rise -0.026 and -0.063)", add:

> although their five-checkpoint rises by the frozen rule are positive (0.059 and 0.050)

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-019-F-022.md). Every number and the 2 of 5 reproduce; the failure is recorded as it stands; "real rise" replaced, since seeds 22 and 23 have real five-checkpoint rises.`

### F-021: passes with changed wording

Replace the title with:

> ## F-021  Read on five-checkpoint averages, the pre-rise network in the highest-noise band removes part of the rise in all 10 seeds of cells A and B, more than any other band in all 10; its share is about 0.57 in cell A and 0.27 in cell B, and the gap persists on the averaged measure (H2 cause, revised plan step 1)

In Claim, replace "Every other band is at most 0.11 in any seed, and bands 3 to 5 (t from 0.03 to 1) are negative in 28 of 30 seed-band pairs (as low as −0.63): putting the earlier network back there makes W worse, so at middle noise the network *improved* while the rise built up." with:

> Every other band is at most 0.11 in any seed (band 1 is positive in 6 of 10 seeds, up to 0.10). Bands 3 to 5 (t from 0.03 to 1) are negative in 28 of 30 seed-band pairs (as low as −0.63): putting the earlier network back there makes W worse. That does not show the network improved at middle noise. In F-019 and F-020, the exact true score put into bands 3 to 5 also makes W worse, in 29 of 30 seed-band pairs, so a swap carries a cost of its own where it joins the rest of the path.

Add to Limits:

> The gap between cells rests on seed-level R6 values that each carry large pair-to-pair noise: a seed's band-6 mean is more than 2.78 standard errors above zero in only 3 of 10 seeds. One of 25 cross-cell seed pairs is out of order (cell A seed 20 at 0.36, below cell B seed 21 at 0.39). The cells also differ in d and n, so this does not say what makes the gap. R values of different bands do not add up: their sum per seed runs from −1.47 to +1.04, so R_k is what a swap of band k alone does, not a share the band owns.

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-019-F-022.md). Every number reproduces; "the only band that does", "real, not wobble" and "the network improved at middle noise" removed or qualified.`

### F-022: passes with changed wording

The verdict itself stands: the prediction was fixed and pushed four hours before the run, the script did not change, the rule script applies exactly section 6, and 4 of 5 reproduces.

In Claim, replace "Over the three cells, band 6 is the largest band in 14 of 15 seeds and has R > 0 in 15 of 15; its median share of the rise is 0.57 (A), 0.27 (B) and 0.43 (D)." with:

> Over the three cells, band 6 is the largest band in 14 of 15 seeds and has R > 0 in 15 of 15 (10 of these are the seeds the band was chosen from); its median R is 0.57 (A), 0.27 (B) and 0.43 (D).

In Limits, replace "the claim is that band 6 carries a consistent part of the rise (about a quarter to two thirds), not all of it" with:

> the claim is that band 6 carries a consistent part of the rise (median R 0.27 to 0.57 across the three cells; 0.04 to 0.74 across the 15 seeds), not all of it

Add to Limits:

> As plan section 8 asks: one checkpoint pair decides three of the five seeds. Leaving out pair 1 of seed 30 or pair 0 of seed 33 turns that seed into a miss, and leaving out pair 2 of seed 32 turns it into a pass. Over every way of leaving out one pair per seed, the count runs from 2 to 5 of 5 and is at least 4 in 70% of them. Within each cell D seed, the band-6 per-pair mean is only 0.2 to 1.8 standard errors from zero. The evidence is that it is positive in all 5 seeds (one-sided sign test 1/32), not the strength of any one seed. This is the second confirmation tried for this question: the first (F-020, θ = 0.5, single checkpoints) failed, then the measure changed and the bar dropped to 0.10. A rough model where band 6 has no effect on average but keeps its observed pair-to-pair spread passes this rule about 6% of the time (sceptic report, 31 Dec).

Sceptic line: `Sceptic: passed with changed wording, 31 Dec 2026 (docs/research/sceptic-F-019-F-022.md). Order, rule, denominator, centres, reproduction and every number checked; added the section 8 single-pair statement, the second-attempt context and the low-bar estimate.`

### Plan section 9

No wording change needed for the numbers (they reproduce). If F-022's Limits change as above, section 9 could add one sentence: "One checkpoint pair decides three of the five seeds (sceptic report, 31 Dec)."

## 5. Before anything is published

These numbers have no committed script yet: F-019's blob shares and W of non-copies, F-020's rule count, the pooled counts in F-021 and F-022, and the leave-one-pair-out and rough-null figures above. Add a reader under `scripts/` that prints them from the five CSVs before any of them appears on the site or in the preprint. The scratch scripts can serve as a starting point.
