# H2 cause, placebo swap: is band 6's effect more than the cost of swapping?

Research track, 31 December 2026. **Status: approved 31 December 2026, binding (owner: "Approve and run"; D-048).** Before the run only the no-swap reproduction check was run (`scripts/h2_cause_placebo.py --check-only`, seeds 30 and 33: all ten member sets reproduce their stored rows exactly; it draws no swap). The rule script `scripts/h2_cause_placebo_rule.py` applies section 5 and was written before the run.

Owner, 31 December 2026: "Write placebo plan".

## 1. Why

F-022 (confirmation, sceptic-passed with changed wording) found that putting the pre-rise network into band 6 (t from 1 to 3) at the peak removes part of the rise in W, the sliced Wasserstein distance to the true distribution, in 4 of 5 cell D seeds. The sceptic pass (`docs/research/sceptic-F-019-F-022.md`) raised a problem the plan did not test: **a swap has a cost of its own.** The exact true score put into the middle bands makes W *worse* in 29 of 30 seed-band pairs, though it cannot be a worse score than the network's. So joining one score to another partway along the sampler's path changes W even when nothing about the rise is involved. Band 6's effect could be partly that cost, or simply how much the high-noise output changes from one checkpoint to the next, rather than anything about the rise.

A placebo answers this: do the same swap between two checkpoints **from the same stage**, both at the peak. If the swap itself, or ordinary checkpoint-to-checkpoint change, makes the effect, the placebo shows it too. If the effect is about the rise, the placebo shows little.

## 2. What has been seen already

The cell D earlier-network results (F-022: R6 = 0.43, 0.67, 0.04, 0.32, 0.67 for seeds 30 to 34; every band's R per seed) are seen. No placebo swap has been drawn in any cell.

## 3. Design

Everything not listed here is as in `H2_CAUSE_PLAN_2.md` section 3: same seven bands, sampler, stored starts, reference set and directions, the frozen reader's min and peak centres, and the same exact-reproduction check (the ten member sets of each seed are drawn without a swap first and must equal their stored rows, or nothing is read).

**Placebo swap.** The peak centre has five member checkpoints (offsets −2,000, −1,000, 0, +1,000, +2,000 steps). Peak member j is drawn with its stored start, using **another peak member's** network in band k and its own network everywhere else. The partner is the member 2,000 steps away: j → j + 2 for the first three members, j → j − 2 for the last two (offsets −2,000↔0, −1,000↔+1,000, 0↔+2,000, +1,000↔−1,000, +2,000↔0). Every partner is at the same stage of training as the member it is swapped into, and every swap crosses the same 2,000 steps. 7 bands × 5 members = 35 sets per seed.

**The number that matters.** With the same bottom line as R_k (five times the frozen rule's rise, C_peak − C_min):

P_k = Σ_j [ W(peak_j) − W(peak_j, band k from partner of j) ] / Σ_j [ W(peak_j) − W(min_j) ]

P_k is what a same-stage swap in band k does, measured in shares of the rise. R_k from F-022 is read from the stored cell D table, not drawn again.

**Reported, deciding nothing.** P_k for every band and seed, with the five per-member values (their spread is the noise of a single swap when nothing about the rise changes); R_k − P_k for every band; the + blob share and W of the samples that are not copies, for every set.

## 4. Where and in what order

**Cell D only** (d = 32, n = 128, seeds 30 to 34), the cell of the confirmation. One run, read once by the rule below. Cells A and B are left for later and would need their own ask.

## 5. The prediction, fixed now, before any placebo swap is drawn

**Band 6's effect is more than the cost of swapping** if both hold:

- (a) the median over the five seeds of R6 − P6 is at least **0.10** (the θ of F-022), and
- (b) R6 > P6 in at least **4 of 5** seeds.

All five seeds count, including seed 30 (cell D's P2a miss) and seed 32 (R6 0.04).

**What each outcome would mean, fixed now:**

- **Holds:** F-022 gains "a same-stage placebo swap in band 6 removes less of the rise than the earlier-network swap", and the "why" plan starts from band 6.
- **Fails, with the median P6 at least half the median R6 (0.215 or more):** a large part of band 6's effect is the swap's own cost or ordinary checkpoint-to-checkpoint change at high noise. F-021 and F-022 get that limit in their Claim, and the "why" plan has to start somewhere else.
- **Fails otherwise:** inconclusive; recorded as it stands, nothing is re-run.

Reported, not deciding: if P3 to P5 are also negative, the middle-band negatives in F-021 and F-022 are the swap's own cost, which settles the sceptic's point 4.

## 6. Cost and laptop

5 seeds × 45 sets (10 reproduction + 35 placebo) = 225 sets at about 8 seconds each = **about 30 to 35 minutes**, about 0.5 GB of memory. One job, nice 10, paused for heat and for the owner's other jobs, as before. Over 30 minutes of steady load, so it needs the owner's yes; the laptop gets warm and slow while it runs. The script prints its own estimate first and never overwrites a result.

**Script.** A new `scripts/h2_cause_placebo.py`, built from `h2_cause_mean.py`'s pieces (imported, not changed): the same centre choice, run joining (seed 33's continued run), checkpoint loading and reproduction check; only the partner rule differs. It is written, checked with `--check-only` (draws no swap) and pushed with this plan's approval, before the run. A small rule script applies section 5 to the CSV, written before the run.

## 7. What this would and would not show

- **Would:** whether band 6's effect in cell D is bigger than what a same-stage swap does, so whether it is about the rise at all.
- **Would not:** *why* the network is wrong at high noise. The placebo partner is 2,000 steps away, while the min is 7,046 to 29,404 steps before the peak, so a placebo cannot copy the full distance of the real swap; a network further away could differ more for reasons unrelated to the rise. One cell, one data family, SGD, width 128.

## 8. What would change this plan

- A no-swap member set does not reproduce its stored row: stop and report; nothing is read.
- The owner asks for cells A and B too, or different partners, before the run: change this file first.

## 9. Result

31 December 2026, cell D, read once by the rule (F-023, confirmation): **the prediction fails.** (a) median R6 − P6 = −0.009 (needs 0.10); (b) R6 > P6 in 2 of 5 seeds (needs 4). Median P6 0.214 against median R6 0.434, just under half (0.217), so by section 5 the outcome is "inconclusive", by 0.003. Read plainly: a same-stage swap at high noise removes about half as much of the rise as the earlier-network swap in the median, and more than it in 3 of 5 seeds, so band 6's effect is not shown to be specific to the rise. The sceptic pass found after the run that a band-6 swap hands over most of the W difference between the two networks and that this plan's partner rule does not cancel that part, so P6 is largely one checkpoint-to-checkpoint W difference (`sceptic-F-023.md`). F-021 and F-022 get that limit. Recorded as it stands; nothing is re-run.
