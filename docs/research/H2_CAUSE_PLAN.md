# H2 cause plan: which noise levels make quality worse before copying

Research track, 30 December 2026. **Status: approved 30 December 2026, binding (owner: "Approve and run"; D-046).** Before step 1 only the timing pass in section 2 and the no-swap reproduction check (all 15 chosen checkpoints of cell A reproduce their stored W and copy share exactly) were run.

## 1. The question and why it matters

H2 showed two things on fresh seeds with rules fixed in advance (F-004, F-005, F-015, F-018): quality gets worse and then recovers, and the recovery is the model landing on its training points. It did not show **why quality gets worse first**. The rise starts while almost no samples are copies (copy share above chance 0.000 to 0.021 where the rise begins in cell A, 0.000 to 0.007 in cell B) and the score has barely moved towards copying (ρ 0.02 to 0.10). P2c was report-only and "fits only in part" (F-004, F-005). The spec asked for the cause, found by removing candidate causes one at a time (`PROJECT_SPEC.md` section 3, H2). Only the sampler (F-006) and the width (F-017, F-018) were tried.

Owner, 30 December 2026: "I don't think so we have achieved the gap that we actually aimed for" and then "Write the plan".

The sampler builds a sample by following the score from high noise (t = 3) down to almost none (t = 0.0001). Each stretch of noise does a different job: high noise decides which blob a sample goes to, low noise sets its fine position. If the worsening comes from one stretch, swapping the network's answer there for a better one should remove it. That tells us **where in the noise the damage is done**, which is the first half of "why".

Two candidate pictures say different things:
- **High-noise picture (research's candidate, not from a paper):** the network gets the coarse structure wrong for a while (for example the share of samples in each blob), which shows up in the sliced Wasserstein distance W. Nothing in our data has tested this.
- **Low-noise picture (published):** each sample is pulled part of the way towards a training sample before any counts as a copy. Noor et al. (arXiv 2612.30415, section V.2, read in part; `LITERATURE_WATCH.md`, `RELATED_WORK.md` B14) use this "partial pull" model to reproduce their loss of fidelity before memorisation. In our setting it would put the damage at low noise, where a sample's fine position is set.

This plan is built to tell those two apart. It does not decide in advance which is right.

## 2. What has been seen already

To time the method, one swapped sample set was drawn (scratch script, saves nothing): cell A, seed 20, checkpoint 66,872 (its peak centre). With the network everywhere, the script gives W 0.2832 and copy share 0.3075, which equals the stored row exactly. With the exact true score in place of the network for t from 0.3 to 3, W was 0.2271 and copy share 0.198. This is one seed, one checkpoint and one band. It is stated here because it has been seen, and it decides nothing. About 7 seconds and 0.4 GB per sample set of 10,000.

## 3. Design

No training. Everything uses stored checkpoints and the harness's own sampler, starts, reference set and directions, so that with nothing swapped each sample set reproduces the stored W and copy share exactly. The script checks this for every checkpoint it uses and stops if it does not hold.

**Noise bands.** The sampler's range is cut into 7 bands by the edges 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1 and 3 (fixed now, before any reading).

**Checkpoints, per seed.** Taken from the frozen reader's own grid centres (`h2_confirm_read.py`, used as a library, not changed):
- *min*: the centre of the earlier minimum, before the rise;
- *peak*: the centre of the peak;
- *fall*: the first centre after the peak where copy share reaches 0.5.

**Swaps, at each checkpoint.**
1. *Network only*, drawn three times with three start sets (the stored one and two new ones), to measure how much W moves by sampling alone.
2. *True-score swap*: the exact true score in one band, the network everywhere else. One set per band.
3. *Earlier-network swap* (peak and fall only): in one band, the network from the same seed's *min* checkpoint; the later network everywhere else. One set per band. This asks directly which band's change since the minimum made quality worse, without handing the sampler the true answer.

**Measures for each set.** W (as stored); copy share; W of the samples that are not copies (to separate the worsening from copying itself); the share of samples in each blob, from the sign of the mean coordinate (a direct check of the high-noise picture); mean distance to the nearest training point.

**The number that matters.** For band k at the peak, the share of the rise removed:
R_k = (W_peak − W_peak with band k swapped) / (W_peak − W_min),
with W_peak and W_min the network-only values at those checkpoints. R_k near 1 means swapping that band alone undoes the rise; near 0 means that band does not matter.

## 4. Order: look on cell A, then confirm on cell B

- **Step 1, exploratory: cell A** (d = 16, n = 192, seeds 20 to 24). Run everything in section 3 and record it as an exploratory finding. Its seeds were used for H2, but never for this question; only the one number in section 2 has been seen.
- **Step 2, fix the prediction.** From step 1 alone, write down which band (or two neighbouring bands) is predicted to carry the rise. Write it into this file as section 6, then commit and push **before** any cell B swap is drawn.
- **Step 3, confirmation: cell B** (d = 24, n = 160, seeds 20 to 24), read once by the rule fixed in step 2.

**Rule for confirmation (fixed now; the band is filled in at step 2).** The prediction holds if, in at least 4 of 5 cell B seeds, (a) the earlier-network swap of the named band removes at least half the rise (R ≥ 0.5) and (b) no band outside the named one(s) removes more than the named band does. The true-score swaps and the blob shares are reported but do not decide. If cell A shows no band with R ≥ 0.5 in 4 of 5 seeds, step 2 writes "no single band" and the plan reports that the rise is spread across noise levels; cell B is then run to check that too, by the same rule turned round (no band reaches R ≥ 0.5 in 4 of 5 seeds).

## 5. Cost and laptop

Per cell: 5 seeds × about 44 sample sets ≈ 220 sets. At about 7 seconds each at d = 16, cell A takes **about 25 to 30 minutes** of steady processor load. Cell B at d = 24 is likely a little slower. Memory about 0.4 GB. One job at a time, nice 10, held for heat and for the owner's scenelog jobs, as before. Each step is asked for separately. Each step's script prints its own estimate before it starts.

## 6. The prediction for cell B

Written 30 December 2026 from cell A only (F-019, exploratory), before any cell B swap was drawn. **Named band: band 6, t from 1 to 3** (the highest-noise band). In cell A the earlier-network swap there removed R = 0.78, 0.64, 0.63, 0.52 and 0.47 of the rise (4 of 5 at least 0.5), and in every seed it removed more than any other band.

**Prediction for cell B** (d = 24, n = 160, seeds 20 to 24), read once by the rule in section 4: in at least 4 of 5 seeds, (a) the earlier-network swap of band 6 removes at least half the rise (R ≥ 0.5), and (b) no other band's earlier-network swap removes more than band 6's. Reported, not deciding: the true-score swaps, the blob shares, W of the samples that are not copies. The cell B command: `uv run python scripts/h2_cause_swap.py configs/h2_conf_d24_n160.yaml --seeds 20 21 22 23 24 --out results/tables/h2/cause_d24_n160`; the script is unchanged since step 1.

## 7. What this would and would not show

- **Would:** which stretch of noise carries the worsening in this setting, on fresh-for-this-question seeds with a rule fixed in advance; whether that stretch is coarse (which blob) or fine (where within the blob); whether the worsening is separate from copying.
- **Would not:** *why* the network is wrong in that stretch at that time. That is the second half of the cause. If a band is found, the stored score errors at that band (`score_errors` tables, no training) are the next place to look, in a separate plan.
- **Limits that stay:** one data family, SGD only, two cells. The swaps change the sampler's path, so a band can matter partly through its effect on later bands. The earlier-network swap reduces this, but does not remove it.

## 8. What would change this plan

- No-swap sample sets fail to reproduce the stored rows: stop and report; nothing is read.
- Sampling alone moves W by about as much as the rise: R cannot be read, so report that and stop.
- The owner asks for a different split of bands or cells before step 1: change this file first.

## 9. Result

30 December 2026. Cell A (step 1, exploratory, F-019) named band 6. Cell B (step 3, confirmation, F-020): **the prediction does not hold** (part (a) in 2 of 5 seeds, and those two have a negative single-checkpoint rise). Recorded as it stands. The plan's weak point, found by the confirmation: R is read on single checkpoints while the centres are chosen from five-checkpoint means. Any new test fixes that in a new plan, on data not yet used for this question; cell B is now seen.
