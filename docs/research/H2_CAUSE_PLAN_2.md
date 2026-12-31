# H2 cause plan, revised: the same question, read on five-checkpoint averages

Research track, 31 December 2026. **Status: approved 31 December 2026, binding (owner: "Approve, run step 1"; D-047).** Before step 1 only the timing pass in section 2 and the no-swap reproduction checks were run (`scripts/h2_cause_mean.py --check-only`: all ten member sets of every seed reproduce their stored rows exactly; it draws no swap). The script reports the per-pair spread as r_kj = [W(peak_j) − W(peak_j, band k from min_j)] / (C_peak − C_min), whose mean is R_k.

Owner, 31 December 2026: "Write revised plan".

## 1. Why a revised plan

`H2_CAUSE_PLAN.md` asked which stretch of noise carries the rise in W (the sliced Wasserstein distance to the true distribution) before copying. Cell A pointed to band 6, t from 1 to 3 (F-019, exploratory). Cell B, the confirmation, **failed** (F-020): band 6 removed about a third of the rise there, not half, though in all 8 seeds of the two cells with a positive rise it was the only band that removed any of it.

The confirmation also found a weak point in the method. The grid centres are chosen from C, the mean W over five checkpoints (the centre c and c ± 1,000, c ± 2,000 steps). R, the share of the rise removed, was read on the centre checkpoint alone. A single checkpoint's W wobbles by about as much as the rise: in cell B two seeds had a *negative* single-checkpoint rise although their five-checkpoint rise is positive, so their R values (2.32 and 1.40) meant nothing.

The old plan is closed as it stands; its result is not changed. This plan asks the same question with the weak point fixed, looks again at cells A and B with the fixed measure (exploratory, since both are now seen), and confirms on a cell never used for this question.

## 2. What has been seen already

Timing only (scratch script, saves nothing): cell D, seed 31, peak centre 27,172. The network-only set reproduces the stored W and copy share exactly; one set takes **about 8 seconds** at d = 32 and the job peaks at **about 0.5 GB**. One swapped set (band 6 from checkpoint 18,126) was drawn for timing and its W was **not printed or read**. No other cell D swap exists.

## 3. Design

Everything not listed here is as in `H2_CAUSE_PLAN.md` section 3: same seven bands (edges 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3), same sampler, stored starts, reference set and directions, the same exact-reproduction check (the script stops if a no-swap set differs from its stored row), and the min and peak centres chosen by the frozen reader's own code (`h2_confirm_read.py`, used as a library, not changed). The fall checkpoint is dropped: it decided nothing.

**Members.** Each centre c has five member checkpoints, at offsets −2,000, −1,000, 0, +1,000, +2,000 steps. Member j of the peak is paired with member j of the min (same offset).

**Swap.** For each band k and each member pair j: draw the peak member's samples with its stored start, using the *min member's* network in band k and the peak member's network everywhere else (the "earlier-network swap" of the old plan). 7 bands × 5 pairs = 35 sets per seed.

**The number that matters.**

R_k = Σ_j [ W(peak_j) − W(peak_j, band k from min_j) ] / Σ_j [ W(peak_j) − W(min_j) ]

where W(peak_j) and W(min_j) are the stored values, which the no-swap check reproduces exactly. The bottom line is five times C_peak − C_min, **the very rise the frozen rule measured**, so it is positive whenever the rule found a rise and cannot flip sign from one checkpoint's wobble. Because each swapped set uses the same start as its stored set, the top line compares like with like.

**Reproduction check.** All ten member sets (five min, five peak) are drawn without a swap and must equal their stored W and copy share exactly; 10 sets per seed.

**Reported, deciding nothing.** The spread of the five per-pair values of R_k (how much one checkpoint pair can move it); the exact true score in band 6 at the five peak members (5 sets per seed); the share of samples on the + blob and W of the samples that are not copies, for every set.

## 4. Order

- **Step 1, exploratory: cells A and B** (d = 16, n = 192 and d = 24, n = 160, seeds 20 to 24). Both are seen for this question, so this is a look, not a test. It answers whether the A-versus-B gap (about 0.6 against about 0.3) was the single-checkpoint wobble or real. Recorded as one exploratory finding.
- **Step 2, fix the prediction.** From step 1 alone, write section 6 below: the named band (or two neighbouring bands) and a threshold θ for its R. θ is the smaller of the two cells' median R for the named band, halved and rounded down to the nearest 0.05, so the prediction is set below what both seen cells gave. If step 1 shows no band with R_k > 0 in at least 8 of the 10 seeds, section 6 says "no single band" and step 3 checks that instead (no band reaches θ = 0.25 in 4 of 5 seeds). Commit and push **before** any cell D swap is drawn.
- **Step 3, confirmation: cell D** (d = 32, n = 128, width 128, SGD, seeds 30 to 34; F-015). Never used for this question; only the timing pass of section 2 touched it. Read once by the rule below.

**Rule for confirmation (fixed now; band and θ filled in at step 2).** The prediction holds if, in at least 4 of 5 cell D seeds, (a) the named band's R ≥ θ and (b) no band outside the named one(s) has a larger R. All five seeds are counted, including seed 30, whose rise the frozen rule did not pass (F-015); its R is computed on its own positive rise like the others.

## 5. Cost and laptop

| Step | Sets | Time at about 7 to 8 s a set |
|---|---|---|
| 1, cells A and B | 10 seeds × 50 = 500 | **about 60 to 65 minutes** |
| 3, cell D | 5 seeds × 50 = 250 | **about 33 to 35 minutes** |

Memory about 0.5 GB. One job at a time, nice 10, paused for heat and for the owner's scenelog jobs, as before. Both steps are over 30 minutes of steady load, so **each is asked for separately**; the laptop gets warm and slow while one runs. Step 1 can run as two halves (A, then B) of about 30 minutes each if that suits the laptop better. The script prints its own estimate before it starts and never overwrites a result.

## 6. The prediction for cell D

Written 31 December 2026 from step 1 alone (F-021, exploratory), before any cell D swap was drawn (only the reproduction checks, which draw no swap, and the one unread timing swap of section 2 touched cell D). **Named band: band 6, t from 1 to 3.** In step 1 it had R > 0 in 10 of 10 seeds and was the largest band in 10 of 10; its median R was 0.57 in cell A and 0.27 in cell B. **θ = 0.10** (the smaller median, 0.27, halved is 0.135, rounded down to the nearest 0.05).

**Prediction for cell D** (d = 32, n = 128, seeds 30 to 34), read once by the rule in section 4: in at least 4 of 5 seeds, (a) band 6's R ≥ 0.10 and (b) no other band's R is larger than band 6's. Reported, not deciding: the true-score swap in band 6, the per-pair spread, the blob shares and W of the samples that are not copies. The command: `uv run python scripts/h2_cause_mean.py configs/h2_wide_d32_n128_s33_more.yaml --seeds 30 31 32 33 34 --out results/tables/h2/cause_mean_d32_n128`; the script is unchanged since bb6cbea.

## 7. What this would and would not show

- **Would:** whether one stretch of noise carries most of the rise, read on the same five-checkpoint averages that define the rise, and confirmed on a third cell with a different d and n.
- **Would not:** *why* the network is wrong in that stretch at that time; that is the next question (stored score errors by noise level, no training, separate plan). One data family, SGD only, width 128.
- **Limits that stay:** a swap changes the sampler's path, so a band can matter partly through its effect on the bands after it. Step 1 re-reads seen cells, so it can explain F-019 and F-020 but cannot rescue F-020's failed prediction, which stands.

## 8. What would change this plan

- A no-swap member set does not reproduce its stored row: stop and report; nothing is read.
- A seed's per-pair R values for the named band spread so widely that a single pair's sign decides the seed: report it in the finding; the rule is not changed.
- The owner asks for a different cell, band split or threshold before step 1: change this file first.

## 9. Result

31 December 2026. Step 1 (cells A and B, exploratory, F-021) named band 6 with θ = 0.10. Step 3 (cell D, confirmation, F-022), read once by the rule: **the prediction holds, 4 of 5 seeds** (R6 0.43, 0.67, 0.04, 0.32, 0.67; seed 32 misses). Recorded as it stands. The next question, why the network is wrong at high noise during the rise, needs its own plan.

Added after the sceptic pass (31 Dec 2026, `docs/research/sceptic-F-019-F-022.md`): the verdict and every number stand. One checkpoint pair decides three of the five seeds, as section 8 asked to be reported; F-022 now says so. Record only: section 2 names the cell D timing swap as "seed 31, peak centre 27,172", but 27,172 is the peak centre of seeds 30 and 34 (seed 31's is 49,530); that swap was never read, so nothing changes.
