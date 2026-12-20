# Plan: hypothesis H3, which noise levels turn sample-specific first

Research track. Drafted 20 December 2026, after H2 (a) and (b) were confirmed in kind and sceptic-passed (F-004, F-005). Owner: "Sampler check, then H3". **Status: approved 20 December 2026 (owner: "Approve, run step 1"; D-032).** Step 1 trains nothing; steps 2 and 3 need the owner's approval with their cost.

Labels: *(measured)* read by a script or the planner; *(derived)* worked out here; *(cited)* from a paper or project file with the section given; *(decided)* a choice made in this plan.

---

## 1. The question in plain words

A diffusion model removes noise step by step, from very noisy to clean. At each noise level the network has its own job. Copying does not have to start at every noise level at once. H3 (`HYPOTHESES.md`, unchanged here) asks in what order the noise levels start copying during training, and whether that order is a simple rule.

Two published pictures disagree *(cited, `HYPOTHESES.md` H3)*:
- **Picture A, "low noise last":** the least noisy levels start copying last (direction of B2 eq. 18; also B12 and Farghly et al., as inferences).
- **Picture B, "low noise first":** the least noisy levels start copying first (direction inferred from B4 eq. 36).

Terms:
- **Noise level**: one of the 16 times t from 0.001 to 3 at which the network's score is measured; its noise standard deviation is s_t.
- **ρ (rho)**: where the network's score sits between the true score (0) and the copying score (1) at one checkpoint and noise level, on fresh points.
- **Crossing time**: for one noise level, the first checkpoint at which ρ exceeds ½.
- **Informative band**: the noise levels where the true and copying scores differ enough to tell apart; outside it ρ means nothing.

## 2. What is already stored *(measured, `results/tables/score_errors`)*

ρ, the gap and both errors are stored at all 16 noise levels, on fresh points, at every checkpoint of every trained run, with no missing ρ:
- d = 8: R2, n = 256, 512, 1,024, 2,048, seeds 0 to 4 (grouped runs `r2-stage2g-*` plus their early runs `r2-early-*`, 55 to 85 checkpoints plus 30 early).
- d = 16: C1, n = 192, 384, 768, 1,536, seeds 10 to 14 (89 to 124 checkpoints); also H2 cell A, n = 192, seeds 20 to 24.
- d = 24: H2 cell B, n = 160, seeds 20 to 24 (one n only).
- All width 128, SGD with momentum, learning rate 0.006, ODE sampler. None at d = 32.

What has been seen: ρ was read for P2c in H2 (one summary number per checkpoint), but crossing times by noise level have not been read for any run. Everything in step 1 is exploratory all the same, because these runs were not made for H3.

## 3. Step 1: read the stored runs *(no training; minutes)*

- **Band** *(decided)*: the D-028 rule, unchanged: per run, levels whose median gap over checkpoints is at least 0.1 of the run's largest. Reported beside it, deciding nothing: shares 0.05 and 0.2. A run whose band has fewer than 3 levels is reported and left out of slope fits.
- **Crossing time** *(decided)*: per run and band level, the first checkpoint with ρ > ½, given as the bracket (previous checkpoint, this checkpoint]; "not crossed" if never. The fit uses the bracket's geometric middle, and the slope is repeated with both ends to show how much the grid moves it.
- **Slope** *(decided)*: per run, a straight line of log crossing time against log s_t over band levels that crossed (at least 3). Per n, the median over seeds and the seed range.
- **P3b**: crossing time divided by n, per level, compared across n.
- **P3c**: the highest crossed level against the collapse time of C2 eq. 10 for that n and d *(cited, `RELATED_WORK.md` C2: t_C = ½ log(1 + σ² / (n^(2/d) − 1)))*, within a factor of two.
- Also reported: levels that never cross, and how far their ρ got, so "not yet" can be told from "never" (`HYPOTHESES.md` H3, last reading note). The distance to the pure-noise score asked for there is not stored; that needs a build request if step 1 makes it matter.
- New script `scripts/h3_read_stored.py`, written and checked on one run before the rest are read; output saved under `results/tables/h3/`.

## 4. Step 2: what the stored runs cannot answer *(needs approval and timing)*

- **d = 32**: the stop condition compares the sign of the slope at d = 8 and d = 32. Nothing is stored at d = 32. Three n and five seeds need new training; the planner gives the cost once step 1 says which n are informative.
- **A second learning rate**: Wu et al. show the learning rate can protect the lowest noise levels *(cited, `HYPOTHESES.md` H3)*, so exploration should use two. All stored runs use 0.006. One more rate at d = 8 means new training.

Neither starts without the owner's yes and a time estimate.

## 5. Step 3: confirmation

If exploration shows a consistent sign, `ANALYSIS_PLAN.md` (or a new `H3_CONFIRM_PLAN.md`) names that sign as the prediction, fixes the reading, and runs new seeds, as for C1 and H2. If not, the stop condition is reported as written.

## 6. Stop condition *(cited, `HYPOTHESES.md` H3, unchanged)*

No consistent order across five seeds and three n: report no detected structure. Consistent but not a power law, or not monotone: report the shape, P3a not supported. Sign differing between n or between d = 8 and d = 32: that is the finding; do not average it away.

## 7. Known weak points

- The checkpoint grid is coarse (each step about 1.35 times the last), so crossing times are brackets, not points.
- At d = 8 the D-028 band picked only the 5 lowest-noise levels at seed 0 *(cited, D-028)*: a slope over 3 to 5 points is fragile.
- One optimiser, one width, one sampler in all stored runs.
