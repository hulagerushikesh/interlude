# Plan: hypothesis H3, which noise levels turn sample-specific first

Research track. Drafted 20 December 2026, after H2 (a) and (b) were confirmed in kind and sceptic-passed (F-004, F-005). Owner: "Sampler check, then H3". **Status: approved 20 December 2026 (owner: "Approve, run step 1"; D-032).** Step 1 trains nothing; steps 2 and 3 need the owner's approval with their cost. **Step 2 (section 4) approved 21 December 2026 (owner: "Approve and run"; D-036): pilots 2a and 2b only.**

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

## 3b. Step 1c: does pure noise explain the rest? *(approved 20 Dec 2026, owner: "Approve and run"; D-034; no training; minutes)*

Why: F-008 found 0.46 to 0.74 of the network's low-noise movement is not towards copying; F-009 ruled out the best Gaussian fit and found the errors against copying and against pure noise both fall in 50 of 50 runs. Two distances are missing to tell whether pure noise is the rest or just overlaps with copying.

What is measured. For each of the 50 runs of step 1 and each of the 16 levels, on the run's own "fresh" points (the same points as every stored row), two reference-to-reference distances in the stored scale c = s_t² / (P d):
- D_tn = c |noise − true|², the true score against pure noise (−x / s_t²);
- D_cn = c |copy − noise|², the copying score against pure noise.

Neither depends on the checkpoint, so it is one number per run and level. How: a research script, `scripts/h3_reference_distances.py`, rebuilding the points and scores with the existing tested functions (training set read from the stored run's `datasets/` file, `score_eval_sets`, `score_true`, `score_copying`, `score_pure_noise`, `scaled_error`). No new formula in `src/`, so no build request. **Self-check before anything is read:** the script also recomputes gap = c |copy − true|² and must match the stored gap at every run and level to 1e-12 relative; if not, it stops and nothing is read.

How it is read (derived here; checked numerically on the stored rows before use). With v = net − true, w = copy − true, u = noise − true:
- c v·w = ρ · gap (stored), c v·u = (err_true + D_tn − err_pn) / 2, c w·u = (gap + D_tn − D_cn) / 2.
- The part of err_true in the plane of w and u is bᵀ G⁻¹ b, with b = (c v·w, c v·u) and G = [[gap, c w·u], [c w·u, D_tn]]. **Off-plane share** = 1 − bᵀ G⁻¹ b / err_true: the share of the network's movement that is neither towards copying nor towards pure noise. The weights G⁻¹ b say how much goes each way.
- Checks on every row: off-plane share between 0 and the F-008 off-line share (adding a direction cannot increase what is left), up to rounding.
- **Overlap**: cos = c w·u / sqrt(gap · D_tn). If |cos| > 0.95 at a level, the two directions cannot be told apart there, and that level is reported as "cannot separate".

Reading rule, fixed now, before the distances exist (exploratory; decides H3 step 1 only). Per group and band level, median over seeds at the last checkpoint:
- **Pure noise explains the rest** if the off-plane share is at most 0.1 and the noise weight is positive at every band level in at least 8 of the 10 groups.
- **Pure noise does not explain it** if the off-plane share is still at least half of the F-008 off-line share at every band level in at least 8 of the 10 groups.
- Anything else: **partly**, reported with the numbers.
The middle and high levels are shown beside it and decide nothing.

Cost: about 50 runs × 16 levels of scores on 1,024 points; under 5 minutes, light load. Saves only a printed table under `results/tables/h3/`. Nothing stored changes.

## 3c. Step 1d: describe the leftover direction *(approved 20 Dec 2026, owner: "Approve and run"; D-035; no training; minutes)*

Why: F-010 leaves 0.40 to 0.67 of the network's low-noise movement off the plane of the copying and pure-noise directions, and F-003 (H1) already found that no one-knob smoothing of the training set describes it. Before naming candidates, describe it: is it the same in every seed, which way does it point, and does it keep its direction during training. Descriptive only; it decides nothing about H3's predictions.

What is computed. The 50 runs of step 1, the 5 band levels, on each run's own "fresh" points, with the network read from stored checkpoints (no training). Per point, v = net − true, w = copy − true, u = noise − true, and the **leftover** r = v − α w − β u, with α and β the least-squares weights over the run's points (the step 1c fit, now from the vectors themselves). Research script `scripts/h3_leftover.py`, from existing tested functions. **Self-check before anything is read:** err_true and err_pure_noise recomputed here equal the stored remeasure rows at the last checkpoint to 1e-12 relative, or the script stops.

Three descriptions, each with its labels fixed now (medians over seeds, per group and band level, last checkpoint unless said):
1. **Shared or seed-specific.** Each seed's network is also evaluated on every other seed's points; the leftover of seed s′ there uses s′'s own training set. Cosine between the two seeds' leftovers over the same points, median over the 10 pairs. At least 0.5: **shared** (a property of the data, network or training rule). At most 0.1: **seed-specific** (each training run errs in its own way). Between: **mixed**. The same cosine for the full departure v is shown beside it for context.
2. **Which way it points.** Share of the leftover's squared size along the blob axis (1, …, 1)/√d, and share along the radial direction from the nearer noised blob centre (x − a_t μ_k). If the leftover had no preferred direction, each share would be about 1/d. Above 3/d: **concentrated** along that direction; otherwise **no preference**. Also the rank correlation over points between the leftover's size and the distance from the point to its nearest noised training point a_t x_i (shown, no label).
3. **Does it keep its direction.** Cosine between the leftover at the last checkpoint and at the stored checkpoint nearest the geometric middle of the run's steps, on the same points. At least 0.5: **steady**; at most 0.1: **wandering**; between: **mixed**.

Cost: about 50 runs × 5 seeds' point sets × 5 levels × 1,024 points of network and exact scores, plus loading 100 checkpoints; under 5 minutes, light load, under 2 GB. Saves only a printed table under `results/tables/h3/`. Nothing stored changes.

## 4. Step 2: what the stored runs cannot answer *(pilots 2a and 2b approved 21 Dec 2026, owner: "Approve and run"; D-036; step 2c not approved)*

Original outline, kept: d = 32 is needed because the stop condition compares the sign of the slope at d = 8 and d = 32, and a second learning rate because Wu et al. show the learning rate can protect the lowest noise levels *(cited, `HYPOTHESES.md` H3)*.

**What step 1 changed.** F-007: inside the band, ρ never passes ½ in any of the 50 stored runs, so no slope can be fitted there. That includes the d = 8, n = 256 runs carried on to about 1 million steps (`h2_more_n256`), about six times past the point where their samples copy, where the largest band ρ is still 0.20 to 0.41 *(measured, `results/tables/h3/step1_read_stored.txt`)*. F-008 to F-011: the network barely leaves the true score there. So the first question for new training is whether the lowest levels can copy at all in this harness, and whether the learning rate is what holds them back. Training d = 32 at the same rate first would most likely give a third unreadable band.

Why the learning rate is the first suspect *(cited, `RELATED_WORK.md` D3, Wu et al. Theorem 1 and Theorem 8)*: a stable SGD minimum cannot be close to the copying score once the learning rate is large compared with the noise variance, informally η ≳ σ². With η = 0.006 and s_t² at the band levels of 0.002 to 0.017, the lowest levels are on the protected side of that rough scale. A quarter of the rate, 0.0015, moves the scale down by a factor of 4 in s_t² *(derived here, as an order of magnitude only: Wu et al.'s theorem is one-dimensional, for a two-layer network with frozen inner weights and plain SGD, and its constant does not carry over)*.

### Step 2a: learning-rate pilot *(about 1.8 hours by the planner, before heat pauses)*

- Config `configs/h3_lr_pilot_d8_n256.yaml`: the stored d = 8, n = 256 setting (`r2_stage2g_n256.yaml`) with one change, learning rate 0.0015 instead of 0.006, momentum and everything else unchanged. Seed 100, exploratory, never part of a confirmation.
- Checkpoints: every 1,000 steps to 15,000, then one at each centre of the stored grid from 20,126 to 2,453,267 (32 in all). Planner: about 110 minutes *(measured, `interlude plan`)*; past runs took 30 to 60% longer with heat pauses.
- Read once, by a new script `scripts/h3_read_pilots.py` that reuses the step 1 crossing and band rules unchanged and is checked first by reproducing the stored seed-0 block of `step1_read_stored.txt` exactly.

Reading rules, fixed now, before the run (exploratory; they choose the next step and decide nothing about H3's predictions):
1. **Can the band copy at the smaller rate?** If at least one band level crosses (ρ > ½) by 2,453,267 steps: **yes**. Otherwise: **no**.
2. **Is it the rate, or only time?** A smaller rate also moves more slowly, so the pilot is compared with the stored runs at the same learning rate × steps. The pilot's last checkpoint (0.0015 × 2,453,267 ≈ 3,680) matches stored step 613,000, between the stored checkpoints 546,853 and 738,322. Per band level, the pilot's ρ at its last checkpoint against the range over stored seeds 0 to 4 of the larger ρ at those two stored checkpoints. Above that range at 4 or 5 of the 5 band levels: **the rate matters**. Below the range at 4 or 5: **the smaller rate does worse**. Anything else: **unclear**.

What follows from each, fixed now:
- "Yes" (whatever rule 2 says): the band becomes readable at the smaller rate. Next is step 2c at that rate; its cost comes from the planner and is put to the owner first.
- "No" and "the rate matters": the band is moving towards copying faster per unit of rate × steps but not far enough. One continuation of the same pilot, to about 4 million steps (the stored 1 million matched), is proposed with its own estimate.
- "No" and "unclear" or "does worse": the learning rate is not what keeps the band from copying in this harness. H3 inside the band is reported as not readable here (the stop condition's "no detected structure" does not apply, because nothing was measurable); the "low noise last" order seen just above the band (34 of 34 runs, F-007, exploratory) becomes the reading to take to confirmation in step 3.

### Step 2a, continuation *(approved 21 Dec 2026, owner: "Approve and run"; D-037; about 1 hour by the planner, before heat pauses)*

The pilot read "no" and "the rate matters" (F-012), so by the rule above this is the one continuation.

- Config `configs/h3_lr_more_d8_n256.yaml`: carries the stored pilot run (seed 100) on from step 2,453,267, nothing else changed (`source: continue`, R-009). Two checkpoints: 3,312,224, the next grid centre (round(1,000 × 300^(k/19)) at k = 27), and 3,987,316, where 0.0015 × steps equals 0.006 × 996,829, the last stored centre of the d = 8, n = 256 runs. So the comparison is at the same learning rate × steps exactly, not between two stored checkpoints as in the pilot. Planner: about 61 minutes *(measured, `interlude plan`)*; the pilot took about 30% longer than its estimate with heat pauses.
- Read once, by `scripts/h3_read_lr_more.py`, written now. It first prints the pilot's own block again and requires it to match `results/tables/h3/step2_pilots.txt` exactly; then it joins the pilot and the continuation by step and reads them as one run, with the step 1 band and crossing rules unchanged.

Reading rules, fixed now, before the run (exploratory; they choose the next step and decide nothing about H3's predictions):
1. If at least one band level crosses (ρ > ½) by 3,987,316: **yes**. Otherwise: **no**.
2. Per band level, ρ at 3,987,316 against the range over stored seeds 0 to 4 of ρ at stored step 996,829. Above at 4 or 5 of the 5 band levels: **the rate matters**; below at 4 or 5: **the smaller rate does worse**; otherwise **unclear**.

What follows from each, fixed now:
- "Yes": as for the pilot, step 2c at 0.0015, with its cost put to the owner first.
- "No", whatever rule 2 says: no further continuation. Each further grid step costs more than the last, and a smaller rate again would take longer still, which the laptop cannot carry for sets of five seeds at three n. H3 inside the band is reported as not readable in this harness at either rate, with rule 2's reading said beside it; the "low noise last" order just above the band (F-007) is what goes to step 3 confirmation. Step 2c at d = 32 (length from F-012) stays open as the owner's separate choice.

### Step 2b: length pilot at d = 32 *(about 1.9 hours by the planner, before heat pauses)*

- Config `configs/h3_d32_pilot_n128.yaml`: the stored settings with d = 32 and n = 128, learning rate 0.006, the same 32 checkpoints. Seed 100, exploratory. Its only job, as the H2 pilot did for d = 24 (`H2_CONFIRM_PLAN.md` section 3), is to find how many steps d = 32 needs before the copy share passes 0.9, and how far band ρ gets on the way. Planner: about 115 minutes *(measured)*.
- Reading, fixed now: the first grid centre with copy share at least 0.9 sets the run length of any d = 32 set (the next centre, as in H2). If 0.9 is never reached by 2,453,267, that is reported, and d = 32 at this n is too slow for the laptop without a continuation the owner approves separately.
- It does not depend on step 2a's result, because it uses the stored rate. It runs after 2a, never beside it.

### Step 2c: the sets *(not costed yet; each needs its own approval)*

Five seeds at three n, at d = 8 with the second rate if 2a says "yes", and at d = 32 with the length from 2b. The n are chosen from the pilots and named in a short addendum here before any set starts. A rough scale from past runs only: the five d = 24 runs of H2 cell B were planned at 2.8 to 3.2 hours each, so 15 runs of that size would be about 45 hours before heat pauses, over several nights; the planner gives the real figure.

### Cost and laptop

The two pilots together: about 3.7 hours by the planner, about 5 to 6 hours with heat pauses. One at a time, at nice 10, with the usual heat, memory, battery (pause below 50%) and time guards; the R2 runs at d = 8 peaked at about 1.3 GB (`PROGRESS.md`, 24 Nov). Nothing stored is changed; each pilot writes a new run.

## 5. Step 3: confirmation

If exploration shows a consistent sign, `ANALYSIS_PLAN.md` (or a new `H3_CONFIRM_PLAN.md`) names that sign as the prediction, fixes the reading, and runs new seeds, as for C1 and H2. If not, the stop condition is reported as written.

## 6. Stop condition *(cited, `HYPOTHESES.md` H3, unchanged)*

No consistent order across five seeds and three n: report no detected structure. Consistent but not a power law, or not monotone: report the shape, P3a not supported. Sign differing between n or between d = 8 and d = 32: that is the finding; do not average it away.

## 7. Known weak points

- The checkpoint grid is coarse (each step about 1.35 times the last), so crossing times are brackets, not points.
- At d = 8 the D-028 band picked only the 5 lowest-noise levels at seed 0 *(cited, D-028)*: a slope over 3 to 5 points is fragile.
- One optimiser, one width, one sampler in all stored runs.

## 8. Closed

Closed 30 December 2026 by D-040 (Gate G2): step 3 is not run. H3 is recorded as not testable as planned (on fresh points) in this harness (F-007, F-012, F-013): no level inside the band reaches halfway to copying on fresh points at either learning rate tried; on noised training points the same runs do cross, lower noise later (sceptic pass S4, 30 Dec 2026, read after the fact, decides nothing); the above-band order stays exploratory.
