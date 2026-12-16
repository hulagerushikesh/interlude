# Plan: hypothesis H1, what the network has learned inside the window

Research track. Drafted 27 November 2026. **Status: order approved 27 November 2026** (owner: "Pass G1, approve", D-026, which also passed Gate G1). Readings done and folded in the same day (section 2). The pilot needs its own approval. Nothing has run except one timing check (section 6).

Labels as in `ANALYSIS_PLAN.md`: *(measured)* read by a script from stored runs; *(derived)* worked out here; *(cited)* from a paper with the section given; *(decided)* a choice made in this plan.

---

## 1. The question in plain words

R2 and C1 showed a window in training: good samples arrive early (about 1,000 steps), and copying of the training set starts much later, later the more data there is (F-002). H1 asks what the network's score is *inside* that window. The guess (`HYPOTHESES.md`, H1, wording accepted at Gate G0): it looks like the training set smoothed by one knob, and the knob sits still at a level set by n and d until copying begins, then moves.

Terms used below:
- **Score**: the arrow at each noisy point that points towards more likely data. The network learns it. We know two exact ones by formula: the **true score** (of the two-blob distribution) and the **copying score** (of the training set alone, which reproduces training points).
- **Family**: a formula score with one knob. At one end of the knob it is the copying score; turning it smooths the training set.
- **Unexplained share**: of the network's difference from the true score, the part a family's best fit cannot account for. 0 means the family describes the network exactly; 1 means it explains nothing.
- **Informative band**: the noise levels where the true and copying scores differ enough for the comparison to mean something. At very high noise they agree; at very low noise every score points at the nearest data and nothing separates the families.

## 2. What is compared *(cited, `HYPOTHESES.md` H1; families from `RELATED_WORK.md` part A and B6, B7)*

At each checkpoint, noise level and evaluation set, fit one knob per family to the network's score by least squares on the scaled error already used in `score_errors` (s_t² |difference|² / d):
1. **Blur of the training set**, width h (B7 eq. 8; the spec's family). Formula and test already exist (`score_smoothed`).
2. **Smoothing of the copying score itself**, width h (A2 section 3).
3. **Tempered weights**, temperature T (A3 section 3).
4. **Fitted mixture with K components** (B6 section 4.4 and appendix A.5, read 27 Nov): k-means on the training set with a fixed seed, each cluster's own mean and full covariance, weights in proportion to cluster size; its score is the true-score formula applied to that mixture (B6 eqs. 7 and 8). K is a whole number, so its "fit" is the best of K = 1, 2, 4, 8, … up to n. K = 1 is one Gaussian with the training set's mean and covariance; K = 2 is close to our true distribution, which has two blobs *(derived)*.
- **Baseline**: λ × copying + (1 − λ) × true, with λ fitted. Its best λ is the existing ρ, so it needs no new code *(derived: the least-squares λ is the ratio of sums that defines ρ)*.

The three evaluation sets are the ones every run already fixed (D-018): noised training points, noised fresh points, points along sampling paths.

**Reported beside, not deciding:** B6's own measure, the squared distance between network and family divided by the squared size of the network's score (B6 eq. 28), so our numbers can be set next to theirs; and the blur width that minimises KL to the truth by Biroli and Mézard's formula (eqs. 43 to 47), worked out here for each n and d = 8 and checked numerically before use, as a reference line for family 1's fitted width.

**What the readings of 27 Nov changed** (`RELATED_WORK.md`, "Read for H1, 27 November"):
- B4 gives a rival to H1(b). In its lazy kernel setting the learned score passes through a covariance-smoothing stage, then a pure-noise stage, then copying, and its one knob (a ridge strength) shrinks steadily as training goes on (B4 section 5, appendix A). H1(b) says the knob sits still in the window. So P1b is read two-sided: "flat in the window" supports H1(b); "falling steadily with training time" supports B4's picture. Both are reported; neither is averaged away. B4 assumes n about the same as d, far from our n of 32 to 256 times d, so it is a guide, not a prediction for our runs.
- B6 saw networks move from one Gaussian to mixtures with a few components and then towards copying (B6 section 5, Fig. 12, image models). Family 4 is the direct test of that order here, with a known true score.
- Biroli and Mézard: for a single Gaussian in high dimension, the best blur width is already in the regime where a few nearest training points dominate (their Proposition 13). Their results are for d going to infinity and pure, not mixed, densities, so at d = 8 they are only a guide.
- Shen, Hsieh and He cover data on a lower-dimensional surface only (their section 2), so nothing in it applies to two full-dimensional blobs. No change.

## 3. Readings and code that must come first *(decided)*

- **Reading.** Done 27 Nov: the four readings `RELATED_WORK.md` part F asked for before H1 (B4 sections 4 and 5; B6 sections 4.4 and 5; Biroli and Mézard section 3 onward; Shen, Hsieh, He main text). What they changed is in section 2. The families stay as they were; P1b becomes two-sided.
- **Formulas.** Families 2, 3 and 4 do not exist in code yet, and the papers state them in the VE form while our runs use VP. Each needs its VP form written down (derived here) and a test against automatic differentiation or an independent calculation before any use (CLAUDE.md, mathematics). That is build-track code, so it goes as a request in `REQUESTS.md`. Family 2 may have no closed form in d = 8 and need a numerical average, which could make it the slowest by far (cost unknown until built).
- **Item M1.** The blur family equals the copying score at a higher noise level, rescaled (derived in `G0_RECOMMENDATION.md` M1, cited for VE in Adaloglou et al.). The VP version has not been checked numerically. It gets a test too, because it means family 1's knob can be read as "how much higher a noise level the network acts at".
- **Informative band.** Decided 28 Nov (D-028): per run, the noise levels where the median copying-versus-true gap on noised fresh points is at least a tenth of its largest. At seed 0 that is the 5 lowest-noise levels at every n *(measured)*. Stage 2 keeps the same rule.

## 4. Stage 1: exploratory, on runs already stored *(decided)*

No new training. The R2 runs on disk match H1's own stop condition exactly: d = 8, n = 256, 512, 1,024, 2,048, five seeds (0 to 4). Each has a grouped run (55 to 85 checkpoints to 300,000 steps) and an early run (30 checkpoints, every 200 steps to 6,000), so the window from about 1,000 steps to copying is covered *(measured: file counts)*. Their τ_gen and τ_mem readings already exist (`R2_DESIGN.md`).

Steps:
1. **Pilot, seed 0, family 1 and the baseline only.** About an hour (section 6). It shows whether the fit pins h down at all, and how the unexplained share looks, before any more code is written.
2. **All five seeds, all four families,** once the new formulas pass their tests.
3. Read P1a, P1b, P1c (`HYPOTHESES.md`) by a script in `scripts/`, per seed, every seed reported.

Everything in stage 1 is exploratory. It may shape the predictions and the band; it cannot confirm them.

## 5. Stage 2: confirmation *(outline only; its rules get their own binding plan, like `ANALYSIS_PLAN.md`)*

A pass in stage 1 is checked on data the rules were not fitted to, as spec section 4.5 asks. Two options, to be chosen when stage 1 is read:
- **A. The C1 runs already on disk** (d = 16, n = 192 to 1,536, seeds 10 to 14, about 2,155 checkpoints). New d, new n, new seeds, and no new training. Their stored score errors were never read for H1. Cost: the stage 1 cost scaled to d = 16, roughly two to three nights (to be timed).
- **B. New training runs** at a setting neither R2 nor C1 used, about 10 to 12 hours per seed, five to six nights.

Option A is preferred if nothing in stage 1 depends on knowing those runs.

## 6. Cost and laptop

Timing check, 27 November *(measured on two stored checkpoints, seed 0; exploratory, timing only, no result kept)*: family 1 plus the baseline, three sets, 16 noise levels, takes about 6 seconds per checkpoint at n = 512 and 29 seconds at n = 2,048, with 0.5 to 0.6 GB of memory.

From that *(derived, rough)*:
- Stage 1 step 1, the pilot: about 70 minutes for seed 0's grouped runs at all four n. That is over 30 minutes, so it needs the owner's approval and makes the laptop warm.
- Stage 1 step 2: if each new family costs about the same as family 1, about 4 to 5 hours per seed, so about 20 to 25 hours, two to three nights. Family 2 may cost much more; it is timed before it is asked for.
- One job at a time, the same pause, memory and heat guards as C1. Memory is far under 3 GB.

## 7. Stop conditions *(cited, `HYPOTHESES.md` H1)*

- If, across the three or more n and five seeds, no family beats the baseline on noised fresh points in the informative band, H1 is not supported, and that is reported.
- If a family wins but its knob does not sit still in the window (P1b), part (a) is supported and part (b) is not, and that is reported as such.
- Shapes (circle, sphere, sheet) stay out: isotropic families are expected to fail there for a known reason (A1).

## 8. What this cannot show

- One data family (two blobs), one network, the smooth sampler. A result is about this harness.
- A family that fits well describes the network; it does not show that the network computes that way.
- With five seeds, ranges are coarse.

## 9. Decisions this needs from the owner

1. Gate G1 (Phase 3 cannot start before it).
2. Approval of this plan's order: reading, then the build request for the formulas, then the 70-minute pilot.
3. The informative-band definition, before stage 2. Done 28 Nov (D-028).

## 10. Outcome of stage 1, 16 December 2026

All four families were read on all 20 runs. H1 is not supported in this setting (D-029, F-003), so stage 2 does not run.
