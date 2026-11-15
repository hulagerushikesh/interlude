# Reproduction R2: design proposal

Status: **proposed**, 15 November 2026, research track. Not agreed. Updated the same day: the network now matches the source (R-004, D-015), the training experiment exists (D-016), and the measurements are defined (D-018). Nothing can run until the build track implements D-018.

R2 (spec section 5): on a Gaussian mixture, the generalisation time does not depend on n while the memorisation time grows roughly in proportion to n. Gate G1 is passed if this reproduces in kind (spec section 6), read with the rules of D-014.

## What the source fixes (cited)

From Bonnaire et al. (arXiv 2505.17638 v2) appendix B, and confirmed independently by Verma et al. (B13), who used the same settings:

- Data: two equal unit-variance blobs at ±(1, …, 1) in d = 8 (eq. 23).
- Network: three residual blocks, width W = 128, 102,024 parameters (B.1, Fig. 8). Ours now matches the parameter count (D-015); three details not fixed by the record are still to be checked against Fig. 8.
- Optimiser: full-batch SGD, learning rate 6×10⁻³, momentum 0.95, up to 4 million steps.
- Training-time draw: the 1,000-step linear DDPM schedule (D-013; used explicitly by Verma et al.).
- n: 256 to 4096 in Fig. 9 (128 to 4096 in the text).
- Quality: KL from 10,000 samples (eqs. 26 to 28); copies by eq. 6 with k = 1/3.

## What the source does not give

Read 15 Nov (appendices A and B; `RELATED_WORK.md` B1):

- The step at which KL is lowest or at which copying starts, for any n. The numbers exist only in the image of Fig. 9, which was not examined. So the step budget each n needs is unknown.
- Seeds, the number of samples used for the copy share, and how often the mixture runs were evaluated. For faces they generated 10,000 samples at 40 milestones (A.1); the mixture is not stated.
- Their sampler is stochastic (1,000 Euler–Maruyama steps, appendix B); ours is the probability-flow ODE (spec 4.4). A known difference, to be stated in the R2 note.

## What the cost forces

Measured speeds (D-011, single precision, training only): 0.31 hours per million steps at n = 128, 1.08 at n = 1024, 4.01 at n = 4096. If the memorisation time grows like n, the steps needed grow like n, and the cost per step also grows with n, so the cost of a run grows roughly like n². The source's full 4 million steps would take about 1.2 hours at n = 128 and 16 hours at n = 4096, per seed, before sampling costs. Every run longer than 30 minutes needs the owner's approval (D-012); longer than 2 hours, approval under the hard rules.

## Proposed plan

**Stage 1, pilot (exploratory, one seed).** n = 128 and n = 256, run until the copy share passes the D-014 rule or 4 million steps, whichever comes first. Checkpoints at 40 log-spaced steps, as in A.1. At each: 10,000 ODE samples (D-018), copy share against the D-013 baseline, sliced Wasserstein distance against the D-014 floor. Purpose: find where the two times fall in steps, and measure the real cost per checkpoint. Expected cost: about 1.2 hours and 2 hours of training at most, plus sampling; each run asked for separately before it starts.

Configs written 15 Nov: `configs/r2_pilot_n128.yaml` and `configs/r2_pilot_n256.yaml`, seed 0. Checkpoints at 40 steps log-spaced from 1,000 to 4,000,000. Both use the authors' network and equal-blob training sets (D-020). Re-estimated after D-020: **about 2.2 hours for n = 128** and **about 2.9 hours for n = 256** (training about 1.6 to 2 hours depending on how warm the laptop is, KL about 21 minutes, other measurements about 6 minutes). Both are over the 2-hour hard rule, so each needs the owner's explicit approval. The code cannot stop early when the D-014 rules are met, so each run goes to its last checkpoint. Order: n = 128 first. Its result decides the length of the n = 256 run: if copying starts well before 4 million steps at n = 128, the n = 256 run is cut to about six times that step (three times the step expected at n = 256 if it doubles with n), which brings it under 2 hours. Otherwise the n = 256 run as written needs approval beyond the 2-hour hard rule.

Status 15 Nov, evening: R-006 is built (D-020), all tests pass, and nothing in the build track blocks the pilot. It waits only on the owner approving the n = 128 run.

**Stage 2, the reproduction (exploratory).** From the pilot's memorisation step at n = 128, set each n's budget to 3 times its expected memorisation step if it grows like n, capped by what the owner approves. Values of n: 128, 256, 512, then 1024 only if the budget allows. Five seeds each (spec 4.3). Gate G1 asks whether the memorisation step grows with n while the generalisation step does not; four values of n over a factor of 8 are the least that can show a slope.

**If the pilot's memorisation step at n = 128 is beyond 4 million steps,** stop and bring the options to the owner: Adam (the source reports "the same picture with fewer steps" for faces, A.3; not stated for the mixture), a smaller width (τ_mem ∝ n/W, B.2, so a narrower network memorises later, not sooner, and does not help), or a free GPU notebook.

## Decisions this needs from the owner, later

All of these come as one question once the build track's training experiment exists and the pilot's cost can be estimated properly:
1. Approve the two pilot runs (time stated then).
2. Agree the stage 2 grid after the pilot.

## Open

- Whether the learning rate must be varied in R2. Wu et al. (D3) show it changes which noise levels copy; that matters for H3, not for R2's two times, so R2 keeps the source's learning rate.
- The George, Veiga, Macris crossover (`RELATED_WORK.md` D2) puts memorisation at p > n for the trained minimum. With p ≈ 10⁵ and n ≤ 4096 every R2 run is in that regime, as in the source.
