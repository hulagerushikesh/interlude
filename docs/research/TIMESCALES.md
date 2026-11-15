# Generalisation time and memorisation time: operational definitions

Status: **in force**. Proposed and agreed by the owner on 15 November 2026, recorded as decision D-014. Fixed before any R2 run, so the definitions cannot be tuned to the data.

## Why this is needed

Reproduction R2 and Gate G1 ask whether the memorisation time grows with n while the generalisation time does not (spec sections 5 and 6). The `timescales` results table (spec section 11) stores one generalisation step and one memorisation step per run, plus the method. That needs a rule that turns the measurements at each checkpoint into two numbers, written down before the data exist.

## What the source paper does (cited)

Bonnaire et al. (arXiv 2505.17638 v2), read 15 Nov in the HTML version:

- τ_gen is described as the time at which the FID "quickly decreases to reach a minimum value" (section 2, Fig. 2), and for the mixture as the time at which "the KL divergence decreases to near zero" (appendix B.2).
- τ_mem is the time after which the copy fraction f_mem, zero until then, increases (section 2); for the mixture, the time at which KL and f_mem "begin to rise" (appendix B.2).
- Fig. 2 and Fig. 3 read the scalings from curves collapsing when time is rescaled (τ/n ≈ 300 for f_mem; W·τ ≈ 3×10⁶ for the FID).
- No numeric threshold on FID, KL or f_mem is given in the parts read. The copy fraction comes with 95% bootstrap intervals (section 2, appendix A.1).
- The KL estimate (eqs. 26 to 28) "assumes that the model learns an accurate representation of the score function", so it is least trustworthy exactly when the model memorises.

So the paper reads both times by eye. The definitions below make that reading mechanical.

## Proposed definitions

Notation: checkpoints are saved at training steps τ_1 < τ_2 < … < τ_K, spaced evenly in log τ (spec section 4.3). At each checkpoint the sampler draws M samples with fixed settings.

**Memorisation time τ_mem.**

1. At each checkpoint, measure the copy share c(τ) of the M samples (Bonnaire et al. eq. 6, k = 1/3).
2. Measure the chance baseline b once per training set: the copy share of M fresh draws from the true distribution tested against the same training set (decision D-013).
3. τ_mem is the first checkpoint at which the lower end of the 95% interval for c(τ) lies above the upper end of the 95% interval for b, and this still holds at the next two checkpoints. Intervals are Wilson score intervals for a proportion, which behave sensibly near 0, where these shares start.
4. Record it as the bracket (previous checkpoint, this checkpoint]; the log spacing sets the resolution.
5. If the rule is never met, record τ_mem as "later than τ_K". That is a lower bound, not a missing value.
6. Used only at d = 8 or above (D-013), where b is near zero.

**Generalisation time τ_gen.**

1. At each checkpoint, measure the sliced Wasserstein distance W(τ) between the M samples and M fresh draws from the true distribution (spec section 4.4).
2. Measure the floor: the same distance between two independent sets of M fresh draws, repeated 20 times with separate random streams. Call the largest of the 20 values F. A model that samples the true distribution exactly would land below F about 19 times in 20.
3. τ_gen is the first checkpoint at which W(τ) ≤ F, and this still holds at the next two checkpoints.
4. Bracket and "later than τ_K" as for τ_mem.

**Reported alongside, not used for Gate G1.** The step of the smallest W(τ); the first step at which W(τ) falls within 10% of the way from its smallest value to W(τ_1); the step at which test loss first rises while training loss keeps falling; and, for mixtures, a KL estimate (eq. 28 when agreed; replaced on 15 Nov by the ODE sampler's exact density, D-018, because of the caveat above). These are there to show whether the main reading depends on the choice of rule.

## Choices made, and why

- **Sliced Wasserstein, not KL, for τ_gen.** It needs no assumption that the learned score is accurate, and it is already in the spec's measurement list. KL stays as a secondary column so R2 can still be set beside the paper's Fig. 9.
- **A measured floor and baseline, not fixed numbers.** Both depend on M, d and the training set, and the same reasoning was accepted for copies in D-013.
- **"And the next two checkpoints".** One noisy checkpoint should not set a time. Two is a guess at the smallest guard that does this. It costs resolution only at the end of a run.
- **Bracket instead of interpolation.** Interpolating between log-spaced checkpoints would add precision that was never measured.
- **Fixed in advance.** If a rule turns out unusable (for example W(τ) never reaches F for any n), the change is recorded as a new decision with the reason, and every run is re-read with the new rule. No run is read with two rules and the nicer one kept.

## Open, for later

- M, K and the floor's 20 repeats are sizes. They belong in the R2 config, after the build track's training experiment exists and its per-checkpoint cost is measured.
- Whether W(τ) reaches F at all for the network sizes this laptop can train is unknown. If it never does, the secondary readings decide the next step, and that is a finding to report, not a reason to loosen the rule quietly.
