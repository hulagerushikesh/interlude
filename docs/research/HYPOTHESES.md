# Hypotheses

Format from `docs/TRACKS.md` section 3: statement, prediction, test, stop condition, status. Status is one of: open, supported, not supported, dropped.

Version 0.3, 14 November 2026. Version 0.1 is spec section 3. **The owner accepted version 0.2 at Gate G0 on 14 November 2026 (decision D-005) and the two-sided H3 of version 0.3 later the same day (decision D-008). The statements, predictions, tests and stop conditions below are in force and replace spec section 3.** Reasons and evidence are in `G0_RECOMMENDATION.md`; entry labels such as "B4" refer to `RELATED_WORK.md`.

No hypothesis has been tested. No run has been made.

## Terms

- **Checkpoint**: a saved copy of the network at one training step τ.
- **True score, copying score**: defined in `RELATED_WORK.md`.
- **Window**: training steps between τ_gen (samples first good) and τ_mem (copying begins).
- **Reference family**: a set of formula scores indexed by one number, which runs from the copying score at one end towards something smoother at the other.
- **Informative band**: the noise levels at which the true score and the copying score differ by more than a set amount, measured in units where the two can be compared (see problem M4 in `G0_RECOMMENDATION.md`). Outside this band the two are nearly the same and comparisons mean nothing.
- **Position ρ** (rho): where the network's score sits between the true score and the copying score at one checkpoint and noise level. Take the difference (network − true) and the difference (copying − true); ρ is the component of the first along the second, divided by the length of the second. ρ = 0 is the true score, ρ = 1 the copying score.

---

## H1. In the window, the learned score is described by a one-parameter smoothing of the training set, and the parameter is set by n and d until copying begins

**Spec version.** The learned score is close to the score of the training set blurred by a Gaussian of width h; h shrinks as training goes on; curves for different n collapse against training time divided by n.

**What the reading changed.**
- The Gaussian-blur family and the analogy between its width and training time are already published (B7 eq. 8). The same family is, by a derivation in `G0_RECOMMENDATION.md` (M1), the copying score at a higher noise level.
- Fitting formula scores to checkpoints is published for other families and other data (B6, B5). One theory gives a different answer in a different regime (B4).
- Four other one-parameter families exist (A1, A2, A3, B6). Nobody has compared them.
- Two networks trained on different data agree inside the window (B2), which forces any training-set-based description to be wide there.

**Proposed statement.** For small MLPs on Gaussian mixtures in d ≥ 8, between τ_gen and τ_mem:
(a) one of the candidate one-parameter families describes the network's score in the informative band better than the others and better than a one-parameter straight-line mix of the true and copying scores;
(b) inside the window the fitted parameter stays near a floor that depends on n and d and not on training time;
(c) the parameter leaves that floor at a training time proportional to n.

**Candidate families**, each with one fitted number per checkpoint and noise level:
1. Gaussian blur of the training set, width h (spec section 4.2).
2. Gaussian smoothing of the copying score itself, width h (A2 section 3).
3. Tempered weights, temperature T (A3 section 3).
4. A Gaussian mixture with K components fitted to the training set (B6 section 4.4).
Baseline: λ × copying score + (1 − λ) × true score, with λ fitted.

**Predictions.**
- P1a. Averaged over the informative band and over seeds, the best family leaves a smaller unexplained share of (network − true) than the baseline does.
- P1b. For that family, the fitted parameter between τ_gen and τ_mem changes by less than its spread across seeds, and its level moves with n in the direction the family's own theory gives (for family 2, the cited optimum of order (t/N)^(2/(k+4)), A2 Theorem 3).
- P1c. The step at which the parameter first leaves its floor, divided by n, is the same across n within seed spread.

**Test.** At each checkpoint and noise level, on three sets of evaluation points (noised training points, noised fresh points, points along sampling paths): fit each family's parameter and the baseline's λ; record the unexplained share and how sharply the fit pins the parameter down.

**Stop condition.** If on Gaussian mixtures in d = 8, across at least three values of n and five seeds, no family beats the baseline on noised fresh points in the informative band, H1 is not supported. If a family wins but P1b fails, part (a) is supported and (b) is not, and that is reported as such.

**Scope note.** Shape datasets (circle, sphere, sheet) are excluded from the first test because isotropic families are expected to fail there for a known reason (A1). They return only with a direction-aware family.

**Status.** Not supported in this setting, 16 December 2026 (D-029, F-003; exploratory, no sceptic pass yet). Stage 1 covered d = 8, four n, five seeds, all four families. At n = 512, 1,024 and 2,048 no family beats the baseline on the average P1a names, which meets the stop condition on the reading that three of the four n tried are enough. The fitted mixture does beat it at n = 256, slightly, and that win depends on how the average is taken. Wording accepted at Gate G0, 14 November 2026.

---

## H2. A quality dip before copying exists in a solvable setting, and its recovery is the onset of copying

**Spec version.** The dip exists in a solvable setting and has an identifiable cause, to be found by removing candidate causes one at a time.

**What the reading changed.**
- The dip is confirmed as unexplained by the two closest groups (B3, B8), and a second independent report exists (B9).
- The only matching synthetic study shows no dip (B1 Fig. 9). A null is a live outcome.
- One paper places the peak "at the onset of memorization" (B8 appendix A). One theory describes a stretch where the model produces neither the data distribution nor the training set, followed by collapse onto the training set (B4).

**Proposed statement.** (a) For Gaussian mixtures there are settings of n, width and optimiser in which the distance between generated samples and the true distribution, over training time, has a local maximum between τ_gen and the time copying saturates. (b) The descent after that maximum is the model moving onto its training points, not a return to the true distribution.

**Predictions.**
- P2a (existence). In at least one setting the local maximum exceeds the earlier minimum by more than the spread across five seeds, and appears in at least four of the five.
- P2b (recovery is copying). After the maximum, the distance to the true distribution settles at the value that the n training points themselves have from the true distribution. That value is computable in advance for each n and does not involve the network. At the same time, distance to the training set falls towards zero and the copy share rises.
- P2c (cause of the rise). During the rise, position ρ in the informative band is moving away from 0 while the copy share is still at its baseline: the score has left the true score before samples land on training points.

**Test.** Track over training, with all seeds shown: distance to the true distribution against fresh draws; distance to the training set; copy share with its chance baseline subtracted; ρ by noise level. Draw the precomputed "training set versus truth" floor on every plot.

**Stop condition.** A fixed grid, agreed before the search: d ∈ {8, 32}; four values of n; two widths; SGD with momentum and Adam; ODE and stochastic samplers; five seeds each. If no cell satisfies P2a, report the null with the grid. The spec's four-week limit stays as an upper bound on effort.

**Status.** Supported in kind, 30 December 2026 (D-040). Confirmed on fresh seeds with rules fixed in advance in cells A and B (F-004, F-005), D (F-015) and, for the dip, at width 256 on denser centres (F-018); all sceptic-passed. Cell F on its fixed grid failed P2a (F-017, kept as recorded); Adam was not tested (F-014). Limits as in `G2_DECISION.md` sections 3 and 8. Wording accepted at Gate G0, 14 November 2026.

---

## H3. Inside the informative band, the time at which a noise level turns sample-specific is a monotone power law in the noise level, and its direction decides between two published pictures

**Spec version.** Noise levels do not start copying at the same time; intermediate levels cross first; the order is predictable from the data.

**What the reading changed.**
- "Intermediate noise levels carry memorisation, predictably from the data" is established at the end of training for image models (C1, B7). As a headline it is no longer new.
- Two published formulas predict an order in training time at fixed noise level: τ_mem ∼ P/σ^ν with ν = 1 or 2 depending on the kernel (B2 eq. 18, a scaling argument), and τ_mem of order (n/d)/Δ_t in a random-features model (B1 Theorem 3.2). Neither has been tested against exact scores on data with a known true distribution.
- Above the collapse time the true and copying scores coincide (C2), so "crossing" is undefined there.
- Second reading pass, 14 November: a third model points the other way. In the lazy high-dimensional theory the rate at which bumps around training points are fitted is proportional to δ_n = (h(ρ² τ) − ρ² τ)/n (cited, B4 section 3.2), which is largest at low noise. That lower noise therefore overfits sooner in that model is an inference made here from the cited formula, not a statement read in the paper. The two pictures come from different kernels and different data regimes, and neither covers small feature-learning networks in low dimension.
- Checked 15 November (`RELATED_WORK.md` B4, "Added 15 Nov"). The picture-B direction follows from B4 eq. 36 and its Assumption 4 (all kernel coefficients non-negative), derived here and checked numerically for the paper's example kernel; the paper itself states no order across noise levels. It is about when the bumps fit the training loss, and in that model the score at typical points then moves towards the pure-noise score, not the copying score. A third source points the other way: for frozen noise copies, the small eigenvalue in B12 Theorem 2.1 grows with the noise level if the kernel coefficients do not depend on it (an inference, not checked), which would put lower noise later, as in picture A. Count at this point: two pictures-A sources (B2, B12), one picture-B source (B4), all inferences or scaling arguments for regimes unlike Interlude's. The statement, predictions and stop condition below are unchanged.
- Updated the same day after opening the part F papers (`RELATED_WORK.md` D3): Farghly et al. (Proposition 5.2, a bound for a linear model) add a third "low noise last" source, and Wu et al. show that at a fixed learning rate the optimiser itself protects the lowest noise levels from copying. So the learning rate can change H3's slope; it must be held fixed across n and reported, and exploration should use at least two learning rates.
- Consequence for the test, noted here and not yet a change. If a noise level's score leaves the true score towards something that is neither true nor copying (the pure-noise score in B4), ρ may never pass ½ there. The stop condition already reports "no consistent order"; the analysis plan should also report, per noise level, the distance to the pure-noise score, so that this case can be told apart from "has not started yet".

**Statement.** For noise levels inside the informative band, the training time at which ρ first exceeds one half is a monotone power law in the noise standard deviation and is proportional to n. The upper edge of the band is given by the collapse time of C2 eq. 10. The direction of the power law is not assumed in advance:
- Picture A, "low noise last": crossing time grows as the noise level falls (the direction of B2 eq. 18).
- Picture B, "low noise first": crossing time shrinks as the noise level falls (the direction inferred from B4).

**Predictions.**
- P3a. Crossing time against noise standard deviation, on log-log axes, is a straight line whose slope has the same sign and the same value for every n within seed spread. A negative slope supports picture A; a positive slope supports picture B. Before any confirmation run, `ANALYSIS_PLAN.md` must name the sign seen in exploration as the prediction to be confirmed.
- P3b. Crossing time divided by n collapses the curves for different n.
- P3c. The highest noise level at which a crossing is ever observed lies within a factor of two of the collapse time computed from C2 eq. 10 for that n and d. (Loose on purpose: that formula is a large-d result and we are at d = 8 to 32.)

**Test.** Per checkpoint and noise level, compute ρ on noised fresh points; per noise level, find the first step with ρ > ½; fit the slope across noise levels per n and seed.

**Stop condition.** If crossing times show no consistent order across five seeds and three values of n, report no detected structure. If the order is consistent but not a power law, or not monotone (for example fastest in the middle of the band), report the measured shape and mark P3a not supported; that outcome favours neither picture. If the sign of the slope differs between values of n or between d = 8 and d = 32, report that as the finding and do not average it away.

**Status.** Dropped as not testable as planned (on fresh points) in this harness, 30 December 2026 (D-040, Gate G2 closed it; F-007, F-012, F-013, exploratory, sceptic-passed): no level inside the band reaches halfway to copying on fresh points at either learning rate tried; on noised training points the same runs do cross, lower noise later (sceptic pass S4, read after the fact, decides nothing); the low-noise-last order just above the band is reported as exploratory. Two-sided wording adopted by the owner on 14 November 2026 (decision D-008); it replaces the one-sided wording accepted at Gate G0 the same day.

---

## Change log

- 0.1, 13 Nov 2026: spec section 3.
- 0.2, 13 Nov 2026: proposals after Phase 0 reading. H1 turned into a comparison of families with a floor-then-drop prediction. H2 given two falsifiable predictions and a fixed search grid. H3 restricted to the informative band and turned into a test of published scalings.
- 14 Nov 2026: version 0.2 accepted by the owner at Gate G0 (D-005). No change to the wording.
- 0.3, 14 Nov 2026: H3 made two-sided after the second reading pass (D-008). Version 0.2 of H3 read: "the training time at which ρ first exceeds one half grows as the noise level falls, as a power law in the noise standard deviation", with P3a requiring a negative slope. H1 and H2 unchanged.
- 16 Dec 2026: H1 status set to "not supported in this setting" after stage 1 (D-029). No change to any wording.
