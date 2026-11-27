# Generalisation time and memorisation time: operational definitions

Status: **in force**. Proposed and agreed by the owner on 15 November 2026, recorded as decision D-014. Fixed before any R2 run, so the definitions cannot be tuned to the data. **The generalisation time was changed on 17 November 2026 (D-022, owner: "Yes, agree"): see "Proposed change to the generalisation time" below, which replaces the τ_gen rule of D-014. The memorisation rule is unchanged.**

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

## Proposed change to the generalisation time, 17 November 2026 (agreed 17 Nov, D-022)

**Why D-014's revisit clause is triggered.** D-014 says to revisit if W(τ) never reaches F at sizes the laptop can train. In all three R2 runs so far it never did: 0 of 40 checkpoints at n = 128, 0 of 20 at n = 1024 with the old loss and 0 of 20 with the averaged loss (D-021) (`scripts/r2_read_times.py`). All three are exploratory, one seed each.

**What the floor asks for, measured without the network** (`scripts/r2_gen_bar.py`, about a minute, saves nothing). F compares the samples with the true distribution itself. But the network only ever sees n points. As a yardstick, take two Gaussians fitted by maximum likelihood to the same n training points, a model that is told the right shape of the answer in advance, so it is a generous best case:
- n = 128: the fitted model's sliced Wasserstein distance is 0.121 to 0.135 over 20 sample sets, about three times F = 0.044, and its KL to the truth is 0.32. No model learned from 128 points can be expected to pass F, and "KL near zero" is out of reach too.
- n = 1024: the fitted model gets 0.044 to 0.058 (largest F_n = 0.058) and KL 0.043. The network's best was 0.077 and KL 0.106 after the loss fix.
- Even the n-aware bar (SW ≤ F_n, or KL ≤ KL_n) is passed at no checkpoint of any run. So loosening the floor to the best-case model would not rescue the rule either.

So an absolute quality bar measures how close the network gets to the truth. That is worth reporting, but it is not what the source means by τ_gen. The source reads τ_gen as the time at which the FID "quickly decreases to reach a minimum value" (section 2, Fig. 2) and the mixture KL "decreases to near zero" (appendix B.2), both read by eye on curves whose floor depends on n.

**Proposal.** Read τ_gen as the time at which sample quality stops improving, not the time it reaches a fixed bar:
1. W_min is the smallest W(τ) over the checkpoints up to the start of the τ_mem bracket. Copying does not count, and for a run with no τ_mem it is all checkpoints.
2. δ is the spread of the floor sets: the largest minus the smallest of the 20 distances already drawn for F. It is how much W moves when only the samples are redrawn. It is measured, not chosen, and it does not use the network.
3. τ_gen is the first checkpoint with W(τ) ≤ W_min + δ that still holds at the next two checkpoints, recorded as a bracket. This is the same guard and the same bracket as D-014.
4. Kept and reported beside it, not deciding G1: D-014's absolute reading (W ≤ F), the n-aware reading (W ≤ F_n and KL ≤ KL_n from `scripts/r2_gen_bar.py`), and the smallest W and KL. Together these say how good the plateau is, which the new reading alone does not.

**What this changes, and the risks.**
- The new reading always finds a minimum, so it cannot fail the way D-014 did. The guard can still fail if W jumps around between checkpoints by more than δ. Then the result is "later than τ_K", reported as it is, not loosened again.
- It reads the plateau's timing, not its quality. G1's question, whether τ_gen stays flat while τ_mem grows with n, is a question about timing, so the source's claim is tested in its own terms.
- It is being proposed after seeing three exploratory runs, which is what D-014's revisit clause allows. It has not yet been applied to any run. If agreed, `scripts/r2_read_times.py` gains it, all three runs are re-read with it, and it is fixed before any stage-2 run, with no second rule kept on the side.

Alternatives:
- Keep D-014 and report that G1 cannot be tested at these sizes on this laptop. That is honest, but it ends R2 as a null without testing the source's claim.
- Read τ_gen from the KL alone. It is measured only every fourth checkpoint because it is slow (D-018), so the readings would be coarse unless stage 2 pays to measure it at every checkpoint.

## Checkpoint wobble, 17 November 2026 (proposed, not agreed)

**Why D-022's revisit clause is triggered.** D-022 says to revisit if W moves between neighbouring checkpoints by much more than δ. Stage 2 seed 0 (exploratory) did exactly that: τ_gen was later than the last checkpoint at n = 256 and 512 (`R2_DESIGN.md`, stage 2 seed-0 note).

**What was measured** (`scripts/r2_gen_wobble.py`, exploratory, reads stored rows only). The wobble is a robust standard deviation of W from one checkpoint to the next, before copying starts (1.4826 × the median absolute difference ÷ √2; derived, standard). Against δ = 0.0176, the noise of redrawing samples only:
- n = 128 (old loss): 0.075, 4.2 times δ.
- n = 256: 0.076, 4.3 times δ.
- n = 512: 0.031, 1.7 times δ.
- n = 1024 (averaged loss, both runs): 0.021, 1.2 times δ.

So most of the checkpoint-to-checkpoint movement in W comes from the network's weights moving, not from the samples, and it is largest at small n.

**What the authors do (cited from their code, `Utils/Diffusion.py`, `train`; `Training/run_GMM.py`, lines 107 to 109).** They save the raw weights, with no weight averaging, every 250 steps up to 5,000 and every 5,000 steps after that. Their curves therefore have many closely spaced points, and the source reads them by eye (section 2; appendix B.2). Our log-spaced grid has about four checkpoints per factor of ten, so one bad checkpoint carries much more weight.

**A reading rule cannot fix this on the stored runs.** Tried in the same script: smooth W with a running median of three checkpoints and allow one wobble above the smoothed minimum, held for two more checkpoints.
- It gives (1,350, 1,823] at n = 256, (6,057, 8,178] at 512 and (27,172, 36,686] at 1024.
- It is fragile. Allowing two wobbles instead of one moves n = 1024 from about 30,000 steps to about 1,000. At n = 128 and 256 it passes at 17 or more checkpoints out of 18, because the wobble is about half of the whole improvement in W.
- The wobble itself shrinks as n grows. So any rule whose tolerance is set by the wobble finds earlier times at small n by construction. That would make τ_gen appear to grow with n, which is exactly the slope Gate G1 tests. This is a bias, not a finding.

**Proposal.** Change the measurement, not the reading.
1. *Diagnostic, one run (exploratory, needs approval: about 32 minutes by the planner).* `configs/r2_wobble_n512.yaml` has the same settings as stage 2 at n = 512, with checkpoints every 1,000 steps from 1,000 to 40,000, the stretch before copying. It answers two questions. How large is the wobble at a fixed n? And do checkpoints 1,000 steps apart wobble independently, measured by the correlation between the leftovers of neighbouring checkpoints after a smooth trend is removed?
   *How it is read, fixed before the run was read* (`scripts/r2_wobble_check.py`). Use the checkpoints from 4,000 steps on and remove a least-squares quadratic trend in log step. The leftovers count as "close to independent" if both hold: their lag-1 autocorrelation lies inside ±1.96/√N, and the spread of means over blocks of five lies within a factor 1.5 of what independence predicts (wobble/√5). The owner approved the run ("Yes, run it").
   *Ran 17 Nov (exploratory, seed 0, all 40 checkpoints stored, 32 minutes; read by `scripts/r2_wobble_check.py`).* No copying inside the window (τ_mem later than 40,000). Over 4,000 to 40,000 steps W ranges 0.083 to 0.263 around an almost flat trend (0.125 to 0.120): at n = 512 quality has stopped improving by about 4,000 steps, and what remains is wobble. Wobble: standard deviation 0.031 (robust 0.025), 1.8 times δ, the same as the stage-2 n = 512 run measured on its log grid (0.031). Lag-1 autocorrelation −0.08, lag 2 −0.24, lag 3 +0.05, all inside the band ±0.32. Means over blocks of five vary by 0.0086 against 0.0138 predicted by independence, a ratio 0.63. **By the rule fixed in advance the answer is no**: the ratio is just outside the factor-1.5 window (0.67 to 1.5). But it fails on the favourable side. Averaging steadied W more than independence predicts, not less, so neighbours do not move together. Step 3 below was written for the case where they do, and that case is not what happened. With only seven blocks the ratio is itself uncertain by roughly a quarter (derived: the relative error of a standard deviation from 7 values is about 1/√12). How to proceed is the owner's decision. One option is to follow the rule as written and take step 3. The other is to use clusters (step 2), on the grounds that the rule's lower limit guarded against the wrong direction. Either way the choice is recorded as a departure or not, never silently.
2. *If they are close to independent:* stage 2 measures each grid point as the mean of W over a small cluster of nearby checkpoints, for example five, 1,000 steps apart. D-022's rule is then applied to the cluster means, with δ replaced by twice the standard error of a cluster mean, measured within each cluster. The noise is then measured where it occurs, at every n, rather than assumed. Sampling cost rises about fivefold. The planner prices the new configs before anything is asked.
3. *If they are not independent* (the wobble is slow, so neighbours move together): averaging nearby checkpoints does not help. Then report that τ_gen cannot be read reliably at these sizes with this optimiser. R2 continues as a test of τ_mem alone, and the null on τ_gen is reported, not loosened.

**Agreed 17 Nov: groups (owner, "Yes, use groups"; D-023).** The owner chose step 2 although the advance rule said no, a recorded departure. D-023 gives the schedule, the tolerance and the reading. The one change from step 2 as written: τ_gen compares each group with the mean of the later groups before copying, not with the smallest group. On the diagnostic, the smallest of 36 noisy means made the reading jump from about 3,000 to about 27,000 steps when the tolerance was halved. The later-mean reading stays between 3,000 and 4,000 from half to twice the tolerance (`scripts/r2_read_groups.py`, exploratory).

**Honesty notes.** This is proposed after seeing four exploratory seed-0 runs. Whatever is agreed is fixed before seeds 1 to 4 and before n = 2048 run, and those runs are the test of it. If agreed, it becomes a new decision replacing D-022's δ, and every R2 run is re-read with it. No run keeps an old reading.

## Open, for later

- M, K and the floor's 20 repeats are sizes. They belong in the R2 config, after the build track's training experiment exists and its per-checkpoint cost is measured.
- Whether W(τ) reaches F at all for the network sizes this laptop can train is unknown. If it never does, the secondary readings decide the next step, and that is a finding to report, not a reason to loosen the rule quietly.
