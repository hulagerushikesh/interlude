# Requests

How the research track and the build track ask each other for things. The owner accepts or declines each request. The receiving track does not start on a request while it is open.

## Entry format

```
## R-000  research -> build   (or build -> research)
Need: what is wanted, in one or two sentences.
Why: the hypothesis, reproduction or spec section it serves.
Acceptance: how to tell it is done, including the test that must pass.
Status: open | accepted | done | declined (with reason)
```

## R-001  build -> research
Need: a decision on whether the results tables of spec section 11 get extra columns, and exactly which. Candidates raised in `docs/research/G0_RECOMMENDATION.md`: in `score_errors`, which set of evaluation points a row was measured on (item M5), how the error was scaled across noise levels (item M4), and how sharply the fitted width is pinned down (item M3); a place for the bias and variance split across training sets (addendum).
Why: the scaffold built the tables exactly as the spec lists them. Adding columns changes what is measured, which is the research track's call. It is cheaper to settle before the first real run than after, because stored results are never rewritten.
Acceptance: a list of column names, types and meanings, agreed by the owner, that the build track can add with a test for each.
Status: open

## R-003  build -> research
Need: three decisions the new code leaves open. (a) How the copy share is reported in low dimension. By the criterion of Bonnaire et al. eq. 6 with k = 1/3, fresh points that have nothing to do with the training set are called copies about k^d of the time: 1 in 9 for d = 2 (measured: 11% to 14% over three seeds with n = 64). Should every copy share be stored next to this chance baseline, or should d = 2 not be used for copy measurements? (b) How training draws its times. The loop draws them log-uniformly between 0.001 and 3 as a placeholder; the source paper's choice was not in the parts read. (c) Whether reproduction R1 is now written up as a finding. The sampler's tests already show it in miniature (see `tests/test_sampler.py`), but tests are not findings: a finding needs a config, a script and an entry in `FINDINGS.md`, which are the research track's.
Why: spec section 4.4 (copy share), section 4.3 (training), section 5 (R1).
Acceptance: a written answer to each, agreed by the owner.
Status: accepted. The owner agreed all three proposed answers on 15 Nov 2026 ("Yes, agree all"); recorded as D-013. Build changed how training draws its times (answer b) on 15 Nov (D-015); research writes R1 up (answer c).

Proposed answers (research, 15 Nov 2026):
(a) Store every copy share next to a measured chance baseline, and allow d = 2 only for exploration and pictures. The baseline is measured, not taken from the k^d formula: draw fresh points from the true distribution, as many as the samples, and apply the same copy test against the same training set. Both numbers go in the results row. A copy share counts as copying only when it is clearly above its baseline across seeds. Claims about copying are made at d = 8 or higher, where the baseline is about 1 in 6,600. Why measured: k^d is the chance rate for points spread evenly around a training point (derived here, checked for d = 1, 2, 3 in `tests/test_copies.py`); real mixture samples are not spread evenly, so the formula is only a guide. This needs one new column (see R-001).
(b) Draw training times the way the source paper's DDPM setup implies, and record that this is an inference. Read on 15 Nov: Bonnaire et al. never state how training times are drawn, neither for the mixture experiment (appendix B.1) nor in eqs. 3 and 4. Appendix A.1 says their models use 1,000 discrete steps with the noise rate rising evenly from 0.0001 to 0.02, mapped to Interlude's time by t = −½ log ᾱ (eq. 21); it says this for the face experiments, and does not say whether the mixture experiment used it. Proposal: draw one of the 1,000 steps evenly and convert it to t by eq. 21. Checked numerically here: this gives t from 0.00005 to 5.06, middle value 1.27, with 14% of draws below t = 0.1 and 23% above t = 3. The current placeholder (log-uniform from 0.001 to 3) puts far more weight on low noise and none above 3, so it would not match the paper. If R2 fails to reproduce, this choice is the first thing to vary.
(c) Yes, write R1 up as a finding, at the size the tests already use (d = 8, n = 64, three seeds, plus d = 2 for the chance baseline). It takes seconds to run. Research writes the config, the script and the `FINDINGS.md` entry, labelled exploratory, stating what was matched (copying score gives copies, true score does not) and what was not (no trained network; the sampler is the deterministic ODE, not the paper's stochastic one).

## R-004  research -> build
Need: make the small network match the one in the source paper, or record why not. Read on 15 Nov in Bonnaire et al. appendix B.1 and Fig. 8: each of the three residual blocks ends in a layer normalisation, and the time code is added to the first feature of each block, not fed in once at the start. Their parameter count is W(2d + 13) + d + 6W², which is 102,024 for d = 8 and W = 128. Interlude's network (D-011) has no layer normalisation, feeds time in once, and has 103,304 parameters.
Why: reproduction R2 (spec section 5) is meant to reproduce their result. A different network may learn on a different timescale, and then a failure to reproduce would not say anything about the paper.
Acceptance: a network whose parameter count equals the paper's formula for several d and W, with a test for that, and the speed table in D-011 re-measured (seconds, not hours); or a decision entry explaining the difference.
Status: done 15 Nov 2026 (build; D-015). The network now has the paper's layout and exactly the paper's parameter count, tested for 25 combinations of d (1 to 50) and W (2 to 256); 102,024 for d = 8, W = 128. Three details the record does not fix (which function of t feeds the time code, which activation, where it sits) were chosen by build and are listed in D-015 for the research track to confirm against Fig. 8. Speed table re-measured in D-015.

## R-002  build -> research
Need: confirmation that measurement columns may be empty. The scaffold stores `best_width`, `err_after_fit`, all five measurements in `sample_metrics`, and both steps in `timescales` as "value or missing".
Why: the spec lists them without saying. Some cannot always exist (a KL estimate applies only to mixtures; a run may end before copying starts). The alternative is to store a placeholder number, which the integrity rules forbid.
Acceptance: the owner or the research track says yes, or names the columns that must always hold a value.
Status: open

## R-005  build -> research
Need: exact definitions for the measurements the training experiment (D-016) leaves missing, so it can fill every column of `sample_metrics` and `score_errors`. (a) Sliced Wasserstein distance (spec 4.4, D-014): how many random directions, which power (1 or 2), whether the directions are fixed per run or redrawn at each checkpoint, and where the floor F of D-014 is stored (a new column or table). (b) Score error: which points it is averaged over and how it is scaled across noise levels; this is items M4 and M5 of R-001, so answering R-001 answers this. (c) `dist_to_train` and `dist_to_true` (spec 4.4, novelty and fidelity): the formula for each, for example the average distance from a sample to its nearest training point, and to what reference for the true distribution. (d) The KL estimate: whether to build Bonnaire et al. eqs. 26 to 28 as a secondary column (D-014 lists it), with its sample size. (e) Two smaller confirmations: sampling starts from a standard Gaussian at t_start, not from noised true draws (D-016 explains why), and whether the training-time draw should become a config setting, since `R2_DESIGN.md` names it the first thing to vary if R2 fails.
Why: reproduction R2 and Gate G1 need τ_gen from sliced Wasserstein (D-014); H1 needs the score errors. Metric definitions are the research track's (TRACKS.md), and stored results are never rewritten, so they should be fixed before the first real run.
Acceptance: a written definition of each, with formula and source where one exists, agreed by the owner. Build then implements each with a test on a case whose answer is known.
Status: open

