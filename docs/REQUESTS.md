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
Status: open

## R-002  build -> research
Need: confirmation that measurement columns may be empty. The scaffold stores `best_width`, `err_after_fit`, all five measurements in `sample_metrics`, and both steps in `timescales` as "value or missing".
Why: the spec lists them without saying. Some cannot always exist (a KL estimate applies only to mixtures; a run may end before copying starts). The alternative is to store a placeholder number, which the integrity rules forbid.
Acceptance: the owner or the research track says yes, or names the columns that must always hold a value.
Status: open
