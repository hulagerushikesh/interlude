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

## R-002  build -> research
Need: confirmation that measurement columns may be empty. The scaffold stores `best_width`, `err_after_fit`, all five measurements in `sample_metrics`, and both steps in `timescales` as "value or missing".
Why: the spec lists them without saying. Some cannot always exist (a KL estimate applies only to mixtures; a run may end before copying starts). The alternative is to store a placeholder number, which the integrity rules forbid.
Acceptance: the owner or the research track says yes, or names the columns that must always hold a value.
Status: open
