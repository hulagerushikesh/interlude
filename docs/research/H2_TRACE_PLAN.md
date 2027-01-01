# H2 cause, traced along sampling: at which noise level does the peak's squeeze start?

Research track, 1 January 2027. **Status: approved 1 January 2027, binding (owner: "Approve, run step 1"; D-054).** `scripts/h2_trace.py` was written and pushed before step 1; its `--self-test` passed on made-up data (true noised draws give c within 5 standard errors of 1 at every kept t, in d = 16 and 32; the traced finished sample equals the sampler's own bit for bit; the onset rule and bands on hand-made curves), and its `--check-only` on cell A seed 20 reproduced all 15 sets exactly and printed no measure. Before approval nothing had been run for this plan.

Owner, 1 January 2027: "Lay out options", then "Write that plan".

## 1. Why

W (the sliced Wasserstein distance from the network's samples to the true two-blob distribution, lower is better) rises from the min to the peak of the dip. F-026 and F-027 show the samples at the peak are too narrow across the blob axis; F-030 and F-031 show that this squeeze carries a large, precisely measured share of W's rise in every cell. All of that is read on the **finished** samples.

A sample is made by starting from pure noise at t = 3 and following the network's probability-flow ODE (the rule that moves a noisy point towards clean data, step by step) down to t = 0.0001, then removing the last bit of noise. Each point on the way is a sample at a known noise level. This plan records the samples' spread across the blob axis **at points along the way**, at the min and at the peak, to find where in sampling the peak's extra squeeze appears. That says which part of the network's job (its score at high, middle or low noise) goes wrong, which is what a training-change test would need to aim at.

## 2. The true value at every noise level (derived here)

Notation as in `H2_SAMPLES_PLAN.md`: m = (1, …, 1), u = m/√d, p = x · u, x⊥ = x − p u. The noising rule is x_t = a_t x_0 + s_t ε with a_t = exp(−t), s_t = √(1 − exp(−2t)), so a_t² + s_t² = 1.

Both blob centres ±m lie on the axis u, so a clean point's part across the axis, x_0⊥, has mean 0 and spread 1 in each of the d − 1 directions. Then x_t⊥ = a_t x_0⊥ + s_t ε⊥ has mean 0 and variance a_t² + s_t² = **1 per direction at every t**. So the across-axis measure

  c(t) = mean over samples of |x⊥(t)|² / (d − 1)

has the true value 1 at every noise level, with nothing to look up. (Along the axis the true distribution changes with t: half around +a_t √d, half around −a_t √d, spread 1; reported only.) The script checks this on made-up data: true draws noised to each t give c within noise of 1.

## 3. The measure

For each member set (the same min, peak and fall members as `H2_SAMPLES_PLAN.md`, each redrawn with its stored start and the unchanged sampler grid, and required to reproduce its stored W and copy share exactly, or the script stops and nothing is read), the points are kept at **the 16 score-error noise levels** (t from 0.001 to 3, log-spaced; they are already on the sampler's grid, so keeping them changes no arithmetic), at t = 0.0001, and after the final denoising step. That is 18 points on the path.

c(t) is computed on the samples that are **not copies** at the end (copy status decided on the finished sample, as in F-028 to F-031, and followed back along its path), and also on all samples (reported). Five-member means per seed and centre.

- The **extra squeeze** at t: g(t) = c_min(t) − c_peak(t). At the end this is the squeeze F-026 and F-027 measured; call it g_end.
- The **onset**: walking along the path from t = 3 towards the end, the first kept point from which g(t) ≥ g_end / 2 at that point and at every later one. In words: the noise level by which half of the peak's final extra squeeze is already there and stays there.
- A seed with g_end ≤ 0 (no extra squeeze on non-copies) has no onset; it is marked and counts against the prediction.

The onset is put in one of three **bands** by the noise size s_t:

| Band | s_t | t | kept points |
|---|---|---|---|
| high noise | 0.8 or more | 0.51 to 3 | 4 |
| middle noise | 0.3 to 0.8 | 0.047 to 0.51 | 4 |
| low noise | under 0.3 | under 0.047 | 8, plus t = 0.0001 and the denoised end |

Reported, deciding nothing: every c(t) and g(t) per seed, at the min, peak and fall; the share of g_end added between each pair of kept points; the onset at the fall (fall against min); the same traces for all samples; the along-axis spread against its true value; a standard error for each seed's onset from the five members.

## 4. Order

- **Step 1, exploratory: cells A and B** (seeds 20 to 24). Seen for every earlier cause question; their paths have never been traced.
- **Step 2, fix the prediction.** From step 1 alone: the band holding the most onsets over the 10 seeds is named. If the two bands holding the most are next to each other and within 2 seeds of each other, both are named. The prediction for the confirmation cell is that the onset lies in the named band (or bands) in at least 4 of its 5 seeds. Before writing it, the research session works out the chance of passing anyway in two ways, and writes down both: five seeds drawn with replacement from the ten step-1 bands, and the same with each seed's band redrawn from its member-level uncertainty (F-031 showed the first way alone overstates it). Written into section 6 and pushed **before** any confirmation set is drawn for this question.
- **Step 3, confirmation: cell D** (d = 32, n = 128, width 128, seeds 30 to 34; seed 33 joined to its continued run as before; centres of the frozen reader: min 20,126, peaks 27,172 to 49,530, fall 90,286). Seen for the dip, the swaps, the placebo, the errors and the one-number stretch; its paths have never been traced, and it is a different dimension from A and B. Read once by the rule.

All five cell D seeds count.

## 5. Cost and laptop

| Step | Sets | Time | |
|---|---|---|---|
| 1, cells A and B | 10 seeds × 15 = 150 | about 10.5 s per set (sample-shape step 1: 25 minutes for the same sets) | **about 25 to 30 minutes** |
| 3, cell D | 5 seeds × 15 = 75 | undo step 3: 13 minutes for the same sets | **about 15 minutes** |

Keeping 18 points per path costs under 100 MB of memory and no extra network calls; measuring them adds about a second per set. One job at a time, nice 10, the heat and load guard as before. **Each step is asked for separately**; the laptop gets warm while it runs. A new `scripts/h2_trace.py` (importing the sampling pieces of `h2_sample_shape.py`, which stays unchanged, and using the package's own `sample_ode_keeping`, which is the same arithmetic as the sampler) is written with this plan's approval, tested on made-up data (true noised draws give c ≈ 1 at every t; the finished sample from the kept path equals the sampler's own output bit for bit; the onset rule on hand-made curves), checked on one seed with no measure printed, and pushed before step 1. The rule is applied by the same script with `--rule`.

## 6. The prediction for cell D

Written 1 January 2027 from step 1 alone (F-032, exploratory), before any cell D set was drawn for this question. Onset bands over the 10 seeds: high 0, middle 10, low 0. **The named band is middle noise** (s_t from 0.3 to 0.8, t from 0.047 to 0.51).

**Prediction for cell D** (d = 32, n = 128, width 128, seeds 30 to 34, centres of the frozen reader), read once: the onset lies in the middle band in at least 4 of the 5 seeds. The command: `uv run python scripts/h2_trace.py configs/h2_wide_d32_n128_s33_more.yaml --seeds 30 31 32 33 34 --rule --named middle --out results/tables/h2/trace_d32_n128`; the script is unchanged since b62f3b8.

**Chance of passing anyway (section 4): (a) 1.000, (b) 0.989** (`scripts/h2_trace_prior.py`). Every step-1 seed's onset is in the middle band, and member redraws move only two cell A seeds, each to the low band 18% of the time. **So a pass is near certain if cell D behaves like A and B, and will be reported as expected, not as a strong test.** What cell D can add is whether a different dimension moves the onset: at d = 24 it sat one kept point earlier (t = 0.122) than at d = 16 (mostly t = 0.0715), so a shift to the high band or, the other way, to the low band at d = 32 would show the band depends on the setting. The rule is left as the plan fixed it.

## 7. What this would and would not show

- **Would:** at which noise level, during sampling, the peak network's samples first get narrower than the min network's, in every seed, and whether that carries to a different dimension. That points to the noise range a training change should target.
- **Would not:** why training produces the squeeze. This is a trace of the finished networks, not a change to training. Showing why needs a training change (hours per seed, its own plan).
- **Limits that stay:** the ODE is deterministic, so a squeeze made at high noise is carried to the end and later steps can add to it or undo it; the onset is where half of the final gap is reached, not where all of it is made, and the per-interval shares are reported to show the rest. Copy status is decided at the end. The bands are coarse (4 to 10 kept points each). The peak is always later in training than the min, so an onset band could reflect a steady training trend rather than the dip; the fall onset (reported) shows whether the same band appears past the peak. One data family, SGD.

## 8. What would change this plan

- A set does not reproduce its stored row: stop and report; nothing is read.
- The script's min or peak differs from the frozen reader's: stop and report.
- c(t) on true noised draws is not within noise of 1 at some t: stop and report both; neither the derivation nor the check is adjusted to match.
- The owner asks for other kept points, another measure or another cell before step 1: change this file first.

## 9. Result

Step 1 (cells A and B, exploratory): F-032. Step 3 (cell D, confirmation, read once, 1 January 2027): **the prediction holds, 4 of 5, with no seed to spare** (F-033). The squeeze reaches half its final size at middle noise in seeds 31 to 34 (t = 0.0715 to 0.355); seed 30's is one kept point below the band (t = 0.0419, s_t = 0.28). As section 6 said, a pass was near certain, so this is reported as expected, not as a strong test. Across the 15 seeds of three cells, the peak network's extra squeeze across the blob axis reaches half its final size at middle noise in 14 by the rule (15 if interpolated between kept points), having begun at high noise in most seeds, and about half or more of it is added between the kept points at s_t = 0.84 and 0.37. On non-copies the squeeze is as large (within 0.002) or larger at the fall than at the peak in every seed, so this locates where in sampling a squeeze that grows through training builds up, not a dip-specific event. Sceptic: passed with changed wording (`sceptic-F-032-F-033.md`).
