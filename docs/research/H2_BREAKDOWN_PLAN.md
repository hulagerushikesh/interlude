# H2 cause, full breakdown: which errors in the samples make up W's rise?

Research track, 1 January 2027. **Status: approved 1 January 2027, binding (owner: "Approve, run step 1"; D-053).** `scripts/h2_breakdown.py` was written and pushed before step 1; on made-up data each correction hits its target exactly, copies are unchanged, Q is the same on every call, P, A and L commute, and the shares plus the part left add up to 1; its `--check-only` on cell A seed 20 reproduced all 15 sets exactly and printed no measure. Before approval nothing had been run for this plan.

Owner, 1 January 2027: "Lay out options", then "Write that plan".

## 1. Why

W (the sliced Wasserstein distance from the network's samples to the true two-blob distribution, lower is better) rises from the min to the peak of the dip. F-026 and F-027 show the samples shrink over that stretch; F-028 and F-029 show one stretch number per set removes a real part of the rise, but the sceptic pass on them (`sceptic-F-028-F-029.md`) found that the share left depends on which *other* errors are corrected at the same time, because W's rise does not split into additive parts, and that blob position was the largest error in W's level in four redrawn seeds. This plan gives each kind of error its fair share of the rise by correcting them **in every order and averaging**, on every seed.

## 2. The four corrections

Notation as in `H2_SAMPLES_PLAN.md`: m = (1, …, 1), u = m/√d, p = x · u, x⊥ = x − p u. The true distribution: half the samples around +m, half around −m, each round with spread 1. Copies (samples nearer a training point than the copy threshold) are left as they are throughout, as in F-028. A sample's side is the sign of p.

- **Q, blob share:** if more than half of all samples have p > 0, the needed number of non-copies on that side, chosen by a fixed seeded draw, are reflected (x → −x), which maps one true blob exactly onto the other; likewise if fewer. After Q, exactly half the samples (to one sample) have p > 0.
- **P, blob position:** on each side, the non-copies are shifted so their mean is exactly +m or −m.
- **A, spread across the axis:** on each side, the non-copies' x⊥ deviation from that side's x⊥ mean is multiplied by one number, so its mean square per direction is exactly 1.
- **L, spread along the axis:** on each side, the non-copies' p deviation from that side's mean is multiplied by one number, so its variance is exactly 1.

For any subset S of {Q, P, A, L}, the corrections in S are applied in the fixed order Q, P, A, L (Q changes which side a sample is on, so it goes first; P, A and L touch different parts of each sample and commute). W_S is W of the result, with the stored W's reference set and directions. Each set gives 16 values of W; W_∅ is the stored W, which each set must reproduce exactly or the script stops and nothing is read.

## 3. The measure

For each seed, five-member means at the min, peak and fall centres (chosen as in `H2_SAMPLES_PLAN.md`). The rise after applying S is Δ(S) = W_S(peak) − W_S(min); Δ(∅) is the rise r.

The **share of the rise carried by correction k** is its Shapley value divided by r:

  φ_k = (1/r) · Σ over subsets S without k of [|S|! (3 − |S|)! / 4!] · [Δ(S) − Δ(S ∪ {k})],

the average, over all 24 orders of applying the four corrections, of how much applying k lowers the rise. The shares and the part left after all four, Δ({Q, P, A, L})/r, add up to exactly 1. A share can be negative (a correction that, on average, makes the rise larger).

Reported, deciding nothing: every Δ(S); the same shares for the fall (peak to fall centre); W after all four corrections at each centre, against the stored perfect-sample floor; the share carried by each single correction applied alone (as in F-028).

## 4. Order

- **Step 1, exploratory: cells A and B** (seeds 20 to 24). Seen for the dip, swaps, errors, sample shapes and the one-number stretch; never broken down.
- **Step 2, fix the prediction.** From step 1 alone: the correction with the largest median share over the 10 seeds is named. The prediction for the confirmation cell is that the named correction has the largest share of the four in at least 4 of its 5 seeds. If two corrections are within 0.05 of each other in median share, both are named and the prediction is that one of them has the largest share in at least 4 of 5 seeds. Before writing it, the research session works out from step 1 the chance that the prediction passes anyway (five seeds drawn with replacement from the ten) and writes that number down with it. Written into section 6 and pushed **before** any confirmation set is drawn for this question.
- **Step 3, confirmation: cell G** (width 256, d = 16, n = 192, seeds 40 to 44, centres of `h2_dense_read.py`). Seen for its dip and its sample shape (F-027); never corrected or broken down, and a different width from A and B. Read once by the rule.

All five cell G seeds count.

## 5. Cost and laptop

| Step | Sets | Time | |
|---|---|---|---|
| 1, cells A and B | 10 seeds × 15 = 150 | sample-shape step 1 took 25 minutes for the same sets | **about 30 minutes** |
| 3, cell G | 5 seeds × 15 = 75 | sample-shape step 3 took 23 minutes for the same sets | **about 25 to 30 minutes** |

The 15 extra W values per set add about a second. Memory under 1 GB. One job at a time, nice 10, the heat and load guard as before. **Each step is asked for separately**; the laptop gets warm while it runs. A new `scripts/h2_breakdown.py` (importing the sampling pieces of `h2_sample_shape.py` and `h2_shape_undo.py`, which stay unchanged) is written with this plan's approval, tested on made-up data (each correction hits its target exactly; the shares add up to 1), checked on one seed with no measure printed, and pushed before step 1. The rule is applied by the same script with `--rule`.

## 6. The prediction for cell G

Written 1 January 2027 from step 1 alone (F-030, exploratory), before any cell G set was drawn for this question. Median shares of the rise over the 10 seeds: A (spread across) 0.94, Q (blob share) 0.16, L (spread along) 0.04, P (blob position) −0.12. No other correction is within 0.05 of A, so **the named correction is A**.

**Prediction for cell G** (width 256, d = 16, n = 192, seeds 40 to 44, centres of `h2_dense_read.py`), read once: A has the largest share of the four in at least 4 of the 5 seeds. The command: `uv run python scripts/h2_breakdown.py configs/h2_dense_w256_d16_n192.yaml --seeds 40 41 42 43 44 --dense --rule --named A --out results/tables/h2/breakdown_w256_dense`; the script is unchanged since 63a30bd.

**Chance of passing anyway (section 4): about 0.92.** A was largest in 9 of 10 step-1 seeds, so five seeds drawn with replacement give at least 4 with A largest with probability 0.9⁵ + 5 · 0.9⁴ · 0.1 = 0.92. **This is close to certain, so a pass will be reported as expected, not as a strong test.** What cell G can add is whether the same pattern (A large, P negative, Q small or mixed, little left) appears at a different width; those numbers are reported alongside the rule and decide nothing. The rule is left as the plan fixed it, because changing it after seeing step 1 would be worse than a weak test.

## 7. What this would and would not show

- **Would:** which kinds of sample error make up W's rise, each given its fair share, on every seed, and whether the answer carries to a different width.
- **Would not:** why training produces those errors. This is an accounting of W after sampling, not a change to the network. Showing why needs a training change (hours per seed, its own plan).
- **Limits that stay:** the four corrections are chosen in advance and each uses one number (or one shift) per side, so a shape that is wrong in a more complicated way stays in the part left; the Shapley split is one fair way to share a non-additive change, not the only one; copies are left as they are; the fall centre is where copying reaches half the samples; one data family, SGD.

## 8. What would change this plan

- A set does not reproduce its stored row: stop and report; nothing is read.
- The script's min or peak differs from the frozen reader's: stop and report.
- A seed's rise r is below 0.01: its shares are mostly noise; reported with a mark, and it still counts.
- The owner asks for other corrections or another cell before step 1: change this file first.

## 9. Result

Step 1 (cells A and B, exploratory): F-030. Step 3 (cell G, confirmation, read once, 1 January 2027): **the prediction does not hold.** A (spread across) has the largest share in 3 of 5 seeds; Q (blob share) in the other 2 (F-031). The stated chance of passing anyway, about 0.92, was too high: it treated the step-1 labels as exact, and from cell A alone (same d and n as cell G) it was about 0.74. In every cell G seed, and in 4 of 5 cell A seeds, the A-versus-Q order is within one standard error. Across the three cells: the spread across carries a large, precisely measured share everywhere; blob share a large but noisy share in cells A and G; correcting blob position on non-copies makes the rise larger, mostly because copies are left in place at the peak; the spread along carries little. Sceptic: passed with changed wording (`sceptic-F-030-F-031.md`).
