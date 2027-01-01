# Sceptic pass on F-030 and F-031 (H2 breakdown, D-053)

Sceptic track, 1 January 2027. Read: `CLAUDE.md`, `docs/TRACKS.md`, the end of `docs/PROGRESS.md`, `docs/research/H2_BREAKDOWN_PLAN.md`, F-026 to F-031, D-053, `sceptic-F-028-F-029.md`, `scripts/h2_breakdown.py`, `scripts/h2_shape_undo.py`, both logs and all three breakdown tables (.csv and .txt). Nothing in the repo was edited except this file; nothing committed.

Sceptic scripts (outside the repo, in the session notes folder `sceptic-F-030-F-031-scripts/`):
- `recompute.py`: every figure from the three CSVs, member-bootstrap and exact linear standard errors, P's effect split by centre, rows where Q's pool could run short, the priors. Reads only.
- `left_se.py`: standard error of the part left, and each seed's spread of blob share over members.
- `madeup_checks.py`: my own made-up-data checks of `apply()` and `shapley()`.
- `redraw_probe.py`: redraws the 10 min and peak sets of two seeds (cell G seed 41, cell A seed 20) exactly as the script does (each reproduced its stored W) and reads Q's pool and the non-copies' blob-position error. About 3 and 2 minutes, nice 10, finished, nothing left running, nothing written in the repo.

Terms used here. W: sliced Wasserstein distance from the samples to the true two-blob distribution (lower is better). r: W's rise from the min to the peak centre (five-member means). Share of a correction: its Shapley value divided by r. "Left": the rise after all four corrections divided by r. SE: standard error. z: a difference divided by its SE.

## 1. Verdicts

**F-030 (exploratory): passes with changed wording.** Every number in it reproduces exactly from the two tables. Three statements must change: (a) "the blobs' position error is larger at the min than at the peak" is not what was measured, and most of P's negative share comes from P moving only non-copies, of which there are fewer at the peak (section 3.4); (b) "largest of four in 9 of 10 seeds" must say that in cell A the A-versus-Q call is within one SE in 4 of 5 seeds (only in cell B is A clearly largest); (c) in cell B the shares above 1 are balanced mostly by Q and the part left, not "mostly P".

**F-031 (confirmation): the failure stands by the rule, with changed wording.** Order is clean, the rule is the plan's, every number reproduces. But the failure is within noise: which of A and Q is larger is within one SE in all five cell G seeds (z from −0.76 to +0.99), and the stated prior of 0.92 was too high, because it treated the step-1 labels as exact and pooled cell B (where A clearly wins) with cell A (same d and n as cell G, where it does not). A prior from cell A alone is 0.74 (0.58 allowing for uncertainty in the rate). What the two findings support together: A's share is large and precisely measured in every cell; Q's share is large in cells A and G but its per-seed value is the noisiest of the four; so per-seed "largest" labels between A and Q are not determined with five members in the two d = 16 cells.

## 2. Order

- Plan and script: `63a30bd` committed 11:20:30 and pushed 11:20:37 (remote-tracking reflog); step 1 log starts 11:20:42, five seconds later. The script is byte-identical at `63a30bd` and `HEAD` (`8cf0b74`).
- Prediction: `9db8905` committed 12:04:43 and pushed 12:04:46; the cell G log starts 12:13:43, nine minutes later. Section 6 of the plan at `9db8905` names A, the rule "at least 4 of 5", and the prior 0.92; nothing in it changed after the run (`8cf0b74` touches only section 9).
- Logs: `results/logs/h2_breakdown_step1.log` 11:20:42 to 12:00:47, both cells, all 150 sets reproduce; `results/logs/h2_breakdown_step3.log` 12:13:43 to 12:44:48, all 75 sets reproduce; both exit 0. F-030's "40 minutes against 30" and F-031's "12:13 to 12:44" match.
- Two things cannot be checked from files: the plan's `--check-only` run on cell A seed 20 (prints nothing by design and left no log), and the plan's "tested on made-up data" (there is no test file for this script under `tests/`). My own made-up checks (section 3.1) pass, so this is a record gap, not an error. Results and logs are not in git (`results/` is ignored), as for earlier steps.

## 3. Correctness and numbers

### 3.1 `apply()` and `shapley()` against the plan

- **Q.** Sides are taken from the sign of p = x · u (the stored `plus_share` uses the sign of the row mean, which is the same sign). The excess over N // 2 of *all* samples is reflected (x → −x), choosing only non-copies of the larger side by a draw seeded with `20270101 + step`, so Q is the same in every subset. This is the plan's rule. **Gap:** if the pool of non-copies on the larger side is smaller than the excess, `order[:abs(extra)]` silently reflects fewer and the target is missed with no error (my made-up check: 1,732 on the plus side after Q against a target of 1,500, no error). This breaks the project's "fail loudly" rule. **It did not happen in any set that feeds a rise share:** min sets have copy share near 0 (at most 0.0004 in the two seeds redrawn), and a peak set can only run short when copy share exceeds 0.5, which happens only at cell G seed 41's peak (0.52 to 0.57); I redrew those five sets: pool 2,220 to 2,806 against an excess of at most 754, and exactly 5,000 of 10,000 samples on the plus side after Q. Fall sets (copy share 0.50 to 0.61 in all 15 seeds) were not checked; they feed only the fall shares, which decide nothing.
- **P, A, L.** Sides are fixed once after Q and used for all three. P shifts each side's non-copies so their mean is exactly ±m. A scales each side's non-copy x⊥ deviation about that side's x⊥ mean so its mean square per direction (over d − 1 directions, dividing by the count) is 1. L scales each side's p deviation about the side mean so its variance (dividing by count − 1) is 1. The two different divisors are a cosmetic inconsistency (sides have thousands of samples). Each hits its target to 1e-15 on made-up data; copies are unchanged; P, A and L give the same result in all six orders (largest difference 2e-15), because P only moves the means and A and L only scale deviations about the current means.
- **Order and weights.** Every subset is applied in the order Q, P, A, L, as the plan says. The weight |S|! (3 − |S|)! / 4! is the standard Shapley weight for four players; subset keys are built in the same order in both places. Efficiency: shares plus left equal 1 exactly on random inputs and on all 15 seeds (by construction of the formula). "Average over the 24 orders" means orders of *adding* corrections to the set, not orders of applying them; that reading is right.
- **A differs from F-028's stretch.** F-028's "across" used one number per set over both sides, scaling x⊥ about 0, so it also shrank any sideways offset of the blob centres. Here A is per side, about the side's own x⊥ mean, so sideways offsets belong to P. The docstring and plan describe this correctly. The two are therefore not the same measure: A applied alone removes 0.39 to 1.19 of the rise in cells A and B, against 0.16 to 0.84 for F-028's across stretch (cell A seed 23: 0.39 against 0.16). Any text that links the two findings should say so.
- The script's min, peak and fall come from `h2_sample_shape.centres_of`, the same function as F-026 to F-029; cell A and B centres match the undo tables.

### 3.2 Every figure recomputed

All from the three CSVs by `recompute.py`; all match the findings and the .txt tables.

F-030 (cells A and B, 10 seeds): A median 0.940, range 0.484 to 1.368; cell A 0.484 to 1.164, median 0.707; cell B 0.880 to 1.368, median 1.220. A largest in 9 of 10 (cell A seed 24: Q 0.754 against A 0.707). Q median 0.164; cell A 0.224 to 0.754, median 0.400; cell B −0.223 to +0.104, median −0.063. P median −0.115, range −0.540 to +0.266, negative in 8 of 10. L median 0.036, range 0.012 to 0.066. Left median −0.080, range −0.320 to +0.243. Section 6's medians (A 0.94, Q 0.16, L 0.04, P −0.12) match.

F-031 (cell G): A +1.008, +0.350, +0.628, +0.547, +0.612 (median 0.612); Q +0.221, +0.702, +0.543, +0.828, +0.356 (median 0.543); P −0.505, −0.665, −0.311, −0.362, −0.260 (negative 5 of 5); L 0.030 to 0.090; left +0.186, +0.562, +0.107, −0.043, +0.240 (median 0.186). Largest: A, Q, A, Q, A. P negative in 13 of 15 seeds over three cells. Prior: 0.9⁵ + 5 · 0.9⁴ · 0.1 = 0.9185.

### 3.3 Noise

Each share times r is a fixed weighted sum of the 16 five-member rises, so its SE follows exactly from the spread of the members at the min and the peak (treating the five members at a centre as independent; they are checkpoints 1,000 steps apart, so this includes any trend across the centre). The sign of A − Q in W units decides which of the two is larger, and needs no division by r.

| Seed | A share ± SE | Q share ± SE | A − Q (W units) ± SE | z | P(A largest), member bootstrap |
|---|---|---|---|---|---|
| A20 | 0.67 ± 0.06 | 0.40 ± 0.30 | +0.016 ± 0.019 | +0.83 | 0.80 |
| A21 | 0.72 ± 0.03 | 0.64 ± 0.27 | +0.005 ± 0.017 | +0.31 | 0.63 |
| A22 | 1.16 ± 0.05 | 0.22 ± 0.56 | +0.041 ± 0.025 | +1.65 | 0.95 |
| A23 | 0.48 ± 0.07 | 0.38 ± 0.41 | +0.006 ± 0.026 | +0.22 | 0.62 |
| A24 | 0.71 ± 0.06 | 0.75 ± 0.29 | −0.004 ± 0.026 | −0.14 | 0.42 |
| B20 | 1.22 ± 0.04 | −0.06 ± 0.32 | +0.090 ± 0.025 | +3.62 | 1.00 |
| B21 | 0.88 ± 0.06 | 0.07 ± 0.59 | +0.066 ± 0.052 | +1.28 | 0.90 |
| B22 | 1.28 ± 0.10 | −0.22 ± 0.40 | +0.089 ± 0.026 | +3.37 | 1.00 |
| B23 | 1.37 ± 0.07 | −0.22 ± 0.91 | +0.079 ± 0.048 | +1.65 | 0.90 |
| B24 | 1.00 ± 0.05 | 0.10 ± 0.17 | +0.074 ± 0.017 | +4.27 | 1.00 |
| G40 | 1.01 ± 0.07 | 0.22 ± 0.75 | +0.036 ± 0.036 | +0.99 | 0.83 |
| G41 | 0.35 ± 0.01 | 0.70 ± 0.46 | −0.022 ± 0.029 | −0.76 | 0.19 |
| G42 | 0.63 ± 0.04 | 0.54 ± 0.30 | +0.007 ± 0.026 | +0.26 | 0.62 |
| G43 | 0.55 ± 0.05 | 0.83 ± 0.45 | −0.021 ± 0.033 | −0.64 | 0.25 |
| G44 | 0.61 ± 0.09 | 0.36 ± 0.77 | +0.016 ± 0.048 | +0.32 | 0.59 |

Share SEs leave out the error in r itself (r has an SE of 0.011 to 0.045, so each share's true SE is larger). P's SE is 0.04 to 0.15, L's at most 0.01, left's 0.03 to 0.23. The member bootstrap of the shares themselves is unstable (a resample can give a rise near zero), so only its sign-based P(A largest) is shown.

Readings:
- **A's share is precise** (SE 0.01 to 0.10). **Q's share is the noisiest of the four** (SE 0.17 to 0.91), because blob share moves a lot between neighbouring checkpoints: the plus share of a set ranges over 0.39 to 0.60 across the five members of one centre, against a sampling SE of 0.005 for 10,000 samples.
- The A-versus-Q call is within one SE in **9 of the 10 seeds of cells A and G** (only A22 reaches z 1.65) and clear (z above 3) in 3 of 5 cell B seeds, z 1.28 and 1.65 in the other two. So: cell A seed 24's Q label, cell G seeds 41 and 43's Q labels, and the A labels in A20, A21, A23, G40, G42 and G44 are all within noise.
- **The 0.92 prior was not sound.** It assumed each cell G seed has a 0.9 chance of an A label, as if the 9 of 10 step-1 labels were exact and the cells exchangeable. But the step-1 A labels are noise-level in 4 of 5 cell A seeds, and cell A has the same d and n as cell G. Alternatives, all computed from step 1 alone: cell A only (4 of 5), 0.8⁵ + 5 · 0.8⁴ · 0.2 = 0.74; pooled with a uniform prior on the rate (beta-binomial, 9 of 10), 0.79; cell A only with the same, 0.58. The failure is therefore much less surprising than "against 0.92" says. Reading the per-seed bootstrap values for cell G (0.83, 0.19, 0.62, 0.25, 0.59) at face value, 3 of 5 is the most likely count.

### 3.4 Interpretation

- **"Blob position works the other way" is fair as a description of P's share; "the blobs' position error is larger at the min than at the peak" is not what was measured.** P lowers W at the min by more than at the peak in 14 of 15 seeds (exception A23). But at the min copy share is 0 to 0.0004 and P moves every sample, while at the peak copies (0.01 to 0.42 in cell A, 0.14 to 0.32 in cell B, 0.03 to 0.54 in cell G) are left where they are. In the two seeds I redrew, the non-copies' distance from their side's true centre, averaged over the two sides and five members, is 0.60 at the min and 0.54 at the peak (cell A seed 20) and 0.63 against 0.55 (cell G seed 41): about 10% smaller at the peak. P's W gain at the peak, though, is 62% (seed 20) and 42% (seed 41) of its gain at the min; non-copy fraction × offset ratio gives 0.70 × 0.90 = 0.63 and 0.46 × 0.88 = 0.40. So in both seeds **most of P's negative share comes from P having fewer samples to move at the peak**, with a small real drop in the non-copies' position error. Across all 15 seeds the rank correlation of P's share with peak copy share is −0.26 (not significant), so this is shown for two seeds, not all; but the finding's causal sentence should go. (The position error of 0.5 to 0.7, mostly sideways, is large; it is consistent with the F-028 sceptic's note that position dominates W's *level*.) A second, smaller effect: W is not additive, and a shift matters less when the spread is also wrong; with A applied first, P's marginal share turns slightly positive in 3 of 5 cell B seeds, but stays negative in cells A and G except cell A seed 23 (positive with or without A).
- **Q and copies interact at high copy share.** Q's target is half of *all* samples, but only non-copies are reflected. In cell G seed 41's peak (copy share 0.52 to 0.57), Q reflects up to 754 of about 2,800 plus-side non-copies, so it partly repairs the copies' imbalance by moving non-copies. Seed 41 is one of the two Q seeds; seed 43 (peak copy share 0.03) is not affected by this.
- **"Shares above 1 in cell B"**: A's share is 1.00 or above in 4 of 5 cell B seeds (1.00 to 1.37), and A applied alone removes more than the whole rise in 3 of 5 (1.10, 1.14, 1.19). It means the corrected peak is better than the corrected min; the other terms that sum below zero are mostly Q (−0.22 twice) and the part left (−0.22, −0.14), with P between −0.13 and +0.02. It is a valid accounting statement and A's value is precise, but it is not evidence of anything at the min being "worse" in a causal sense. F-030's "mostly P and, in cell B, Q" should be corrected.
- **The part left** is measured fairly precisely (SE 0.03 to 0.23) and is clearly non-zero in some seeds (cell A seed 24 −0.32 ± 0.04; cell G seed 41 +0.56 ± 0.04). "Little is left" is fair for the medians of cells A and B (−0.08), not for every seed. Unplanned and exploratory only: across the 15 seeds the part left rises with peak copy share (rank correlation 0.54, p 0.04); not for citation.
- **What this says about the dip's cause.** It is an accounting of W after sampling: with four corrections fixed in advance, too-narrow spread across the blob axis accounts for a large, precisely measured part of the rise in every cell; blob share accounts for a large but noisy part in the two d = 16 cells; position, with copies left in place, accounts for a negative part; spread along the axis for almost none. It does not show that any of these errors causes the dip, why training produces them, or that the ranking is a property of width (cells A and G share d and n and agree; cell B differs in d and n).

## 4. Replacement wording

### F-030

**Title:** Shared out fairly over every order, too-narrow spread across the blob axis carries a large, precisely measured part of W's rise in cells A and B (median share 0.94); blob share carries a large but noisy part in cell A only; correcting blob position on non-copies makes the rise larger; little is left in the median (H2 cause, breakdown plan step 1)

**Claim** (keep the first sentence and the list, with these changes): replace the A bullet by "**A, spread across: median 0.94** (cell A 0.48 to 1.16, median 0.71; cell B 0.88 to 1.37, median 1.22), SE from members 0.03 to 0.10; the largest of the four in 9 of 10 seeds (cell A seed 24: Q), but in cell A the gap between A and Q is within one SE in 4 of 5 seeds (only seed 22 reaches 1.7 SE); in cell B A is clearly largest (1.3 to 4.3 SE)". Replace the P bullet by "P, blob position: median −0.12 (−0.54 to +0.27; negative in 8 of 10): P lowers W more at the min than at the peak. At the min it moves every sample, at the peak only the non-copies (copy share at the peak 0.01 to 0.42); in a sceptic's redraw of cell A seed 20, the non-copies' position error was only about 10% smaller at the peak, and the copies left in place explain most of the gap." Add after the Q bullet: "(SE from members 0.17 to 0.91, the noisiest of the four: blob share varies a lot between neighbouring checkpoints)".

**Limits** (replace): exploratory; both cells seen before. Per-seed SEs (from the five members at each centre, not counting the error in the rise itself): A 0.03 to 0.10, Q 0.17 to 0.91, P 0.04 to 0.14, left 0.04 to 0.23. A share of 1.00 or above (4 of 5 cell B seeds) means the other terms sum below zero, mostly Q and the part left; it is accounting, not a cause. A here is per side, about each side's own sideways mean, so it is not F-028's one-number stretch (A alone removes 0.39 to 1.19 of the rise, F-028's across stretch 0.16 to 0.84). If fewer non-copies are on the larger side than Q needs, the script reflects fewer without stopping; this did not happen in any min or peak set here. This is an accounting of W after sampling with four corrections chosen in advance, each one number or one shift per side; the Shapley split is one fair way to share a change that does not add up, not the only one. It says which sample errors carry the rise, not why the network makes them. One data family, SGD, width 128.

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-030-F-031.md`): order clean (script `63a30bd` pushed five seconds before step 1, unchanged since); every figure reproduces; `apply()` and `shapley()` match the plan; "position error is larger at the min" is replaced (most of P's negative share is copies left in place); A's lead over Q is within noise in 4 of 5 cell A seeds; cell B's shares above 1 are balanced by Q and the part left, not P.

### F-031

**Title:** The cell G prediction fails: at width 256 the spread across the blob axis has the largest share of W's rise in 3 of 5 seeds (4 needed), blob share in the other 2; in every cell G seed the A-versus-Q order is within noise, and the stated prior of 0.92 was too high (H2 cause, breakdown plan step 3, cell G)

**Claim** (keep, and add at the end): "Per-seed SEs from the five members at each centre: A 0.01 to 0.09, Q 0.30 to 0.77, P 0.07 to 0.15. The gap between A and Q, in W, is within one SE in all five seeds (z +0.99, −0.76, +0.26, −0.64, +0.32)."

**Limits** (replace): the prediction failed by the rule fixed in advance, and that stands. But its stated chance of passing anyway, 0.92, treated the step-1 labels as exact and pooled cell B, where A is clearly largest, with cell A, which has the same d and n as cell G and where A's lead over Q is within noise in 4 of 5 seeds; from cell A alone the chance was 0.74 (0.58 allowing for uncertainty in the rate). So the failure says that with d = 16 and n = 192, A and Q carry similar shares and five members per centre cannot order them per seed; it does not show that width changes the pattern. Read with cells A and B (exploratory): the spread across the axis carries a large, precisely measured share in every cell (medians 0.71, 1.22, 0.61); blob share a large but noisy share in the two d = 16 cells (medians 0.40 and 0.54), about none in cell B (−0.06); correcting blob position on non-copies makes the rise larger in 13 of 15 seeds, mostly because copies are left in place at the peak; the spread along the axis carries little everywhere. In seed 41 the peak's copy share is 0.52 to 0.57, so Q there partly repairs the copies' imbalance by reflecting non-copies, and the part left is 0.56 ± 0.04. This is an accounting of W after sampling with four corrections chosen in advance; it says which sample errors carry the rise, not why the network makes them. One data family, SGD.

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-030-F-031.md`): order clean (prediction `9db8905` pushed nine minutes before the cell G run; script unchanged since `63a30bd`); every figure reproduces; the rule is the plan's; the failure stands, but the A-versus-Q order is within one SE in every cell G seed and the prior of 0.92 overstated the test's power.

### Plan section 9 (replace the last two sentences)

"Step 3 (cell G, confirmation, read once, 1 January 2027): **the prediction does not hold.** A (spread across) has the largest share in 3 of 5 seeds; Q (blob share) in the other 2 (F-031). The stated chance of passing anyway, about 0.92, was too high: it treated the step-1 labels as exact, and from cell A alone (same d and n as cell G) it was about 0.74. In every cell G seed, and in 4 of 5 cell A seeds, the A-versus-Q order is within one standard error. Across the three cells: the spread across carries a large, precisely measured share everywhere; blob share a large but noisy share in cells A and G; correcting blob position on non-copies makes the rise larger, mostly because copies are left in place at the peak; the spread along carries little. Sceptic: passed with changed wording (`sceptic-F-030-F-031.md`)."

## 5. What a committed reader must print before citation

A committed script (for example `scripts/h2_breakdown_read_all.py`, reading only the three CSVs and, for the pool check, redrawing nothing) should print:

1. Per seed: r with its SE; the four shares and the part left; each share's SE in W units divided by r; the largest share.
2. Per seed: A − Q in W units, its SE and z; the member-bootstrap P(A largest).
3. Per cell and pooled over cells A and B: median and range of each share and of the part left; counts of "largest" per correction; count of negative P (8 of 10, 5 of 5, 13 of 15).
4. Per seed: peak copy share; P alone's W gain at the min and at the peak; A alone's share beside F-028's across-only share for the same seed.
5. Plus share range over the members of each centre (why Q is noisy).
6. The prior arithmetic: 0.9185 (as stated), 0.737 (cell A only), 0.786 (beta-binomial pooled), 0.576 (beta-binomial cell A only).
7. The Q pool check: because the CSV has no per-side copy counts, either add a check to the script that stops when the pool is short (a script change, needs its own decision), or print the bound "copy share ≤ 0.5, so the pool is enough" per min and peak set and name the sets that need a redraw (only cell G seed 41's peak, which the sceptic redrew: pool 2,220 to 2,806 against an excess of at most 754).
8. The non-copies' position error at the min and the peak, if the P wording above is cited beyond the two redrawn seeds; this needs a redraw (about 1.5 to 3 minutes per seed), so either run it for all 15 seeds under its own yes or cite it as two seeds only.
