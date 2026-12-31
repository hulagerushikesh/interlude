# H2 cause, read in the samples: what is wrong with the samples at the top of the dip?

Research track, 31 December 2026. **Status: approved 31 December 2026, binding (owner: "Approve, run step 1"; D-051).** `scripts/h2_sample_shape.py` was written and pushed before step 1; its `--check-only` on cell A seed 20 reproduced all 15 sets exactly and printed no measure, and its cell G centres (from `h2_dense_read.py`, no set drawn) are min 10,000 to 20,000, peak 25,000 to 55,000, fall 55,000 or 60,000. Before this plan only a timing pass was run (scratch, saves nothing): one no-swap sample set each for cell A seed 20 at 20,126 and cell G seed 40 at 30,000, both reproducing their stored W and copy share exactly; no new measure was printed.

Owner, 31 December 2026: "Lay out options", then "Write that plan".

## 1. Why

The dip is measured in the samples: W, the sliced Wasserstein distance from the network's samples to the true distribution (lower is better), rises and then falls back before copying sets in. The swap studies (F-019 to F-023) could not separate the dip from ordinary checkpoint differences, and the network's stored errors at fixed points show no level that rises and falls with it (F-024, F-025). This plan looks at the samples directly and asks **in what way they are wrong at the peak**: the share each blob gets, where the blobs sit, how wide they are, and how many samples land between them.

The data are two equal round blobs of unit spread at +m and −m, m = (1, …, 1) in d dimensions. Every sample x splits into two parts that the true distribution fixes exactly:

- its position along the blob axis, p = x · m / √d (true: half the samples near +√d, half near −√d, each with spread 1);
- the rest, x⊥ = x − p m / √d (true: centred at 0 with spread 1 in each of the other d − 1 directions).

## 2. What has been seen already

- The W curves, centres, min, peak and fall of cells A, B and D, and their score errors (F-004, F-005, F-015, F-024, F-025).
- The share of samples on the + blob at the min, peak and fall of cells A and B (F-019, F-020), and at the min and peak members of cell D (the swap CSVs). Nothing else about the shape of the samples has been read.
- Cell G (width 256, d = 16, n = 192, seeds 40 to 44, its own denser centres; F-018): only its W curve and its frozen dip read. Never used for any cause question.

## 3. Design

**Samples.** For each seed, the five member checkpoints of the min, the peak and the fall centre (the first centre after the peak with copy share at least 0.5, as in `H2_ERROR_PLAN.md`), 15 sets of 10,000 samples per seed, each drawn with the network alone from its stored start. Each set must equal its stored W and copy share exactly, or the script stops and nothing is read. Centres, min and peak come from the frozen readers' own code: `h2_confirm_read.py` for cells A and B, `h2_dense_read.py` (`read_cell` on its fixed dense centres) for cell G.

**Five measures, each written as a distance from its true value** (so a larger number is always worse):

| | Measure | True value |
|---|---|---|
| M1 | blob imbalance: \|share with p > 0 − 0.5\| | 0 |
| M2 | blob position: \|mean of \|p\| − √d\| | 0 |
| M3 | spread along the axis: \|variance of \|p\| − 1\| | 0 |
| M4 | spread across the axis: \|mean of \|x⊥\|² / (d − 1) − 1\| | 0 |
| M5 | samples between the blobs: share with \|p\| < √d / 2, minus its true share | 0 |

(M5's true share is P(\|p\| < √d/2) for the true mixture, computed exactly in the script; it is about 0.023 at d = 16 and 0.007 at d = 24.) Each measure is averaged over the five members, like W.

**The test, the same as F-025's:** a measure **follows the dip** in a seed if it is worse at the peak than at the min (up > 0) and better at the fall than at the peak (down < 0).

**Reported, deciding nothing:** each measure's signed value (not only its distance from the truth), so it says *which way* it is wrong (for example too narrow or too wide); the same five measures on the samples that are not copies; W of each part (W of p alone, of x⊥ alone) next to W.

## 4. Order

- **Step 1, exploratory: cells A and B** (seeds 20 to 24). Seen for the dip, the swaps and the errors; the sample shapes beyond the blob share are unseen. One exploratory finding.
- **Step 2, fix the prediction.** From step 1 alone: if a measure follows the dip in at least 8 of the 10 seeds, it is named, and the prediction is that it follows the dip in at least 4 of 5 cell G seeds. If two do, both are named and each is predicted. If none does, the prediction is "no single measure": none follows the dip in 4 or more of the 5 cell G seeds. Written into section 6 and pushed **before** any cell G set is drawn for this question.
- **Step 3, confirmation: cell G** (seeds 40 to 44). Read once by the rule.

All five cell G seeds count. Before writing section 6 the research session checks the trend trap that hit F-025: if the named measure moves one way through the min, peak and fall in most seeds of a cell, the prediction is reported as nearly certain to fail, not as a test.

## 5. Cost and laptop

| Step | Sets | Time per set (timing pass) | Time |
|---|---|---|---|
| 1, cells A and B | 10 seeds × 15 = 150 | about 10.5 s | **about 30 minutes** |
| 3, cell G | 5 seeds × 15 = 75 | about 27 s (width 256) | **about 35 minutes** |

Memory under 1 GB. One job at a time, nice 10, the heat and load guard as before. Each step is near or over 30 minutes of steady load, so **each is asked for separately**; the laptop gets warm while it runs. A new `scripts/h2_sample_shape.py` (built from `h2_cause_mean.py`'s pieces, imported, not changed) is written with this plan's approval, checked on one seed with no measure printed, and pushed before step 1; the rule is applied by the same script with `--rule`.

## 6. The prediction for cell G

Written 31 December 2026 from step 1 alone (F-026, exploratory), before any cell G set was drawn for this question (only centres were read, no set). **Named measure: M4, the spread across the blob axis.** In step 1 it followed the dip in 9 of 10 seeds (cell A 4 of 5, cell B 5 of 5); no other measure reached 8 of 10 (M1 7, M3 6, M2 1, M5 0).

Trend check (section 4): on all samples M4 is not monotone through min, peak and fall in 9 of 10 seeds, so the test can fail. On the samples that are not copies it is monotone (still worsening at the fall) in 9 of 10, so a pass in cell G rests on the copies bringing the spread back by the fall; cell G copies earlier (width 256), so this is a real risk, not a formality.

**Prediction for cell G** (width 256, d = 16, n = 192, seeds 40 to 44, centres of `h2_dense_read.py`), read once: M4 follows the dip in at least 4 of 5 seeds. The command: `uv run python scripts/h2_sample_shape.py configs/h2_dense_w256_d16_n192.yaml --seeds 40 41 42 43 44 --dense --rule --named M4 --out results/tables/h2/shape_w256_dense`; the script is unchanged since 5cda9b5.

## 7. What this would and would not show

- **Would:** in what way the samples are wrong at the top of the dip, on a cell never used for any cause question.
- **Would not:** why training produces that. Showing why needs a training change (hours to days per run, its own plan).
- **Limits that stay:** the fall centre is where copying reaches half the samples, so "down" mixes recovery with copying onset (the measures on non-copies are reported for that reason); five measures fixed in advance can miss a shape none of them sees; one data family, SGD.

## 8. What would change this plan

- A no-swap set does not reproduce its stored row: stop and report; nothing is read.
- The script's min or peak differs from the frozen reader's: stop and report.
- The owner asks for other measures or another cell before step 1: change this file first.

## 9. Result

Step 1 (cells A and B, exploratory): F-026. Step 3 (cell G, confirmation, read once, 31 December 2026): **the prediction holds**, M4 follows the dip in 5 of 5 seeds (F-027). What is confirmed is that the samples shrink from the min to the peak (15 of 15 seeds over three cells, along and across the axis); the partial return at the fall is the copies, and the pass was likely (about 0.8 to 0.9) given cells A and B. Sceptic: passed with changed wording (`sceptic-F-026-F-027.md`).
