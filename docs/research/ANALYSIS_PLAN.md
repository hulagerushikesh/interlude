# Analysis plan: confirmation C1 of the two training clocks

Research track. Drafted 24 November 2026. **Status: approved 25 November 2026, binding.** The owner replied "you can run now - I'm going to office so will keep laptop plugged in at home" to the ask "Do you approve the pass test and the seed-10 overnight run (about 10 hours)?". It became binding at that approval, and from then on nothing in sections 3 to 7 may change once the first confirmation run (seed 10) has started (CLAUDE.md, integrity rules; spec section 4.5). The pilot in section 2 may run before approval, because it fixes only run lengths and checkpoint spacing, never a reading rule or a pass condition.

Labels: *(measured)* read by a script in `scripts/` from stored runs; *(derived)* worked out here; *(cited)* from the spec or the source paper with the section given; *(decided)* a choice made in this plan.

Why this exists: R2 found that copying starts later in proportion to n (slope 1.08, range 1.00 to 1.14) but that the good-samples time τ_gen could not be pinned down, because its reading depended on a tolerance that shrinks with n (`G1_OPTIONS.md`, sections 4a and 4b). All of R2 is exploratory. The owner chose option C, a confirmation (D-025).

---

## 1. What is being tested

The source paper's claim *(cited, Bonnaire et al. arXiv 2505.17638 v2, section 2 and Fig. 9)*: when training on n points, the step τ_mem where copying starts grows in proportion to n, and the step τ_gen where good new samples appear does not depend on n.

Tested here in kind, on settings R2 never used *(decided; spec section 4.5 asks for new seeds and at least one new n and d)*:
- **Dimension d = 16** (R2 used 8). Same data family: two equal blobs at ±(1, …, 1), spread 1 (eq. 23).
- **Sizes n = 192, 384, 768, 1,536** (R2 used 256 to 2,048). Still a factor of 8 end to end, none shared with R2.
- **Seeds 10, 11, 12, 13, 14** (R2 used 0 to 4; the pilot uses 100).
- Network, optimiser, sampler, sample count and copy rule exactly as R2 (`configs/c1_pilot_d16_n384.yaml` shows them).

## 2. Pilot (exploratory, never part of the reading)

One run: d = 16, n = 384, seed 100, `configs/c1_pilot_d16_n384.yaml`. Planner estimate about 115 minutes, based on d = 8 speeds *(measured by the planner)*. Its checkpoints are dense early (every 100 steps to 3,000, every 200 to 6,000), every 1,000 to 15,000, then groups of five around the R2 grid to 300,000.

It fixes three things, by these mechanical rules *(decided now, before it runs)*:
1. **Run length.** Let m be the high end of the pilot's τ_mem bracket (D-014). Each confirmation run at size n continues the grid (centres ×1.35 apart, as R2) up to the first centre at or above 2.5 · m · n / 384, which leaves room for copying to come later than proportional and still be held for two more groups.
2. **Early spacing.** Let c be the pilot's primary τ_gen reading (section 4). If c ≤ 1,500 steps, the confirmation runs use the pilot's early checkpoints. If c is later, every early step is multiplied by ⌈c / 1,500⌉.
3. **Stop rule.** If the pilot shows no copying by 300,000 steps, or its τ_gen reading is undefined, no confirmation run starts; the plan is revised and shown to the owner again.

The pilot's own times are reported in `R2_DESIGN.md` style but are not used in any slope.

**Pilot result (ran 24 Nov, 22:06 to 23:51; exploratory; `scripts/c1_read_pilot.py`).** All 104 checkpoints stored; memory peak 1.2 GB, no heat slowdown *(measured)*.
- τ_mem (D-014, group centres): (66,872, 90,286] steps, τ_mem/n about 175 to 235, close to R2's d = 8 run at n = 512, also (66,872, 90,286] *(measured)*.
- τ_gen, primary (three quarters of the fall): **1,054 steps**. S = 3.06, P = 0.144 from 5 grid groups before copying, threshold 0.310. Beside it: half the fall 689, nine tenths 1,343, S/4 638, S/8 1,004; on the 200-apart checkpoints only, three quarters gives 1,071 *(measured)*.
- Seen in passing, not part of any rule: group-mean W reaches about 0.11 near 9,000 to 10,000 steps, then drifts up to about 0.20 by 90,000, before and while copying starts *(measured)*.
- Rule 2.3: copying by 90,286 and τ_gen defined, so the confirmation may go ahead.
- Rule 2.1 (m = 90,286): last grid centre 121,898 (n = 192), 300,000 (384), 546,853 (768), 996,829 (1,536), the grid continued as round(1,000 · 300^(k/19)).
- Rule 2.2: c = 1,054 ≤ 1,500, so the early checkpoints are the pilot's.
- Planner estimates for seed 10: about 99 minutes, 2.0, 2.5 and 4.0 hours, about 10 hours per seed. The pilot took 105 minutes against an estimate of 116.
- For `c1_read.py`: the pilot's dense early checkpoints also complete some groups of five 1,000 apart centred 2,200 to 4,000 (every 200). `r2_read_groups.py` counts them as centres. They do not move τ_mem or P here, but `c1_read.py` should use R2's centres (3,000 to 13,000 every 1,000, then the grid) so its groups match R2's.

## 3. Runs

One run per (n, seed), 20 in all, each with the pilot's layout (dense early part plus grouped grid). A single run replaces R2's early-plus-grouped pair, which retraced the same training anyway (R2's retrace check gave a W difference of 0 at every shared step, *measured*).

Configs `configs/c1_d16_n{192,384,768,1536}.yaml`, labelled `run_kind: confirmation`, written after the pilot by rule 2.1 and 2.2 and shown to the owner with the planner's estimate before any run.

## 4. How each time is read *(decided)*

**τ_mem (unchanged from R2, D-014 on group centres, D-023).** The first group centre whose copy share is clearly above chance and stays so for two more centres, as a bracket.

**τ_gen, primary: "three quarters of the fall".** Read on single checkpoints of the dense early part, with no tolerance.
- S = W at step 200 (as in the exploration, `scripts/r2_drop_time.py`).
- P = mean group W over the grid centres from 20,126 on, before the τ_mem bracket (as D-024). At least two such groups are needed; otherwise τ_gen is undefined for that run.
- Threshold: the point three quarters of the way from S down to P on a log scale, exp(log P + ¼ (log S − log P)).
- τ_gen is the first checkpoint whose W is at or below the threshold and stays there for the next two checkpoints, placed between it and the checkpoint before by straight-line interpolation of log W. One number, not a bracket.

Why this reading *(derived from the exploration, and stated plainly)*: the R2 curves fall from W ≈ 2 to near their level in about 1,000 steps, a fall many times larger than the checkpoint wobble (D-023 tolerances 0.02 to 0.08, *measured*), so a point on the fall can be read without any tolerance. Readings closer to the level run into the wobble (nine tenths of the fall never held at seed 1, n = 512); readings near the start (half the fall) sit within the first three checkpoints. Of the fractions tried (one half, three quarters, nine tenths), three quarters is the furthest that was readable at every R2 seed and n. Because it is a fraction of each run's own fall, it does not depend on the scale of W, which changes with d.

**Reported beside it, not deciding:** half the fall; S/4 ("fallen four times"); the D-024 tolerance reading; τ_mem / τ_gen.

On the R2 runs (exploratory, d = 8, `scripts/r2_drop_time.py`), the primary reading gives a slope of 0.15, range 0.04 to 0.29; half the fall 0.05 (0.02 to 0.07); S/4 −0.05 (−0.09 to −0.01) *(measured)*.

## 5. Pass conditions *(decided; needs the owner's approval because it departs from R2's rule)*

Fit log τ against log n over all 20 runs: τ_gen through its single values, τ_mem through bracket middles √(low · high). 95% ranges from 1,000 resamples of whole seeds (generator seed 0). The τ_mem − τ_gen slope difference uses the same resamples.

C1 confirms the claim **in kind** if all three hold:
1. the τ_mem slope's range lies above 0.5;
2. the τ_gen slope's range lies inside −0.5 to 0.5;
3. the range of (τ_mem slope − τ_gen slope) lies above 0.5.

**Reported, not deciding:** whether the τ_gen range lies inside −0.25 to 0.25 (τ_gen changes by at most 1.7 times over the 8-fold range of n), and whether it contains 0.

**What changed from R2, and why.** R2 also asked that the τ_gen range contain 0. The exploration showed that test measures precision, not the claim: precise readings of the same curves give ranges like 0.02 to 0.07 and −0.09 to −0.01, both small, on opposite sides of 0, and both "fail" *(measured, section 4)*. So a slope can only "contain 0" when it is measured loosely. Condition 2 instead asks the question G1 meant: does τ_gen grow more like n^0 than like n^1? The boundary 0.5 is the midpoint between the two claims and was R2's own dividing line, not a number fitted to the data. This change is made after seeing exploratory data, on data not yet collected, which is what section 4.5 of the spec allows; it is recorded in D-025.

**Expected result** *(derived from R2, d = 8)*: conditions 1 to 3 pass; the strict ±0.25 report is uncertain (R2's high end was 0.29).

**Meaning of a failure.** If condition 1 fails, copying does not grow with n at d = 16 and the harness or the claim is wrong there. If 2 or 3 fails, τ_gen grows comparably to n at d = 16, against the paper. Either result is reported as it comes, in `FINDINGS.md`.

## 6. Missing or broken runs *(decided)*

- A run that crashes is resumed from its stored checkpoints (runs are resumable). A run that cannot finish is recorded as failed. No seed is replaced or added.
- An open τ_mem bracket ("later than") or an undefined τ_gen at any (n, seed): the slope for that clock is not fitted, and C1 does not confirm. All values are still reported.
- Every seed and every run is reported, whatever it shows.

## 7. Code fixed before seed 10

`scripts/c1_read.py`, written and checked after the pilot: it reproduces the `scripts/r2_drop_time.py` numbers on the R2 runs before it reads anything new, and it is not changed once seed 10 starts. Its output, unedited, goes into `FINDINGS.md`.

**Check (25 Nov, `uv run python scripts/c1_read.py --check-r2`)** *(measured)*: on the R2 runs (d = 8, seeds 0 to 4) it gives three quarters of the fall 0.15 (0.04 to 0.29), half the fall 0.05 (0.02 to 0.07), S/4 −0.05 (−0.09 to −0.01), the same as `r2_drop_time.py`, and τ_mem 1.08 (1.00 to 1.14), the same as `r2_slopes.py`. τ_mem − τ_gen: 0.93 (0.73 to 1.09). The pass-condition branch was exercised once on a throwaway copy pointed at the R2 runs: conditions 1 to 3 pass there, the strict ±0.25 report says no, and "contains 0" says no, as section 5 expected. With no C1 runs stored it reports every run as missing and gives no verdict. Lint and types pass. The script is frozen from the start of seed 10.

## 8. Cost and laptop *(derived; refined after the pilot)*

- Pilot: about 2 hours, one evening.
- Confirmation: 20 runs. At R2's pace, roughly 8 to 10 hours per seed, so about 40 to 50 hours: five or six nights, one seed per night, run one at a time with the pause guard and the laptop watch. The planner's estimate for each seed is shown before it runs, and each night's batch is asked for once.
- Memory: R2 peaked at 1.3 GB *(measured)*; d = 16 adds little. Stop and ask if any run passes 3 GB.

## 9. What C1 cannot show

- One synthetic data family, one network, the smooth ODE sampler (the source adds noise at each step, appendix B). A pass is "in kind" for this harness only.
- The τ_gen reading was chosen on R2 data. A pass shows it holds on fresh d, n and seeds; it does not show this reading is the only sensible one.
- Five seeds give a coarse range (126 distinct resamples).
