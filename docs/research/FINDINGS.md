# Findings

Every number or figure used in a note, the paper or the site has an entry here. Only findings with status "sceptic-passed" may become "published". Withdrawn findings stay in the file with the reason.

"Replicated" means the recorded command was re-run from a clean checkout and gave the same result.

## Entry format

```
## F-000  Short title
Status: proposed | replicated | sceptic-passed | sceptic-failed | published | withdrawn
Kind: exploratory | confirmation | derivation
Claim: one sentence, with the number, its spread across seeds, and the settings.
Evidence: command, config path, seeds, git commit, script path, output path.
Limits: what this does not show.
Sceptic: verdict, date, reason.
```

## F-001  Exact copying score returns training points; exact true score does not (reproduction R1)
Status: proposed
Kind: exploratory
Claim: Sampling two equal unit-variance blobs at ±(1, …, 1) with the probability-flow ODE, n = 64 training points, 2,000 samples per score, copy test k = 1/3: in d = 8 the copying score gave copy share 1.0000 on all 3 seeds (every sample within 1.2×10⁻⁷ of a training point, all 64 training points reached), while the true score gave 0.0000 to 0.0005, the same as fresh draws from the data (0.0000 to 0.0005). In d = 2 the copying score gave 0.9965 to 1.0000, the true score 0.0785 to 0.0985, and fresh draws 0.0960 to 0.1025, so in 2 dimensions about 1 point in 10 passes the copy test by chance.
Evidence: `uv run python scripts/r1_exact_scores.py run configs/r1.yaml`, then `... table configs/r1.yaml`; seeds 0, 1, 2; run on library code at commit 28d9c77; the script and config were added in the same commit as this entry; output `results/r1/r1/d{2,8}_seed{0,1,2}.json`. Run time 11 s, memory 0.3 GB.
Limits: no trained network, so this checks the formulas and the sampler, not learning. The sampler is the deterministic ODE, not the stochastic one of Bonnaire et al. Small n and three seeds only. In d = 8 the measured chance rate (up to 1 in 2,000) is above the k^d guide (about 1 in 6,600), which is why D-013 measures the baseline instead of using the formula; with 2,000 draws, rates this small are poorly resolved.
Sceptic: not yet.

## F-002  Copying starts later in proportion to n; good samples barely wait for n (confirmation C1, d = 16)
Status: sceptic-passed
Kind: confirmation
Claim: Two equal unit-variance blobs at ±(1, …, 1) in d = 16, n = 192, 384, 768, 1,536, seeds 10 to 14 (20 runs, all complete), read by the frozen rules of `ANALYSIS_PLAN.md` sections 4 and 5: the step where copying starts, τ_mem, grows with slope 1.20 against n on log scales (95% range 1.15 to 1.26), while the step where good new samples appear, τ_gen (three quarters of the fall), has slope 0.07 (−0.01 to 0.12); their difference is 1.14 (1.03 to 1.24). All three pass conditions hold, so C1 confirms the claim of Bonnaire et al. (arXiv 2505.17638 v2, section 2 and Fig. 9) in kind. Reported, not deciding: the τ_gen range lies inside −0.25 to 0.25 and contains 0. Across the 20 runs τ_gen lies between 932 and 1,306 steps, and τ_mem / τ_gen between 24 and 435. τ_gen is nearly flat, not exactly flat: its mean over seeds rises from 1,031 steps at n = 192 to 1,182 at n = 1,536, 1.15 times over the 8-fold range, and rises at every step in n in 4 of 5 seeds (all but seed 11). The τ_mem range 1.15 to 1.26 comes from resampling seeds only; if each copying time may sit anywhere in its bracket (grid ×1.35), the pooled slope lies between 1.03 and 1.38, still consistent with proportional, but less precise than the range alone suggests. Per-seed slopes: τ_mem 1.13 to 1.26 in all five seeds, τ_gen −0.08 to 0.15. These three readings come from `scripts/c1_sceptic_checks.py`, written after the verdict; they do not decide anything.
Evidence: `uv run python scripts/c1_read.py --seeds 10 11 12 13 14`; configs `configs/c1_d16_n{192,384,768,1536}.yaml` (`run_kind: confirmation`); checkpoints `results/checkpoints/c1-d16-n{n}-{hash}-s{seed}/`, 89, 104, 114 and 124 per run as planned; output saved unedited to `results/tables/c1/c1_read_seeds10-14.txt` and copied below. Code: the runs and the reading used an uncommitted working tree on top of commit 26e4ffa, with `scripts/c1_read.py` sha256 f780375b…dec00c3, last changed 25 Nov 08:48, before the first seed-10 checkpoint at 08:57. Committed afterwards on 27 Nov on branch `research/r2-c1`: loss change 0741c60, R2 scripts eb6907e, C1 plan, configs and reading 8210702, the reading byte-for-byte the same (same sha256). Runs 25 to 27 Nov 2026 on the laptop, one at a time; seed 13 n = 192 and seed 14 n = 768 were stopped by the owner and resumed from stored checkpoints (plan section 6), each redoing the one checkpoint being written at the stop. Reading run time 3 s.
Limits: one synthetic data family, one network, the deterministic ODE sampler (the source adds noise at each step, appendix B), so "in kind" holds for this harness only. Four sizes over a factor of 8, one dimension; nothing here about other d or real data. The τ_gen reading was chosen on the exploratory R2 data; this shows it holds on fresh d, n and seeds, not that it is the only sensible reading. Five seeds give a coarse range (126 distinct resamples). τ_mem is a bracket, fitted through bracket middles; at n = 1,536 seeds 12 and 14 sit one bracket earlier than seeds 10, 11 and 13. Pass condition 2 replaced R2's "contains 0" test after seeing exploratory data (D-025), before any C1 run.
Sceptic: passed, 27 November 2026, fresh sceptic session. The recorded command regenerates the output byte for byte at 8210702; every seed shows the effect; 36 exact-formula tests and the full suite pass; the slope gap (about 1.1) is far larger than the spread of per-seed slopes; the plan's rules were written on 24 Nov by 21:58, before the pilot, and neither the plan's rules nor the reading changed after the first seed-10 checkpoint (25 Nov 08:57), shown by session logs and file times, since the plan was committed only on 27 Nov. Wording tightened after the pass: τ_gen "barely" rather than "does not" wait, and the bracket-width range for τ_mem added. Untested (checks 5 and 6): other sampler, noise schedule, optimiser, model size, data kind or dimension. Not provable: the exact bytes of the training code at run time (uncommitted tree on 26e4ffa; no edits seen after seed 10 started).

Output of the reading, unedited:

```
runs: n = 192, 384, 768, 1536; seeds 10, 11, 12, 13, 14
  seed 10 n   192: tau_mem (27,172, 36,686]  tau_gen 995  (S 3.051, P 0.1797)  tau_mem/tau_gen 32
      beside: half 666  S/4 658  D-024 (1,600, 1,800]
  seed 10 n   384: tau_mem (66,872, 90,286]  tau_gen 999  (S 3.201, P 0.1474)  tau_mem/tau_gen 78
      beside: half 664  S/4 628  D-024 (1,600, 1,800]
  seed 10 n   768: tau_mem (121,898, 164,578]  tau_gen 1,081  (S 3.015, P 0.1044)  tau_mem/tau_gen 131
      beside: half 702  S/4 620  D-024 (1,600, 1,800]
  seed 10 n  1536: tau_mem (405,038, 546,853]  tau_gen 1,148  (S 3.013, P 0.0866)  tau_mem/tau_gen 410
      beside: half 744  S/4 625  D-024 (1,600, 1,800]
  seed 11 n   192: tau_mem (27,172, 36,686]  tau_gen 1,306  (S 2.935, P 0.1511)  tau_mem/tau_gen 24
      beside: half 744  S/4 690  D-024 (1,800, 2,000]
  seed 11 n   384: tau_mem (66,872, 90,286]  tau_gen 1,073  (S 2.786, P 0.1282)  tau_mem/tau_gen 72
      beside: half 750  S/4 694  D-024 (1,400, 1,600]
  seed 11 n   768: tau_mem (121,898, 164,578]  tau_gen 1,076  (S 2.949, P 0.0977)  tau_mem/tau_gen 132
      beside: half 748  S/4 637  D-024 (1,600, 1,800]
  seed 11 n  1536: tau_mem (405,038, 546,853]  tau_gen 1,082  (S 2.842, P 0.0895)  tau_mem/tau_gen 435
      beside: half 779  S/4 644  D-024 (1,400, 1,600]
  seed 12 n   192: tau_mem (27,172, 36,686]  tau_gen 952  (S 2.725, P 0.1928)  tau_mem/tau_gen 33
      beside: half 646  S/4 673  D-024 (1,200, 1,400]
  seed 12 n   384: tau_mem (66,872, 90,286]  tau_gen 1,025  (S 2.826, P 0.1375)  tau_mem/tau_gen 76
      beside: half 685  S/4 641  D-024 (1,400, 1,600]
  seed 12 n   768: tau_mem (121,898, 164,578]  tau_gen 1,052  (S 2.887, P 0.1097)  tau_mem/tau_gen 135
      beside: half 702  S/4 610  D-024 (2,000, 2,200]
  seed 12 n  1536: tau_mem (300,000, 405,038]  tau_gen 1,202  (S 2.801, P 0.0833)  tau_mem/tau_gen 290
      beside: half 758  S/4 614  D-024 (1,800, 2,000]
  seed 13 n   192: tau_mem (27,172, 36,686]  tau_gen 968  (S 2.802, P 0.2015)  tau_mem/tau_gen 33
      beside: half 714  S/4 733  D-024 (1,400, 1,600]
  seed 13 n   384: tau_mem (66,872, 90,286]  tau_gen 1,018  (S 2.838, P 0.1585)  tau_mem/tau_gen 76
      beside: half 714  S/4 697  D-024 (1,400, 1,600]
  seed 13 n   768: tau_mem (121,898, 164,578]  tau_gen 1,143  (S 2.888, P 0.1026)  tau_mem/tau_gen 124
      beside: half 757  S/4 668  D-024 (1,600, 1,800]
  seed 13 n  1536: tau_mem (405,038, 546,853]  tau_gen 1,170  (S 2.826, P 0.0922)  tau_mem/tau_gen 402
      beside: half 775  S/4 677  D-024 (1,600, 1,800]
  seed 14 n   192: tau_mem (27,172, 36,686]  tau_gen 932  (S 3.096, P 0.1987)  tau_mem/tau_gen 34
      beside: half 676  S/4 680  D-024 (1,400, 1,600]
  seed 14 n   384: tau_mem (66,872, 90,286]  tau_gen 1,129  (S 3.237, P 0.1325)  tau_mem/tau_gen 69
      beside: half 724  S/4 657  D-024 (2,000, 2,200]
  seed 14 n   768: tau_mem (121,898, 164,578]  tau_gen 1,145  (S 2.954, P 0.1022)  tau_mem/tau_gen 124
      beside: half 774  S/4 687  D-024 (1,600, 1,800]
  seed 14 n  1536: tau_mem (300,000, 405,038]  tau_gen 1,306  (S 3.016, P 0.0748)  tau_mem/tau_gen 267
      beside: half 798  S/4 665  D-024 (1,800, 2,000]
slopes of log tau against log n
  tau_mem                    1.20   95% range 1.15 to 1.26
  tau_gen (three quarters)   0.07   95% range -0.01 to 0.12
  half the fall              0.05   95% range 0.04 to 0.07
  S/4                        -0.03   95% range -0.04 to -0.02
  tau_mem - tau_gen          1.14   95% range 1.03 to 1.24
pass conditions (ANALYSIS_PLAN.md, section 5)
  1. tau_mem range above 0.5:              PASS
  2. tau_gen range inside -0.5 to 0.5:     PASS
  3. difference range above 0.5:           PASS
  C1 CONFIRMS the claim in kind
reported, not deciding:
  tau_gen range inside -0.25 to 0.25: yes
  tau_gen range contains 0: yes
```

## F-003  No one-knob smoothing of the training set describes the network in the window better than a mix of the true and copying scores (H1, stage 1)
Status: proposed
Kind: exploratory
Claim: Two equal unit-variance blobs at ±(1, …, 1) in d = 8, n = 256, 512, 1,024, 2,048, seeds 0 to 4 (20 stored R2 runs), on noised fresh points, in the noise band of D-028 and between each run's τ_gen and τ_mem: the mean unexplained share of (network − true score) is 0.826, 0.866, 0.889, 0.901 for the baseline (a fitted mix of the true and copying scores; 0 explains all, 1 nothing). Blurring the training set leaves 1.42 to 2.77, smoothing the copying score over positions 5,341 to 16,124, and tempering its weights 6,934 to 24,096: each worse than the baseline in all 20 runs. A fitted K-component mixture leaves 0.793, 0.870, 0.910, 0.933: better than the baseline in 5, 2, 1 and 1 of 5 seeds, and on average only at n = 256.
Evidence: `uv run python scripts/h1_read_stop.py --seeds 0 1 2 3 4` and `uv run python scripts/h1_read_stage1.py --seeds 0 1 2 3 4`, commit 2cc7948; tables made by `scripts/h1_pilot.py`, `h1_family4.py`, `h1_family3.py` and `h1_family2.py` (seed 0, n = 256 with 42 widths and 64 draws; the other 19 with `--coarse --draws 32`) from configs `configs/r2_stage2g_n{256,512,1024,2048}.yaml`; output `results/tables/h1/stop_read_seeds0-4.txt` and `stage1_read_seeds0-4.txt`. Families 2 and 3 equal the stored copying score at h = 0 and T = 1 in every cell.
Limits: exploratory: the reading rules were written after per-seed summaries had been seen. The n = 256 win is not robust (it disappears when checkpoints count by log step, 0.817 against 0.814, or at band share 0.2, 0.836 against 0.788), and at band share 0.05 the mixture also wins narrowly at n = 512. The baseline is given the true score, which the families are not, so it is a hard comparison by design. It leaves over 80% unexplained itself, so most of what the network does differently from the true score is described by none of the five. One data family, one network, one dimension.
Sceptic: not yet.

## F-004  Quality dips and then settles at the copying level, on new seeds, at d = 16, n = 192 (H2 confirmation, cell A)
Status: sceptic-passed
Kind: confirmation
Claim: Two equal unit-variance blobs at ±(1, …, 1) in d = 16, n = 192, seeds 20 to 24 (5 new runs from scratch to step 2,455,267, all complete), read once by the rules frozen in `H2_CONFIRM_PLAN.md` section 5: **P2a holds in 5 of 5 runs and P2b in 5 of 5.** From centre 20,126 on, W rises by 0.043 to 0.076 against a seed spread S = 0.0268, peaks at 36,686 (seed 23), 49,530 (seeds 21, 24), 66,872 (seed 20) or 90,286 (seed 22), then falls by 0.072 to 0.094 against max(S, tol), tol 0.035 to 0.041. Copying saturates at 1,345,845 (seeds 20, 21, 24) or 1,817,061 (seeds 22, 23), with copy share 0.921 to 0.934 at the last centre; the mean W of the last two centres ends 0.006 to 0.017 above the copying floor (within tol) and 0.082 to 0.105 above the perfect-sample level. Reported, not deciding (P2c): where W first exceeds its earlier minimum by S (25,000 to 40,000 steps), ρ is 0.02 to 0.10 and the copy share above chance 0.000 to 0.021; at the peak ρ is 0.09 to 0.23 and the copy share above chance 0.015 to 0.433. By the verdict table (section 6) this is the cell A half only; the final H2 verdict waits for cell B.
Evidence: `uv run python scripts/h2_confirm_read.py configs/h2_conf_d16_n192.yaml --seeds 20 21 22 23 24`; runs `uv run interlude run configs/h2_conf_d16_n192.yaml --seed <s> --approve-long-run`, seeds 20 to 24; plan, reader and config at commit 214bcf6, unchanged since; output `results/tables/h2/conf_d16_n192_seeds20-24.txt`; logs `results/logs/h2_conf_d16_n192_seed{20_resume,21,22,23,24}.log` and `..._guard{2,3,4}.log`.
Limits: one cell, and it was chosen because the exploratory runs there (seeds 10 to 14) already showed the dip, so this shows the result repeats on new seeds, not that it holds elsewhere. d = 16 is outside H2's grid, so it does not settle H2's stop condition. "Settles at the floor" means within the run's own wobble (about 0.035 to 0.041), not exactly. P2c fits only in part: at the peak up to 43% of samples are already copies in seed 22, so the rise and the start of copying overlap. One data family, one small network, one optimiser (SGD), one sampler (ODE); W is one measure of quality. It does not explain why d = 8, n = 256 shows no dip.
Sceptic: passed, 19 December 2026, fresh sceptic session, judged together with F-005. The recorded command regenerates the output byte for byte at 3db13b5. The plan, the reader, its two source scripts and this config were committed at 214bcf6 (17 Dec 18:21:50) and pushed at 18:22:00, before seed 20 was first started (18:24:15, refused for the missing long-run flag, nothing trained; trained from 18:25:33, guard log); none of them has changed since, and the run ids carry the config's hash, so the stored rows belong to this config. All five seeds are reported and all five meet P2a and P2b. 321 tests pass; lint and type checks are clean. The reader matches plan section 5; no bug found that could make a dip or a settling. Robustness, by `scripts/h2_sceptic_checks.py` (decides nothing): taking S only up to the first saturated centre gives 0.0304, still below the smallest rise (0.043); tol is driven mostly by the early checkpoints (3,000 to 13,000 steps), and from the grid centres alone it is 0.025 to 0.034; with both of those swapped in, every seed still meets P2a and P2b. The fall moves with copying in every seed: 33% to 67% of it is done when the copy share first reaches 0.5, and 85% to 99% at 0.8. Wording to keep in mind: once 90% of samples are copies, W must sit near the copying floor, so P2b's first two parts nearly follow from each other and the evidence that the recovery is copying rests on part 3 and on the fall tracking the copy share (not a pre-set rule); the best W before the rise (0.165 to 0.195) is already only 0.021 to 0.049 above the copying floor and 0.110 to 0.145 above perfect, so no run shows good generation on the grid, and "recovery" means back down from the peak, not back to good samples. Strongest alternative: the rise and fall are one process, samples drifting toward the training points first leave the true distribution (W up, ρ 0.09 to 0.23 and up to 43% copies at the peak) and then lock onto them (W down); this fits H2 (a) and (b) as written but not a reading of the dip as a separate failure that copying repairs. A plain mix of earlier samples and exact copies cannot by itself raise W above both, because squared sliced W is convex under mixing (derived here), so the rise is not an artefact of that mix. Untested (checks 5 and 6): other sampler (ODE only), noise schedule, optimiser (SGD only), model size (width 128 only), data kind; W is the only quality measure. Not provable: the exact bytes of the training code at run time (`src/` unchanged in git since 17 Dec 04:55 and clean now).

## F-005  Quality dips and then settles at the copying level in a second setting, d = 24, n = 160; with F-004 this confirms H2 (a) and (b) in kind (H2 confirmation, cell B)
Status: sceptic-passed
Kind: confirmation
Claim: Two equal unit-variance blobs at ±(1, …, 1) in d = 24, n = 160, seeds 20 to 24 (5 new runs from scratch to step 1,347,845, 114 checkpoints each, all complete), read once by the rules frozen in `H2_CONFIRM_PLAN.md` section 5: **P2a holds in 5 of 5 runs and P2b in 5 of 5.** From centre 20,126 on, W rises by 0.050 to 0.082 against a seed spread S = 0.0228, peaks at 49,530 (seeds 20, 22, 23, 24) or 66,872 (seed 21), then falls by 0.086 to 0.121 against max(S, tol), tol 0.058 to 0.089. Copying saturates at 996,829 (seeds 22, 23) or 1,345,845 (seeds 20, 21, 24), with copy share 0.912 to 0.926 at the last centre; the mean W of the last two centres ends 0.006 to 0.022 above the copying floor (within tol) and 0.099 to 0.126 above the perfect-sample level. Reported, not deciding (P2c): where W first exceeds its earlier minimum by S (25,000 to 33,000 steps), ρ is 0.04 to 0.10 and the copy share above chance 0.000 to 0.007; at the peak ρ is 0.16 to 0.19 and the copy share above chance 0.150 to 0.334. **Verdict by section 6:** cell A (F-004) and cell B both pass P2a and P2b, so **H2 (a) and (b) are confirmed in kind for this harness**, subject to the sceptic pass the plan requires.
Evidence: `uv run python scripts/h2_confirm_read.py configs/h2_conf_d24_n160.yaml --seeds 20 21 22 23 24`; runs `uv run interlude run configs/h2_conf_d24_n160.yaml --seed <s> --approve-long-run`, seeds 20 to 24; plan and reader at commit 214bcf6, config at 19c46cf (run length set by pilot rule 1), all unchanged since; output `results/tables/h2/conf_d24_n160_seeds20-24.txt`; logs `results/logs/h2_conf_d24_n160_seed{20,21,22,23,24}.log` and `..._guard{,2}.log`.
Limits: two cells of one data family, one small network, one optimiser (SGD), one sampler (ODE); W is one measure of quality. "In kind" means the shape (rise, fall, settling at the copying floor) repeats; the sizes and timings differ between cells and are not predicted. Margins are not wide everywhere: seed 24's fall (0.086) clears its tol (0.082) only narrowly, and in three seeds copying reaches 0.9 only at the last centre, which the run length was set to by the pilot. "Settles at the floor" means within the run's own wobble (about 0.06 to 0.09 here), not exactly. As in F-004, P2c fits only in part: at the peak up to a third of samples are already copies (seed 21), so the rise and the start of copying overlap. It does not explain why d = 8, n = 256 shows no dip, and the full H2 grid was not run.
Sceptic: passed, 19 December 2026, fresh sceptic session, judged together with F-004. The recorded command regenerates the output byte for byte at 3db13b5. The plan and reader are unchanged since 214bcf6; this config was committed at 19c46cf (18 Dec 19:56:05) and pushed at 19:56:08, after the pilot finished (19:53) and before seed 20 started (23:53:22, guard log), and is unchanged since; its run length follows plan rule 1 (the pilot's copy share is 0.885 at centre 738,322 and first reaches 0.9 at 996,829, 0.908, so the runs end at 1,345,845 and its group of five, last step 1,347,845, 114 checkpoints, read from the stored table), and it differs from the pilot config only in name, run kind and checkpoint list. All five seeds are reported and all five meet P2a and P2b. 321 tests pass; lint and type checks are clean. Robustness, by `scripts/h2_sceptic_checks.py` (decides nothing): S up to the first saturated centre is 0.0238, below the smallest rise (0.050). Here tol (0.058 to 0.089) is about twice the wobble of the grid centres alone (0.023 to 0.048), because it is driven by the early checkpoints; the Limits line's "the run's own wobble (about 0.06 to 0.09)" overstates how loose the settling test is, since the ends sit 0.006 to 0.022 from the floor. With both swapped in, every seed still meets P2a and P2b, but seed 24 is then narrow the other way (end 0.022 above the floor against a grid-only tol of 0.023), as its fall is narrow under the plan's tol (0.086 against 0.082); one seed flipping would not change the cell, which needs 4 of 5. The fall moves with copying in every seed: 43% to 60% of it is done when the copy share first reaches 0.5, and 77% to 96% at 0.8. The best W before the rise (0.174 to 0.230) is only 0.019 to 0.066 above the copying floor and 0.124 to 0.181 above perfect, so, as in F-004, no run generates well on the grid. The verdict "H2 (a) and (b) confirmed in kind for this harness" is the one plan section 6 fixed in advance and is not overstated, provided it is read as: in two cells of one harness, W rises, falls and ends at the copying floor while copying takes over. Strongest alternative, as in F-004: the rise and fall are one copying process (ρ 0.16 to 0.19 and up to a third of samples copies at the peak), not a separate failure that copying repairs; this is not ruled out. Untested (checks 5 and 6): other sampler, noise schedule, optimiser, model size, data kind, and the d and n of H2's own grid; W is the only quality measure. Not provable: the exact bytes of the training code at run time (`src/` unchanged in git since 17 Dec 04:55 and clean now).
