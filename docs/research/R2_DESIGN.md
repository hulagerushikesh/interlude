# Reproduction R2: design proposal

Status: **proposed**, 15 November 2026, research track. Not agreed. **Revised 16 November after the n = 128 pilot: see "Revision, 16 November" below, which replaces the n = 256 step.** Updated the same day: the network now matches the source (R-004, D-015), the training experiment exists (D-016), and the measurements are defined (D-018). Nothing can run until the build track implements D-018.

R2 (spec section 5): on a Gaussian mixture, the generalisation time does not depend on n while the memorisation time grows roughly in proportion to n. Gate G1 is passed if this reproduces in kind (spec section 6), read with the rules of D-014.

## What the source fixes (cited)

From Bonnaire et al. (arXiv 2505.17638 v2) appendix B, and confirmed independently by Verma et al. (B13), who used the same settings:

- Data: two equal unit-variance blobs at ±(1, …, 1) in d = 8 (eq. 23).
- Network: three residual blocks, width W = 128, 102,024 parameters (B.1, Fig. 8). Ours now matches the parameter count (D-015); three details not fixed by the record are still to be checked against Fig. 8.
- Optimiser: full-batch SGD, learning rate 6×10⁻³, momentum 0.95, up to 4 million steps.
- Training-time draw: the 1,000-step linear DDPM schedule (D-013; used explicitly by Verma et al.).
- n: 256 to 4096 in Fig. 9 (128 to 4096 in the text).
- Quality: KL from 10,000 samples (eqs. 26 to 28); copies by eq. 6 with k = 1/3.

## What the source does not give

Read 15 Nov (appendices A and B; `RELATED_WORK.md` B1):

- The step at which KL is lowest or at which copying starts, for any n, is not in the text; it exists only in the figure image of Fig. 9. That figure was read by eye on 16 November (revision below), so those steps are now known approximately.
- Seeds, the number of samples used for the copy share, and how often the mixture runs were evaluated. For faces they generated 10,000 samples at 40 milestones (A.1); the mixture is not stated.
- Their sampler is stochastic (1,000 Euler–Maruyama steps, appendix B); ours is the probability-flow ODE (spec 4.4). A known difference, to be stated in the R2 note.

## What the cost forces

Measured speeds (D-011, single precision, training only): 0.31 hours per million steps at n = 128, 1.08 at n = 1024, 4.01 at n = 4096. If the memorisation time grows like n, the steps needed grow like n, and the cost per step also grows with n, so the cost of a run grows roughly like n². The source's full 4 million steps would take about 1.2 hours at n = 128 and 16 hours at n = 4096, per seed, before sampling costs. Every run longer than 30 minutes needs the owner's approval (D-012); longer than 2 hours, approval under the hard rules.

## Revision, 16 November, after the n = 128 pilot (proposed, not agreed)

**What the pilot showed (exploratory, one seed; first look at the stored tables, not yet a finding).** At n = 128 the copy share left its baseline between about 4,000 and 7,000 steps and reached about 0.92 by 4 million. The sliced Wasserstein distance never came down to its floor (best about 0.16 against 0.044), and the KL estimate rose from about 0.9 at step 1,000 to about 21. `scripts/r2_sampler_check.py` showed the bar is reachable: the exact true score through the same sampler is under the floor for 10 of 11 start sets, while the exact copying score sits at 0.177. So the network went from under-trained to nearly a copier without a stage of good generation.

**What the source shows (Fig. 9 left, read by eye from the published figure on 16 Nov; approximate, cited not measured).** For every n from 256 to 4096, KL falls from about 1 near 200 steps to near 0 by about 10⁴ steps. The memorisation fraction starts rising at about 4×10⁴ steps for n = 256, 10⁵ for 512, 2×10⁵ for 1024, 4×10⁵ for 2048 and 10⁶ for 4096; the inset puts the onset at τ/n ≈ 200. n = 128 is not plotted; τ/n ≈ 200 would put its onset near 2.5×10⁴, after the 10⁴ steps at which KL is already low.

**The discrepancy.** Our n = 128 run began copying about five times earlier than τ/n ≈ 200 predicts, before the source's generalisation time, and its KL never fell. Either our setup differs from the source in some way that speeds memorisation or slows learning, or n = 128 really has no window (the source does not plot it). The stage-1 plan above cannot tell these apart, and the n = 256 run as written would cost about 2.9 hours to find out.

**Revised stage 1.**
1. **Check at n = 1024 (exploratory, one seed).** `configs/r2_check_n1024.yaml`: same network, optimiser, sampler and measurements as the pilot; 20 checkpoints log-spaced from 1,000 to 300,000 steps. The planner estimates **about 37 minutes**, so it needs the owner's approval (over 30 minutes; the laptop will be warm and slow). Fig. 9 predicts KL near 0 from about 10⁴ steps and copying only from about 2×10⁵. What it decides: if our run generates well and copies late, the setup is sound and n = 128 simply has no window; R2 then runs at n = 256 to 2048 as the source does. If it again copies early or never generates well, the setup differs from the source and step 2 comes before any more runs. *Ran 17 Nov (owner approved):* read by `scripts/r2_read_times.py`, τ_mem in (27,172, 36,686] steps, τ_gen later than 300,000 (SW at or below F at 0 of 20; best 0.059 against 0.044). KL was low between about 3,000 and 11,000 steps (0.135 to 0.16), then rose to about 8. Copying started about six times earlier than Fig. 9 shows; τ_mem/n is about 30 here and at n = 128, against about 200 in the source. **The check fails, so step 2 is next.** The matching τ_mem/n at n = 128 and 1024 suggests something that speeds fitting by a constant factor rather than a different scaling (exploratory, one seed each).
2. **If the check fails: compare the setup with the authors' code line by line**, starting with what affects how fast the network fits: the time-to-step mapping (D-013, D-020), the loss weighting over steps, initialisation, and how their KL and f_mem are computed (their KL is eq. 28 on a stochastic sampler, ours is the ODE's exact density, D-018). Reading only, no runs; any change goes to build as a request. *Done 17 Nov:* one real difference found. Our loss sums the squared miss over the 8 coordinates where theirs averages, so we trained at an effective learning rate 8 times the source's (derived; R-007, waiting on the owner). Everything else that sets the speed of fitting matches; one open question is whether Fig. 9 used full-batch SGD (appendix B) or Adam with batch 512 (the README's example). Prediction, to be tested: with the loss fixed, τ_mem/n moves from about 30 to near 200 and a window of good generation opens at n = 1024. Test: rerun the n = 1024 check as a new run after build fixes the loss (about 50 minutes, needs approval). *Ran 17 Nov (owner approved; D-021):* τ_mem in (121,898, 164,578] steps, τ_mem/n about 120 to 160 against about 30 before; τ_gen still later than 300,000 (SW best 0.077 against F = 0.044, at or below F at 0 of 20); KL 0.11 to 0.18 between about 3,000 and 37,000 steps, rising from about 120,000. The prediction holds for copying, roughly (exploratory, one seed). It does not hold for generalisation as D-014 reads it. **Before stage 2, the owner decides how τ_gen is read**: keep the sliced Wasserstein floor, loosen it in a stated way (the floor-tightness question of step 3), or add a KL-based reading closer to how the source reads Fig. 9. Research brings this as one proposal. *Drafted 17 Nov:* `TIMESCALES.md`, "Proposed change to the generalisation time": read τ_gen as the time sample quality stops improving (within measured noise of its best before copying), keep the absolute and n-aware bars as reported readings. `scripts/r2_gen_bar.py` shows that even two Gaussians fitted to the same n points miss F threefold at n = 128, and that no run passes the n-aware bar either. *Agreed 17 Nov (D-022).* Re-read: averaged-loss n = 1024 run τ_gen in (27,172, 36,686], τ_mem in (121,898, 164,578]; the two old-loss runs give τ_gen later than 300,000 (n = 1024) and (6,780, 8,387] after τ_mem (n = 128). **Stage 1 is done; stage 2 is next**, at n = 256 to 2048 with the averaged loss, budgeted from the averaged-loss n = 1024 run.
3. **Write the D-014 reading as a script in `scripts/`**, so the two times come from stored results by rule rather than by eye. It should also handle the tightness the sampler check found (a perfect sampler crosses the floor about one start in ten); a proposed fix comes to the owner as a decision, not changed silently. *Done 17 Nov:* `scripts/r2_read_times.py` applies D-014 as written (Wilson intervals checked against textbook values). On the n = 128 pilot it gives τ_mem in (3,582, 4,431] steps and τ_gen later than 4,000,000 (SW at or below F at 0 of 40 checkpoints). The floor-tightness question is still open and is not changed in the script.

**Stage 2 is unchanged in shape** but its n values move to the source's range, 256 to 2048, budgeted from the n = 1024 check rather than from n = 128. The n = 256 pilot config stays written but is not run until step 1 says it is worth it.

## Stage 2 plan, 17 November 2026 (agreed 17 Nov: owner, "Yes, run seed 0", approving the plan and the seed-0 runs at all four n, including the 2.5-hour n = 2048 run; seeds 1 to 4 not yet approved)

**Runs.** n = 256, 512, 1024 and 2048. Every setting is that of the averaged-loss n = 1024 check (D-021), apart from n and where training stops. Configs: `configs/r2_stage2_n256.yaml` to `r2_stage2_n2048.yaml`. Seeds 0 to 4 for each n, 20 runs in all (spec 4.3: at least 5 seeds). All are exploratory, as stage 2 was planned.

**Checkpoints.** All four n use the same grid as the check run: log-spaced, a factor of about 1.35 apart. So every n is measured at the same steps. Each run stops at the first grid step at or past 480 n. That is three times the memorisation step expected if τ_mem/n is about 160, the top of the bracket in the averaged-loss check:
- n = 256: 18 checkpoints, to 164,578 steps.
- n = 512: 20 checkpoints, to 300,000 steps.
- n = 1024: 22 checkpoints, to 546,853 steps.
- n = 2048: 24 checkpoints, to 996,829 steps.

τ_gen in the check, about 3×10⁴ steps, sits well inside every run. If τ_mem grows more slowly than n, it is still caught. If it grows faster, a run records "later than its last checkpoint". That is a lower bound, reported as it is.

**Cost, from the planner (`interlude plan`, seed 0).** The planner's estimate for the check was 38 minutes and the run took 35.
- About 21, 30 and 57 minutes for n = 256, 512 and 1024.
- About 2.5 hours for n = 2048.
- About 4.3 hours per seed across the four n, and about 21.5 hours for all five seeds.
- One run at a time, never two together, each under the pause guard that waits for a minute of another heavy job.
- Every run over 30 minutes, and each n = 2048 run under the 2-hour hard rule, needs the owner's approval.

**Order.** Seed 0 for all four n first, smallest n first: about 4.3 hours over one or two sittings. Then read the four runs with `scripts/r2_read_times.py`. If τ_mem rises with n and τ_gen does not move much, ask approval for seeds 1 to 4, about 17 hours over several days, a seed at a time. If seed 0 already shows that the plan is wrong (τ_mem past the last checkpoint at small n, or τ_gen missing), stop and bring it back first.

*Seed 0 ran 17 Nov (exploratory; n = 256, 512, 1024 finished, all checkpoints stored; n = 2048 did not start).* The batch did not pass the long-run flag, so the run refused to start; nothing at n = 2048 ran. Read by `scripts/r2_read_times.py`:
- τ_mem: n = 256 in (27,172, 36,686], n = 512 in (66,872, 90,286], n = 1024 in (121,898, 164,578]. It roughly doubles each time n doubles, τ_mem/n about 110 to 160 (Fig. 9 by eye: about 200).
- τ_gen (D-022): n = 256 later than 164,578; n = 512 later than 300,000; n = 1024 in (27,172, 36,686].
- Smallest KL estimate: 0.435 (n = 256), 0.198 (n = 512), 0.106 (n = 1024), all near 11,000 to 37,000 steps, then rising as copying grows.

**By the stop rule above, τ_gen is missing at two of three n, so the plan stops here and n = 2048 waits.** The cause, read from the stored distances (since measured by `scripts/r2_gen_wobble.py`): before copying starts, the sliced Wasserstein distance swings between neighbouring checkpoints by up to about 0.2 (n = 512: 0.100 to 0.357), ten times D-022's δ of 0.0176. δ measures the noise of drawing samples; it does not measure how much the network itself moves between checkpoints. So D-022 asks the network to sit within sampling noise of its single best checkpoint three times in a row, which a jittering network rarely does, and whether it passes is largely luck. A fix needs an owner decision on how τ_gen is read; options to bring as one proposal: measure the checkpoint-to-checkpoint spread and use it in place of δ, smooth W over neighbouring checkpoints, or read τ_gen from KL. The authors' code saves the raw weights with no averaging (checked 17 Nov; `TIMESCALES.md`, "Checkpoint wobble").

*Proposal drafted 17 Nov* (`TIMESCALES.md`, "Checkpoint wobble", not agreed). Measured by `scripts/r2_gen_wobble.py`, the wobble is 4.3 times δ at n = 256, 1.7 times at 512 and 1.2 times at 1024. No reading rule on the stored runs is robust. The proposal is a 32-minute diagnostic run (`configs/r2_wobble_n512.yaml`), then averaged clusters of nearby checkpoints if the diagnostic supports it.
*Diagnostic ran 17 Nov* (owner approved, 32 minutes, exploratory). At n = 512 the wobble is 0.031, 1.8 times δ. Neighbours are not correlated (lag-1 −0.08). Block means of five vary less than independence predicts (ratio 0.63). That misses the rule fixed in advance on the favourable side, so whether to use clusters is the owner's call (`TIMESCALES.md`, "Checkpoint wobble").

**Stage 2 with grouped checkpoints (D-023, agreed 17 Nov: owner, "Yes, use groups"; seed-0 runs approved: owner, "Yes, run seed 0").** Configs `configs/r2_stage2g_n{256,512,1024,2048}.yaml` have the same settings as stage 2 except the checkpoints. There is one every 1,000 steps to 15,000, then five 1,000 apart around each grid step from 20,126. That gives 55, 65, 75 and 85 checkpoints. Read by `scripts/r2_read_groups.py`. G1 is read as planned above (slopes of log τ against log n, seed bootstrap) on the D-023 times. The caveat that the tolerance grows with the wobble at small n is reported with it.
- Planner estimates: 43 minutes (n = 256), 58 (512), 90 (1024) and 3.0 hours (2048). That is about 6.2 hours per seed and about 31 hours for five seeds, against 4.3 and 21.5 ungrouped.
- Order as before: seed 0 for all four n first, smallest first. The n = 2048 run is over the 2-hour hard rule and needs the long-run flag passed with the owner's approval. Then seeds 1 to 4, a seed at a time, each asked for.
- Same seed, same settings: the stage-2 and diagnostic n = 512 runs give identical W at their one shared step (checked numerically, step 1,000). So the grouped runs retrace the ungrouped seed-0 training at their shared steps. The ungrouped runs stay recorded as they are.

**Grouped seed 0, results (ran 17 to 18 Nov, exploratory, one seed).** All four runs finished with every checkpoint stored: n = 256 (55 checkpoints, 17:48 to 18:30), 512 (65, to 19:25), 1024 (75, to 21:07), 2048 (85, 21:07 to 01:00 on 18 Nov, including a 44-minute pause the owner asked for at 21:21). The batch script reported exit 19 for n = 2048 although the run printed "finished: 85 checkpoints computed" and all 85 quality rows are stored; the code came from the shell's `wait` after the run had been paused and resumed by signal, not from the run. Read by `scripts/r2_read_groups.py`; slopes by `scripts/r2_slopes.py` (geometric middle of each bracket; one seed, so no bootstrap interval).
- τ_mem: n = 256 (27,172, 36,686], 512 (66,872, 90,286], 1024 (121,898, 164,578], 2048 (300,000, 405,038]. τ_mem/n at the middles 123, 152, 138, 170. Slope 1.13 through the middles, the low ends and the high ends alike. Fig. 9 by eye (cited, approximate): onset about 4×10⁴, 10⁵, 2×10⁵, 4×10⁵ for these n; ours are about 0.8 times those.
- τ_gen (D-023): (0, 3,000] at every n, that is, the rule already holds at the first group centre. Half the tolerance gives (3,000, 4,000] at 512, 1024 and 2048 and (0, 3,000] at 256; twice gives (0, 3,000] everywhere. So τ_gen is an upper bound at every n and no slope can be fitted: the measurement cannot resolve it, it is not missing.
- Why it lands on the first centre (read from the group means, exploratory): much of the fall in quality happens before 3,000 steps at n ≥ 512 (group mean at 3,000 within about 0.02 to 0.03 of the later average). Two things push the reading early. The comparison averages over later centres, eleven of which sit between 4,000 and 13,000, so the average leans on early groups. And at n = 256 the tolerance is large (0.073, the known D-023 limit): its group means keep falling from about 0.21 (to 13,000) to about 0.15 (from 20,000), which the reading does not see.
- Against the plan: τ_mem rises with n roughly in proportion, as the source says. τ_gen is early at every n and does not move with n within what the grid can show, consistent in kind with "τ_gen does not depend on n", but the G1 rule as written needs a fitted τ_gen slope, and there is none. By the plan's own stop rule seed 0 comes back to the owner before seeds 1 to 4 are asked for.
- Option for the owner (not agreed): measure τ_gen where it happens with a short early-only run per n, checkpoints every 200 steps to about 10,000, read with the same D-023 rule scaled to that spacing. These runs are short; the cost would be estimated by the planner before asking.

**Early runs for τ_gen (D-024, 18 Nov; owner: "Yes, plan them", then agreed and approved: "you can run now"; seed 0 ran 18 Nov).** Purpose: resolve τ_gen, which the grouped runs put at or before their first group centre (3,000 steps) at every n, so that G1 can fit a τ_gen slope.
- Runs: `configs/r2_early_n{256,512,1024,2048}.yaml`, the grouped runs' settings with a checkpoint every 200 steps from 200 to 6,000 (30 checkpoints). Same seed and settings, so they retrace the grouped runs' training; checked by the largest W difference at the six shared steps (1,000 to 6,000), which should be 0.
- Planner estimates, seed 0: about 29, 26, 23 and 26 minutes (n = 256 to 2048), about 1 hour 45 minutes in all, one run at a time. Five seeds would be about 8.7 hours, on top of about 25 hours for grouped seeds 1 to 4.
- Reading, fixed before any early run is read (`scripts/r2_read_early.py`): groups of five 200 steps apart, centres 600 to 5,600, then the grouped run's centres after 5,600. τ_gen is the first centre whose group mean is within the grouped run's D-023 tolerance of the level P, held for two more centres. P is the mean of the grouped run's grid groups (20,126 on) before copying, spaced out in time, so it does not lean on the many early groups as the D-023 reading does. τ_mem stays the grouped run's D-014 reading. Reported beside it: half and twice the tolerance, the D-023 reading on the merged centres.
- This changes how τ_gen is read after seed 0 was seen, so seed 0 under D-024 is exploratory; seeds 1 to 4, read by the same fixed rule, are what G1 would rest on.
- Preview on the stored grouped runs alone (no early rows yet, exploratory): n = 256 (6,000, 7,000]; n = 512, 1024, 2048 still (0, 3,000], which is why the early runs are needed. At n = 256 the level comes from only 2 grid groups and half the tolerance gives "later than 27,172", so the n = 256 reading is fragile.
- What it cannot fix: the tolerance still grows with the wobble at small n (D-023's known limit), and 200-step groups may wobble less independently than the 1,000-step groups the tolerance is measured on.

**Early seed 0, results (ran 18 Nov, 20:58 to 22:31, one run at a time; exploratory, one seed).** Run ids `r2-early-n256-bb325b298f8c-s0`, `r2-early-n512-988480df5782-s0`, `r2-early-n1024-cc7cdc7923c1-s0`, `r2-early-n2048-c190e0b289b6-s0`; all 30 checkpoints stored for each (every log says "finished:"; the n = 2048 batch exit code 145 came from the shell after a 3-minute pause by the guard, as with exit 19 before, not from the run).
- Retrace check: the largest W difference at the six shared steps is 0 at every n, so the early runs repeat the grouped runs' training exactly.
- τ_gen by D-024 (`scripts/r2_read_early.py`): (1,000, 1,200], (1,200, 1,400], (1,200, 1,400], (2,600, 2,800] for n = 256, 512, 1024, 2048. Level P 0.1654, 0.1339, 0.1016, 0.0763 from 2, 5, 7, 10 grid groups; tolerance 0.0727, 0.0367, 0.0381, 0.0270.
- Beside it, not deciding G1: half the tolerance gives (1,400, 1,600], (4,600, 4,800], (4,400, 4,600], (3,600, 3,800]; twice gives (800, 1,000], (1,000, 1,200], (1,000, 1,200], (1,200, 1,400]; D-023 on the merged centres gives (800, 1,000], (1,000, 1,200], (1,000, 1,200], (1,800, 2,000].
- Slopes (`scripts/r2_slopes.py --early`, one seed, no interval): τ_mem 1.13 (unchanged); τ_gen 0.39 through the middles, 0.41 through the low ends, 0.37 through the high ends. τ_gen/n falls from about 4 to about 1.
- Reading: τ_gen is now measured at every n, so the stop rule no longer holds seeds 1 to 4 back. τ_gen sits about 30 to 130 times earlier (middle against middle) than τ_mem at every n. Its slope is below 0.5 but not near 0; most of it comes from n = 2048 (n = 512 and 1024 give the same bracket). The half-tolerance readings move n = 512 and 1024 by about 3,000 steps, so the τ_gen slope from one seed is fragile; G1 rests on the five-seed interval.
- Laptop: 92 one-minute checks, no heat warning, peak run memory 1,188 MB, lowest free memory 26%; one pause (22:09 to 22:12) for another program.

**Seed 1, results (ran 23 Nov, 08:48 to 16:46, one run at a time; read by the fixed D-023/D-024 rules, so this is the first seed G1 rests on).** Run ids `r2-early-n{256-bb325b298f8c,512-988480df5782,1024-cc7cdc7923c1,2048-c190e0b289b6}-s1` and `r2-stage2g-n{256-57d1ef5c8e28,512-0135008dd813,1024-25051a072677,2048-9847eb9dd8de}-s1`; every log says "finished:", with all 30, 30, 30, 30 early and 55, 65, 75, 85 grouped checkpoints stored; every batch exit code was 0.
- Retrace check: the largest W difference at the six shared steps is 0 at every n.
- τ_mem by D-014 (`scripts/r2_read_groups.py`): (36,686, 49,530], (90,286, 121,898], (121,898, 164,578], (300,000, 405,038] for n = 256, 512, 1024, 2048; τ_mem/n 167, 205, 138, 170.
- τ_gen by D-024 (`scripts/r2_read_early.py`): (1,600, 1,800], (1,800, 2,000], (2,600, 2,800], (5,600, 6,000]. Level P 0.1841, 0.1341, 0.1020, 0.0781 from 3, 6, 7, 10 grid groups; tolerance 0.0460, 0.0540, 0.0346, 0.0213. The n = 2048 bracket sits at the last early centre (5,600), so the fine early spacing only just reaches it.
- Beside it, not deciding G1: half the tolerance gives (3,800, 4,000], (10,000, 11,000], (3,000, 3,200], (5,600, 6,000]; twice gives (1,000, 1,200], (1,000, 1,200], (1,200, 1,400], (2,200, 2,400]; D-023 on the merged centres gives (1,200, 1,400], (1,000, 1,200], (1,400, 1,600], (2,200, 2,400]. The grouped runs alone (D-023) give (0, 3,000], (9,000, 10,000], (0, 3,000], (3,000, 4,000].
- Slopes, seed 1 alone (`scripts/r2_slopes.py --early`): τ_mem 0.95; τ_gen 0.58 through the middles (0.60 low ends, 0.57 high ends).
- Slopes, seeds 0 and 1 together: τ_mem 1.04 (same through the low and high ends), 95% seed-bootstrap interval 0.95 to 1.13; τ_gen 0.49 (0.50 low ends, 0.47 high ends), interval 0.39 to 0.58.
- Reading against G1 (not a verdict: G1 is read on five seeds): the τ_mem interval lies above 0.5, as the source predicts. The τ_gen interval neither lies below 0.5 nor contains 0, so at two seeds τ_gen grows with n roughly like √n, not flat as in the source. With two seeds a resample of whole seeds has only three distinct outcomes, so the "interval" is little more than the span between the two single-seed slopes; it is not a real 95% interval yet. Seed 1 put τ_gen later than seed 0 at every n (by 1.3 to 2.1 times) and τ_mem later or equal; τ_gen is still about 25 to 60 times earlier than τ_mem.
- Laptop: 478 one-minute checks, no alarm and no heat warning, peak run memory 1,015 MB, lowest free memory 23%; the pause guard never fired.

**Seed 2, results (ran 23 Nov evening to 24 Nov 03:27, one run at a time, in three batches because the app session closed twice; every restart resumed from stored checkpoints, nothing replaced; read by the fixed D-023/D-024 rules).** Run ids as seed 1 with `-s2`. Every log says "finished:", with all 30, 30, 30, 30 early and 55, 65, 75, 85 grouped checkpoints stored (the last run: 76 computed after the restart, 9 already on disk). Batch exit codes were 0 for seven runs; the grouped n = 2048 run returned 19 to its batch although its log says "finished:" and the readers find all 85 checkpoints. Likely cause, not checked: the owner-requested pauses (stop and continue signals, 23:32 to 00:11 and 00:42 to 01:59) left the batch shell a stale status.
- Retrace check: the largest W difference at the six shared steps is 0 at every n.
- τ_mem by D-014 (`scripts/r2_read_groups.py`): (36,686, 49,530], (66,872, 90,286], (164,578, 222,201], (300,000, 405,038] for n = 256, 512, 1024, 2048; τ_mem/n 167, 152, 187, 170.
- τ_gen by D-024 (`scripts/r2_read_early.py`): (1,200, 1,400], (1,400, 1,600], (1,800, 2,000], (1,600, 1,800]. Level P 0.1620, 0.1320, 0.1047, 0.0829 from 3, 5, 8, 10 grid groups; tolerance 0.0488, 0.0367, 0.0387, 0.0189. The n = 2048 time is a little earlier than n = 1024.
- Beside it, not deciding G1: half the tolerance gives (3,200, 3,400], (10,000, 11,000], (3,200, 3,400], (3,200, 3,400]; twice gives (800, 1,000], (1,000, 1,200], (1,000, 1,200], (1,200, 1,400]; D-023 on the merged centres gives (800, 1,000], (1,000, 1,200], (1,600, 1,800], (1,200, 1,400]. The grouped runs alone (D-023) give (0, 3,000] at n = 256 to 1024 and (5,000, 6,000] at 2048.
- Slopes, seed 2 alone (`scripts/r2_slopes.py --early`): τ_mem 1.04; τ_gen 0.15 through the middles (0.16 low ends, 0.14 high ends).
- Slopes, seeds 0, 1 and 2 together: τ_mem 1.04 (same through the low and high ends), 95% seed-bootstrap interval 0.95 to 1.13; τ_gen 0.37 (0.39 low ends, 0.36 high ends), interval 0.15 to 0.58.
- Reading against G1 (not a verdict: G1 is read on five seeds): the τ_mem interval still lies above 0.5, as the source predicts. The τ_gen interval neither lies below 0.5 nor contains 0, so G1 would not yet count as reproduced in kind. Seed 2 is the flattest seed so far (0.15 against 0.39 and 0.58), so the seeds disagree widely and the interval widened. With three seeds a resample of whole seeds has ten distinct outcomes, so the interval is still coarse. τ_gen is about 33 to 205 times earlier than τ_mem.
- Laptop: 601 one-minute checks over the three batches, no alarm and no heat warning, peak run memory 1,340 MB, lowest free memory 28%. The pause guard fired once, 00:23:39 to 00:23:59, for the macOS photo-analysis service.

**Seed 3, results (ran 24 Nov, 03:55 to 11:16 after a 15-minute cool-down, one run at a time, no interruption; read by the fixed D-023/D-024 rules).** Run ids as seed 1 with `-s3`. Every log says "finished:", with all 30, 30, 30, 30 early and 55, 65, 75, 85 grouped checkpoints stored; every batch exit code was 0.
- Retrace check: the largest W difference at the six shared steps is 0 at every n.
- τ_mem by D-014 (`scripts/r2_read_groups.py`): (27,172, 36,686], (66,872, 90,286], (121,898, 164,578], (300,000, 405,038] for n = 256, 512, 1024, 2048; τ_mem/n about 123, 152, 138, 170.
- τ_gen by D-024 (`scripts/r2_read_early.py`): (1,600, 1,800], (800, 1,000], (1,000, 1,200], (1,200, 1,400]. Level P 0.1865, 0.1403, 0.1137, 0.0782 from 2, 5, 7, 10 grid groups; tolerance 0.0834, 0.0750, 0.0557, 0.0232. The n = 256 level rests on only 2 grid groups and its tolerance is the widest of any seed.
- Beside it, not deciding G1: half the tolerance gives (8,000, 9,000], (2,400, 2,600], (1,000, 1,200], (5,000, 5,200]; twice gives (800, 1,000], (800, 1,000], (800, 1,000], (1,000, 1,200]; D-023 on the merged centres gives (1,000, 1,200], (800, 1,000], (800, 1,000], (1,200, 1,400]. The grouped runs alone (D-023) give (0, 3,000] at every n.
- Slopes, seed 3 alone (`scripts/r2_slopes.py --early`): τ_mem 1.13; τ_gen −0.09 through the middles (−0.09 low ends, −0.08 high ends).
- Slopes, seeds 0 to 3 together: τ_mem 1.06 (same through the low and high ends), 95% seed-bootstrap interval 1.00 to 1.13; τ_gen 0.26 (0.27 low ends, 0.25 high ends), interval 0.03 to 0.49.
- Reading against G1 (not a verdict: G1 is read on five seeds): the τ_mem interval lies above 0.5, as the source predicts. The τ_gen interval now lies below 0.5 but does not quite contain 0 (lower end 0.03), so of the two τ_gen conditions one holds and one narrowly fails. Seed 3 is flat (−0.09), the first seed that matches the source on its own; the four single-seed τ_gen slopes are 0.39, 0.58, 0.15, −0.09, so the seeds still disagree widely. With four seeds a resample of whole seeds has 35 distinct outcomes, so the interval is still coarse. τ_gen is about 19 to 270 times earlier than τ_mem.
- Laptop: 456 one-minute checks, no alarm and no heat warning, peak run memory 1,098 MB, lowest free memory 30%; the pause guard never fired.

**Seed 4, results (ran 24 Nov, 12:17 to 20:37, one run at a time; read by the fixed D-023/D-024 rules).** Run ids as seed 1 with `-s4`. Every log says "finished:", with all 30, 30, 30, 30 early and 55, 65, 75, 85 grouped checkpoints stored. The batch reported exit 19 for early n = 512 and exit 145 for grouped n = 512 and n = 2048; each of those runs had been paused and resumed by signal (a 10-minute manual pause 12:55 to 13:05 during early n = 512; pause-guard pauses 14:45:43 to 14:46:43 and 17:49:54 to 17:50:34, both for the macOS photo-analysis service), and as with seed 0 and seed 2 the code came from the shell's `wait`, not from the run.
- Retrace check: the largest W difference at the six shared steps is 0 at every n.
- τ_mem by D-014 (`scripts/r2_read_groups.py`): (27,172, 36,686], (66,872, 90,286], (164,578, 222,201], (300,000, 405,038] for n = 256, 512, 1024, 2048; τ_mem/n about 123, 152, 187, 170.
- τ_gen by D-024 (`scripts/r2_read_early.py`): (1,200, 1,400], (1,600, 1,800], (1,400, 1,600], (1,800, 2,000]. Level P 0.1735, 0.1276, 0.1016, 0.0793 from 2, 5, 8, 10 grid groups; tolerance 0.0812, 0.0452, 0.0402, 0.0247.
- Beside it, not deciding G1: half the tolerance gives (1,400, 1,600], (13,000, 20,126], (2,200, 2,400], (6,000, 7,000]; twice gives (800, 1,000], (1,000, 1,200], (1,000, 1,200], (1,200, 1,400]; D-023 on the merged centres gives (1,000, 1,200], (1,200, 1,400], (1,000, 1,200], (1,400, 1,600]. The grouped runs alone (D-023) give (0, 3,000] at n = 256 to 1024 and (3,000, 4,000] at 2048.
- Slopes, seed 4 alone (`scripts/r2_slopes.py --early`): τ_mem 1.17; τ_gen 0.15 through the middles (0.16 low ends, 0.14 high ends).
- Laptop: 500 one-minute checks, no alarm and no heat warning, peak run memory 1,285 MB, lowest free memory 26%.

**Gate G1, read on all five seeds (24 Nov, exploratory).**
- Slopes, seeds 0 to 4 together (`scripts/r2_slopes.py --seeds 0 1 2 3 4 --early`): τ_mem 1.08 (same through the low and high ends), 95% seed-bootstrap interval 1.00 to 1.14; τ_gen 0.24 (0.25 low ends, 0.23 high ends), interval 0.05 to 0.46.
- Single-seed τ_gen slopes: 0.39, 0.58, 0.15, −0.09, 0.15. Single-seed τ_mem slopes: 1.13, 0.95, 1.04, 1.13, 1.17.
- Against the rule fixed above: the τ_mem interval lies above 0.5 (holds). The τ_gen interval lies below 0.5 (holds) but does not contain 0 (fails, lower end 0.05). **So by the rule as written, G1 is not reproduced in kind.** The failure is narrow and on one condition only.
- What the data do show: τ_mem grows in proportion to n (τ_mem/n about 120 to 205 at every seed and n; the source's Fig. 9 inset, read by eye, gives about 200). τ_gen grows far more slowly than n (τ_gen/n falls from about 4 to 7 at n = 256 to about 1 to 3 at n = 2048), but in our runs it still drifts upward, roughly like n^0.24, rather than staying flat. τ_gen comes about 19 to 270 times earlier than τ_mem (derived, middle against middle, all seeds), so the window between the two clocks is wide and widens with n.
- With five seeds a resample of whole seeds has 126 distinct outcomes, so the interval is usable but still coarse. The whole of R2 is exploratory (the τ_gen reading rule was set after seed 0 had been seen); a confirmation needs new seeds and a new n or d, written up first (spec section 4.5).

**B1, one shared tolerance per seed (24 Nov, exploratory, after the five-seed reading; owner: "Do B1 first"; rule fixed in `G1_OPTIONS.md` section 4a before reading).** `scripts/r2_slopes.py --early --common-tol`; without the flag the script still prints the official numbers above.
- Every n at the seed's n = 2,048 tolerance (0.0270, 0.0213, 0.0189, 0.0232, 0.0247 for seeds 0 to 4): no τ_gen slope; at n = 256, seeds 0, 3 and 4 give "later than 27,172".
- Every n at the mean of the seed's four tolerances (0.0436, 0.0390, 0.0358, 0.0593, 0.0479): τ_gen slope −0.18 (−0.19 low ends, −0.17 high ends), 95% seed-bootstrap interval −0.38 to −0.04.
- Reading: the τ_gen slope is set mostly by the tolerance rule (+0.24 own tolerance, −0.18 mean tolerance, none at the tightest), not resolved by these runs. Under every reading τ_gen stays far below τ_mem and grows far less than n. G1 by the advance rule is unchanged. Details and consequences in `G1_OPTIONS.md` section 4b.


**How Gate G1 is read (to fix before seed 0 runs).**
- Each time is taken as the geometric middle of its bracket. A "later than" time is a lower bound and is flagged, never filled in.
- Fit a straight line to log τ against log n over all runs. The slope is the power of n: about 1 for τ_mem in the source (τ/n ≈ 200, Fig. 9 inset), about 0 for τ_gen.
- A 95% interval for each slope comes from resampling whole seeds (1,000 bootstrap draws).
- G1 reproduces "in kind" (spec section 6) if:
  - the τ_mem slope's interval lies above 0.5, and
  - the τ_gen slope's interval lies below 0.5 and contains 0.
- If any τ_mem is only a lower bound, the slope is reported as a lower bound and G1 is read with that caveat.
- This is exploratory: a confirmation still needs new seeds and a new n or d (spec section 4.5), written up first in `ANALYSIS_PLAN.md`.

## Proposed plan (15 November, superseded in part by the revision above)

**Stage 1, pilot (exploratory, one seed).** n = 128 and n = 256, run until the copy share passes the D-014 rule or 4 million steps, whichever comes first. Checkpoints at 40 log-spaced steps, as in A.1. At each: 10,000 ODE samples (D-018), copy share against the D-013 baseline, sliced Wasserstein distance against the D-014 floor. Purpose: find where the two times fall in steps, and measure the real cost per checkpoint. Expected cost: about 1.2 hours and 2 hours of training at most, plus sampling; each run asked for separately before it starts.

Configs written 15 Nov: `configs/r2_pilot_n128.yaml` and `configs/r2_pilot_n256.yaml`, seed 0. Checkpoints at 40 steps log-spaced from 1,000 to 4,000,000. Both use the authors' network and equal-blob training sets (D-020). Re-estimated after D-020: **about 2.2 hours for n = 128** and **about 2.9 hours for n = 256** (training about 1.6 to 2 hours depending on how warm the laptop is, KL about 21 minutes, other measurements about 6 minutes). Both are over the 2-hour hard rule, so each needs the owner's explicit approval. The code cannot stop early when the D-014 rules are met, so each run goes to its last checkpoint. Order: n = 128 first. Its result decides the length of the n = 256 run: if copying starts well before 4 million steps at n = 128, the n = 256 run is cut to about six times that step (three times the step expected at n = 256 if it doubles with n), which brings it under 2 hours. Otherwise the n = 256 run as written needs approval beyond the 2-hour hard rule.

Status 15 Nov, evening: R-006 is built (D-020), all tests pass, and nothing in the build track blocks the pilot. It waits only on the owner approving the n = 128 run.

**Stage 2, the reproduction (exploratory).** From the pilot's memorisation step at n = 128, set each n's budget to 3 times its expected memorisation step if it grows like n, capped by what the owner approves. Values of n: 128, 256, 512, then 1024 only if the budget allows. Five seeds each (spec 4.3). Gate G1 asks whether the memorisation step grows with n while the generalisation step does not; four values of n over a factor of 8 are the least that can show a slope.

**If the pilot's memorisation step at n = 128 is beyond 4 million steps,** stop and bring the options to the owner: Adam (the source reports "the same picture with fewer steps" for faces, A.3; not stated for the mixture), a smaller width (τ_mem ∝ n/W, B.2, so a narrower network memorises later, not sooner, and does not help), or a free GPU notebook.

## Decisions this needs from the owner, later

All of these come as one question once the build track's training experiment exists and the pilot's cost can be estimated properly:
1. Approve the two pilot runs (time stated then).
2. Agree the stage 2 grid after the pilot.

## Open

- Whether the learning rate must be varied in R2. Wu et al. (D3) show it changes which noise levels copy; that matters for H3, not for R2's two times, so R2 keeps the source's learning rate.
- The George, Veiga, Macris crossover (`RELATED_WORK.md` D2) puts memorisation at p > n for the trained minimum. With p ≈ 10⁵ and n ≤ 4096 every R2 run is in that regime, as in the source.

**Tolerance-free τ_gen readings, tried for the confirmation plan (24 Nov, exploratory, after B1; `scripts/r2_drop_time.py --seeds 0 1 2 3 4`).** Single early checkpoints, threshold placed on the fall of W from step 200 (S) to the D-024 level P, crossing held for two more checkpoints and interpolated in log W.
- Half the fall (log scale): about 430 to 590 steps; slope 0.05, interval 0.02 to 0.07.
- Three quarters: about 640 to 1,870 steps; slope 0.15, interval 0.04 to 0.29.
- Nine tenths: never held at seed 1, n = 512; no slope.
- W fallen 4 times from S: slope −0.05 (−0.09 to −0.01). Fallen 8 times: −0.30 (−0.48 to −0.14).
- Reading: every readable version gives a small slope, far below τ_mem's 1.08, but each has a tight interval that misses 0 on one side or the other. "Contains 0" therefore tests precision, not the claim. This shapes the pass rule proposed in `ANALYSIS_PLAN.md`; it does not change G1.
