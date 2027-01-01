# Sceptic pass on F-032 and F-033 (H2 trace, D-054)

Sceptic track, 1 January 2027. Read: `docs/research/H2_TRACE_PLAN.md` (at `b62f3b8`, `0ec0673` and `HEAD`), F-024 to F-033, D-054, `sceptic-F-030-F-031.md`, `scripts/h2_trace.py`, `scripts/h2_trace_prior.py`, `src/interlude/sample/ode.py`, `scripts/h2_cause_swap.draw`, both logs and all three trace tables (.csv and .txt). Nothing in the repo was edited except this file; nothing committed. No network sample set was drawn.

Sceptic scripts (outside the repo, in the session notes folder `sceptic-F-032-F-033-scripts/`):
- `derivation_check.py`: my own check of plan section 2 with the package's exact score and sampler, for the three cells' configs (seconds, no network).
- `recompute.py`: every F-032 and F-033 figure from the three CSVs with my own onset, band and share code; leave-one-out; onsets at other fractions of the final gap. Reads only.
- `crossings.py`: where g first reaches 10%, 25%, 50% and 75% of its final value (s_t, linear between kept points); where g is largest on the path; the peak's largest spread; the squeeze at the fall against the peak. Reads only.

Terms used here. s_t: noise size, √(1 − e^(−2t)). c(t): mean |x⊥|²/(d − 1) on the samples that are not copies at the end (true value 1). g(t) = c_min(t) − c_peak(t), five-member means; g_end its value on the finished sample. Onset: the first kept point, walking from t = 3 down, from which g ≥ g_end/2 there and at every later point. Bands: high s_t ≥ 0.8, middle 0.3 ≤ s_t < 0.8, low s_t < 0.3. The kept points in the middle band are s_t = 0.713, 0.583, 0.465, 0.365 (t = 0.355, 0.208, 0.122, 0.0715); the last high point is s_t = 0.838 (t = 0.605), the first low one s_t = 0.284 (t = 0.0419).

## 1. Verdicts

**F-032 (exploratory): passes with changed wording.** Order is clean, the script does what the plan says, the section 2 derivation holds (and is stronger than stated: on the true path x⊥ does not move at all), and every headline number reproduces. Two reported ranges are slightly off (the peak's final spread falls to 0.55, not 0.58; the gap's final value is 0.95 to 1.00 of its largest, not 0.96). Three wording changes: (a) "starts at middle noise" should be "reaches half its final size at middle noise": in 12 of 15 seeds a tenth of the gap is already there at s_t 0.80 to 0.99, and three quarters are reached at s_t 0.24 to 0.30 in cell A; (b) the "middle band" share is measured between the kept points at s_t = 0.84 and 0.37, not 0.8 and 0.3, and the "low noise" share includes the step from 0.37 to 0.28; (c) the peak's spread falls below 1 at t = 0.12 to 0.60 (8 of 10 at 0.21 to 0.35), not "near 0.2 to 0.35". The trend trap should be stated plainly: on non-copies the squeeze is as large (within 0.002) or larger at the fall than at the peak in 15 of 15 seeds, so the trace locates where a squeeze that grows steadily through training builds up; it cannot tie that place to the dip.

**F-033 (confirmation): passes with changed wording.** The prediction was pushed before cell D was drawn, the script was unchanged, the rule was applied exactly as written, and 4 of 5 is right. Every number reproduces, including both chances of passing anyway (1.000 and 0.989) and seed 30's 81%. Changes: the title's "starts" (as for F-032); add that seed 30's half-way point, interpolated between kept points, is at s_t ≈ 0.33 (inside the middle band), so its miss is a grid effect as much as a shift, and that this was read after the fact and decides nothing; add that in seeds 31 and 33 the gap peaks near t = 0.008 and the last steps undo 13 to 15% of it; and the trend-trap sentence.

## 2. Order

- Plan approval and script: `b62f3b8` committed 17:50:10 and pushed 17:50:16 (remote-tracking reflog); the step 1 log starts 17:50:26, ten seconds later, and ends 18:10:29 (both cells, 10 × "all 15 sets reproduce", no warning, exit 0). F-032's "17:50 to 18:10" matches.
- Prediction: `0ec0673` committed 18:11:49 and pushed 18:11:54; the cell D log starts 19:19:28, 68 minutes later, ends 19:29:59 (5 × "all 15 sets reproduce", no warning, exit 0). F-033's "19:19 to 19:30" matches. Section 6 at `0ec0673` names middle, the rule "at least 4 of 5", the exact command and both chances; `d536c89` changes only section 9.
- `scripts/h2_trace.py` has one commit, `b62f3b8`; no diff to `HEAD`, no uncommitted change. `scripts/h2_trace_prior.py` was added with the prediction at `0ec0673` (a reader, after step 1, before cell D; fine).
- Not checkable from files: the plan's `--check-only` on cell A seed 20 (prints nothing, no log). Record gap only; the real runs reproduced all 225 stored rows, which is the stronger check. Results and logs are not in git (`results/` is ignored), as before.
- Cosmetic: the cell D .txt header says "exploratory unless the plan says otherwise" (the script prints this for every run).

## 3. Correctness

### 3.1 The script against the plan

- **Kept points.** `times` = the 16 `measured_times` plus `t_end` = 0.0001; the script stops if any is not on `sampler_grid` (all 17 are on the 316-point grid, my check). `points` = those in descending order plus "end" (the denoised sample): 18, as the plan says. t = 3 is the start itself.
- **Same arithmetic as the sampler.** `sample_ode` is literally `sample_ode_keeping(..., keep=())`; keeping only copies references to `x` after a step, so it cannot change the path. `draw_traced` then applies the same `denoise` as `h2_cause_swap.draw`. `--self-test` passes (all three parts, my run): true noised draws give c within 5 SE of 1 in d = 16 and 32; the traced finished sample equals `draw` bit for bit; onset and bands on hand-made curves. On real networks, every finished set reproduced its stored W and copy share exactly (225 of 225).
- **c(t).** `perp_sq` = mean over rows of |x − (x·u)u|²/(d − 1), u = m/√d: the plan's c. Copy status is computed once on the finished sample (`nearest_ratio < copy_threshold`) and the same mask is applied at every kept point: "followed back along its path". c on all samples is also written.
- **Onset, bands, g_end ≤ 0.** `onset` is exactly section 3's rule (first index from which every later g ≥ g_end/2; None if g_end ≤ 0, counted against the prediction by `--rule`). `band` uses s_t ≥ 0.8 high, ≥ 0.3 middle, else low, "end" low: the section 3 table. Five-member means are taken on c per centre before the difference, as planned.
- **Rule.** `--rule --named middle` counts seeds whose onset band is in the named list and prints "holds" if at least 4 (`NEEDED = 4`): section 6 as written. Cell D printed "4 of 5, holds"; my code gives the same.
- **Gap against the plan.** Section 3 asks for "a standard error for each seed's onset from the five members". The script gives leave-one-out bands and `h2_trace_prior.py` gives member-redraw band frequencies; neither is a standard error of the onset. Both are reasonable substitutes; the findings report them as what they are.

### 3.2 Section 2's derivation (checked independently)

Derived here. A clean point is x_0 = ±m + z, z ~ N(0, I). Both ±m lie on u, so x_0⊥ = z⊥: mean 0, identity covariance on the (d − 1)-dimensional space across the axis, independent of the sign. Then x_t⊥ = a_t z⊥ + s_t ε⊥ has covariance (a_t² + s_t²) I = I. So c has true value 1 at every t. Correct.

Stronger, and useful for reading the traces. The noised true density at t is ½N(a_t m, I) + ½N(−a_t m, I) (covariance a_t² I + s_t² I = I). Its score is −(x − a_t m̄(x)), with m̄(x) a posterior-weighted mix of ±m, which lies on u. So **the true score's part across the axis is exactly −x⊥**, at every t. The probability-flow ODE for this VP process is dx/dt = −x − score(x, t), so across the axis dx⊥/dt = −x⊥ + x⊥ = 0: **with the true score, x⊥ does not move at all along the path**, and Heun steps keep it fixed exactly. The harness starts from N(0, I), whose across-axis part is already the true one at t = 3. So on the true path c(t) stays at its starting value (1 up to sampling noise) throughout, and the final denoise multiplies x⊥ by a_t1 = 0.9999. Every change of c along a network path is therefore the network's own across-axis score error, accumulated.

Checked numerically (`derivation_check.py`, three configs): |score_true⊥ + x⊥| ≤ 5e-15 at seven t; true noised draws give c 0.998 to 1.001 (100,000 draws); the package's sampler with the true score changes x⊥ by at most 1.3e-14 over the whole path; the denoise factor on x⊥ is 0.999900 = a_t1.

This means g(t) is the running total of how much more the peak network's score pulls samples inward across the axis than the min network's, which is what the plan wants to locate. It also ties F-032 to F-024: the score error on fresh points grows steadily through training at every t below 0.6, and the squeeze builds in the same range.

## 4. Numbers

All from the three CSVs by `recompute.py` and `crossings.py`; `h2_trace_prior.py` run on the step 1 tables and on the cell D table.

### 4.1 F-032 (cells A and B)

| Claim | Recomputed | |
|---|---|---|
| Onset t = 0.0715 (s 0.37) in A20, A21, A23, A24; t = 0.122 (s 0.47) in A22 and B20 to B24 | same | ✓ |
| Leave one member out: middle 50 of 50 | 50 of 50 | ✓ |
| Present at end of high band −0.12 to +0.23 | −0.12, +0.10, +0.07, 0.00, +0.13; +0.17, +0.09, +0.15, +0.15, +0.23 | ✓ |
| Added in middle band 0.49 to 0.68 | 0.64, 0.54, 0.58, 0.55, 0.49; 0.59, 0.68, 0.63, 0.60, 0.52 | ✓ (but see 5.2) |
| Added after 0.23 to 0.48 (A 0.35 to 0.48, B 0.23 to 0.25) | A 0.48, 0.37, 0.35, 0.45, 0.38; B 0.24, 0.23, 0.23, 0.25, 0.25 | ✓ |
| Min's largest spread on path 1.02 to 1.10, high to middle noise | 1.021 to 1.102, at t = 0.605 to 0.208 | ✓ |
| Peak falls below 1 near t = 0.2 to 0.35 | from t = 0.208 (A20, A21, A24), 0.355 (A22, B20 to B23), 0.122 (A23), 0.605 (B24) | ✗ range: 0.12 to 0.60 |
| Peak's spread falls to 0.58 to 0.81 at the end | A 0.640, 0.674, 0.586, 0.809, 0.678; B 0.582, **0.550**, 0.581, 0.619, 0.588 | ✗ 0.55 to 0.81 |
| Min's stays near 0.90 to 1.04 | 0.904 to 1.040 | ✓ |
| Last steps (t < 0.003) undo a sliver; final 0.96 to 1.00 of largest | g largest at t = 0.0001 to 0.0029; end/largest A 0.988, 0.988, 0.960, 0.998, 0.991; B 0.971, **0.948**, 0.966, 0.974, 0.974 | ✗ 0.95 to 1.00 |
| Fall onset t = 0.07 to 0.21, middle 10 of 10; all samples same band 10 of 10 | fall 0.0715 to 0.208, middle 10 of 10; all-samples onset band middle 10 of 10 | ✓ |
| Chances of passing anyway (a) 1.000, (b) 0.989; A20 and A23 low 18% of redraws | same (seeded) | ✓ |

The B21 figures are visible in `trace_d24_n160.txt` directly (peak end 0.5495; g +0.3744 at t = 0.0029 against +0.3549 at the end).

### 4.2 F-033 (cell D)

| Claim | Recomputed | |
|---|---|---|
| Onsets 30: 0.0419 (s 0.28, low); 31, 32: 0.208; 33: 0.355; 34: 0.0715 (middle); 4 of 5 | same; script printed "4 of 5, holds" | ✓ |
| Leave one out 25 of 25 in own band | 25 of 25 (seed 30 low 5 of 5) | ✓ |
| Middle share 0.49 to 0.85; high −0.25 to +0.34; after 0.00 to 0.57 | 0.68, 0.85, 0.59, 0.66, 0.49; −0.25, +0.13, +0.27, +0.34, +0.11; 0.57, 0.02, 0.14, −0.00, 0.39 | ✓ |
| Min's finished spread 0.72 to 0.80 (A, B 0.90 to 1.04) | 0.724 to 0.804 | ✓ |
| Gap 0.11 to 0.19 (A, B 0.23 to 0.39) | 0.108 to 0.194 (A, B 0.232 to 0.386) | ✓ |
| Onsets spread wider, lean earlier in three seeds | 31, 32, 33 earlier than 0.122 | ✓ |
| Fall middle 5 of 5; all samples same band 5 of 5 | same | ✓ |
| Seed 30 low in 81% of redraws | 0.81 (middle 0.19) | ✓ |
| Seeds 30 and 34 smallest gaps (0.11, 0.13) and latest onsets | 0.108, 0.126; onsets t = 0.042, 0.072 | ✓ |
| Centres (plan): min 20,126; peaks 27,172 to 49,530 | member steps 18,126 to 22,126; peaks 25,172–29,172 to 47,530–51,530 | ✓ |

(The cell D run of `h2_trace_prior.py` prints "chance (a) 0.736 (b) 0.778"; as F-033 says, those lines are meaningless for cell D and were not read.)

## 5. Wording

### 5.1 "Starts at middle noise"

The onset is where **half** of the final gap is reached on a deterministic path, read on a coarse grid. Where the gap first appears is earlier, and where most of it is made is later:

| Fraction of g_end first held from | Cell A (s_t) | Cell B (s_t) | Cell D (s_t) |
|---|---|---|---|
| 10% | 0.62 to 0.89 | 0.83 to 0.98 | 0.56 to 0.99 |
| 50% (interpolated) | 0.38 to 0.47 | 0.55 to 0.58 | 0.33 to 0.73 |
| 75% | 0.24 to 0.30 | 0.36 to 0.38 | 0.21 to 0.58 |

A tenth of the gap is already there at s_t ≥ 0.8 (the high band) in 12 of 15 seeds. With the onset rule at two thirds instead of a half, all five cell A seeds and cell D seeds 30 and 34 would be low; at one third, all seeds are middle except cell D seed 33 (high). So the gap builds gradually from s_t ≈ 0.9 to ≈ 0.2, and "middle" is where its half-way point falls. "Starts at" overstates; "half of it is in place by middle noise" (already in F-032's title) is accurate and should lead. (Read after the fact, deciding nothing.)

On the edges: cell A's onsets are at the last middle kept point (s_t = 0.365); the next kept point is already low (0.284). Interpolated, their half-way points are at s_t 0.38 to 0.47, inside the band. Cell D seed 30's onset is one kept point below the edge, but its interpolated half-way point is at s_t ≈ 0.33, also inside the band. So by interpolation all 15 seeds reach half at middle noise; by the rule, as fixed, 14 of 15. The rule stands and the count stays 4 of 5; the interpolation only says seed 30's miss is as much a grid effect as a shift.

### 5.2 The shares

- "Added in the middle band" is g(s_t = 0.365) − g(s_t = 0.838), so it spans s_t 0.84 to 0.37, not 0.8 to 0.3. "Added at low noise and in the final step" includes the step from 0.365 to 0.284, which is mostly inside the middle band. Including that step in the middle share would raise it to 0.60 to 0.79 in A and B. The numbers are right; "while the noise size falls from 0.8 to 0.3" and "a quarter to a half is added at low noise" should name the kept points. "A quarter to a half" (0.23 to 0.48) is right as a number.
- "Too wide first": correct and now explained. The min's largest c on the path is 1.02 to 1.10 (at t = 0.605 to 0.208), the peak's 1.00 to 1.07; since the true path keeps c fixed (section 3.2), this is the network's across-axis score pushing outward at high to middle noise, then inward. "Slightly" is fair (B24's peak reaches only 1.001).
- The peak's spread falls below 1 (for good) at t = 0.12 to 0.60; 8 of 10 at 0.21 to 0.35.

### 5.3 The trend trap

The peak is later in training than the min in every seed (min members 18,126 to 29,172; peak members 25,172 to 92,286). On non-copies the squeeze does not recover after the peak: c at the end is lower at the fall than at the peak in 12 of 15 seeds and within 0.002 in the other 3 (A22, B21, D33), as F-026 found for cells A and B. The fall's gap from the min also reaches half at middle noise (15 of 15). So the traces cannot tell a squeeze that belongs to the dip from a squeeze that grows steadily with training; F-024's steady growth of score error below t = 0.6 points to the second. This does not undermine the *location* claim (where in sampling the min-to-peak difference builds up), but it does undermine any reading that the middle-noise squeeze is specific to the dip or to W's rise. F-032 says the fall "fits either reading"; it should say the squeeze on non-copies is as large (within 0.002) or larger at the fall.

Exploratory, not for citation: in cell D the two seeds whose peak is nearest the min in training (30 and 34, about 7,000 steps apart) have the smallest gaps and the latest onsets, as a steady trend would give.

### 5.4 Missing from F-033

In seeds 31 and 33 the gap is largest at t ≈ 0.008 and the last steps undo 13 to 15% of it (end/largest 0.85, 0.87; seed 32 0.93); in A and B at most 5%. This is why "added after" is near 0 there.

## 6. Replacement wording

### F-032

**Title:** Traced along sampling, the peak network's extra squeeze across the blob axis reaches half its final size at middle noise: by t = 0.07 to 0.12 (noise size 0.37 to 0.47) in 10 of 10 seeds; about half to two-thirds of it is added between noise sizes 0.84 and 0.37 (H2 cause, trace plan step 1)

**Claim** (keep the first two sentences; changes to the list):
- first bullet: unchanged, but begin "**the onset** (first kept point from which g stays at or above half its final value: where half the gap is in place, not where it first appears)".
- second bullet: "share of the final extra squeeze already present at the last high-noise kept point (t = 0.60, s_t = 0.84): −0.12 to +0.23; **added between it and the last middle kept point (t = 0.0715, s_t = 0.37): 0.49 to 0.68**; added after that, including the final step: 0.23 to 0.48 (cell A 0.35 to 0.48, cell B 0.23 to 0.25)".
- third bullet: "on the way, both networks first spread the samples slightly **too wide** (largest spread on the path 1.02 to 1.10 at the min, 1.00 to 1.07 at the peak, at high to middle noise); on the true path the spread across the axis does not move at all (derived, sceptic pass), so this is the networks' own score pushing outward. Then the peak's spread falls below 1 at t = 0.12 to 0.60 (8 of 10 at 0.21 to 0.35) and keeps falling to 0.55 to 0.81 at the end, while the min's stays near 0.90 to 1.04".
- fourth bullet: "the last few steps (t below 0.003) undo a sliver of the gap (the final value is 0.95 to 1.00 of its largest)".
- fifth bullet: unchanged.
- add: "Reported after the fact, deciding nothing: a tenth of the gap is already present at noise size 0.8 or above in 8 of 10 seeds, and three quarters is reached at 0.24 to 0.38; with the onset at two thirds of the gap instead of half, cell A's onsets would be low noise."

**Limits** (replace): exploratory; both cells seen before. The path is deterministic, so a squeeze made at middle noise is carried to the end and later steps add to it; the onset is where half the gap is reached, not where it starts (a tenth is there at high noise in most seeds) or where all of it is made (a quarter to a half is added after s_t = 0.37). The bands are coarse (four kept points each for high and middle); cell A's onsets are at the last middle kept point. The peak is always later in training than the min, and on non-copies the squeeze is as large (within 0.002) or larger at the fall than at the peak in 10 of 10 seeds, with the fall's gap also reaching half at middle noise: so this locates where in sampling a squeeze that grows steadily through training builds up, consistent with F-024's steady growth of score error below t = 0.6, and does not show that it is specific to the dip. Copy status is decided at the end. It says at which noise level the finished network's samples get too narrow, not why training makes the network do this. One data family, SGD, width 128.

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-032-F-033.md`): order clean (script `b62f3b8` pushed ten seconds before step 1, unchanged since); the script matches the plan and its self-test passes; section 2 holds, and more strongly (with the true score x⊥ does not move along the path); every figure reproduces except two ranges (peak's end spread 0.55, not 0.58; final/largest 0.95, not 0.96); "starts" replaced by "reaches half"; the band shares name their kept points; the trend trap stated.

### F-033

**Title:** Confirmed at d = 32, with no seed to spare: the peak's extra squeeze reaches half its final size at middle noise in 4 of 5 cell D seeds; the fifth reaches it one kept point lower; a pass was near certain in advance (H2 cause, trace plan step 3, cell D)

**Claim:** keep. **Reported, deciding nothing** (add at the end): "In seeds 31 and 33 the gap is largest near t = 0.008 and the last steps undo 13 to 15% of it (in A and B at most 5%). Found by the sceptic pass after the fact: interpolated between kept points, seed 30's half-way point is at s_t ≈ 0.33, inside the middle band; the rule reads kept points and its count stays 4 of 5."

**Limits** (keep, replacing its last two sentences): "The limits of F-032 stay: deterministic path, onset at half the gap, coarse bands, copy status decided at the end, one data family, SGD, width 128. On non-copies the squeeze is as large (within 0.002) or larger at the fall than at the peak in 5 of 5 cell D seeds, so, as in A and B, this locates where in sampling a squeeze that grows with training builds up, not something specific to the dip, and not why training produces it."

**Sceptic:** passed with changed wording, 1 Jan 2027 (`docs/research/sceptic-F-032-F-033.md`): order clean (prediction `0ec0673` pushed 68 minutes before the cell D run; script unchanged since `b62f3b8`); the rule is section 6's, applied exactly; every figure and both chances (1.000, 0.989) reproduce; "starts" replaced by "reaches half"; seed 30's interpolated half-way point and the late undo in seeds 31 and 33 added.

### Plan section 9 (replace the last two sentences)

"Across the 15 seeds of three cells, the peak network's extra squeeze across the blob axis reaches half its final size at middle noise in 14 by the rule (15 if interpolated between kept points), having begun at high noise in most seeds, and about half or more of it is added between the kept points at s_t = 0.84 and 0.37. On non-copies the squeeze is as large (within 0.002) or larger at the fall than at the peak in every seed, so this locates where in sampling a squeeze that grows through training builds up, not a dip-specific event. Sceptic: passed with changed wording (`sceptic-F-032-F-033.md`)."

## 7. What a committed reader must print before citation

A committed reader (reading only the three trace CSVs) should print, per seed: g_end; the onset and its band; leave-one-out bands; member-redraw band frequencies; the three band shares (naming the kept points they span); the 10%, 50% and 75% crossings in s_t (interpolated); the onset at one third and two thirds; the min's and peak's largest c on the path and where; the first t from which the peak stays below 1; c at the end for min, peak and fall; where g is largest and end/largest; fall and all-samples onsets. Per cell: the ranges used in F-032 and F-033. And both chances of passing anyway (1.000, 0.989). `h2_trace_prior.py` already prints the shares, redraws and chances; the rest (crossings, other fractions, the fall's c against the peak's, end/largest, the peak's first time below 1) is not printed by any committed script today.
