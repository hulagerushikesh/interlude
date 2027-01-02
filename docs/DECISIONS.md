# Decisions

Dated decisions, newest last. Add an entry whenever a choice is made between real alternatives. An entry says what was decided, what the alternatives were, why, and who decided.

## Entry format

```
## D-000  Short title
Date: YYYY-MM-DD
Decided by: owner | research | build
Decision: one or two sentences.
Alternatives: what else was considered.
Why: the reason.
Revisit if: what would reopen it.
```

---

## D-001  Decisions already made in the spec (version 0.1)
Date: 2026-11-13
Decided by: owner (recorded by the research track from `docs/PROJECT_SPEC.md`)
Decision: the following were fixed before any session ran.
- Project: Interlude replaces the earlier Proofmark and Pennyweight ideas, which were dropped (spec header).
- Question: what a diffusion model has learned between generating well and copying, and why quality can dip and recover there (section 3).
- Kind of work: theory tested by small experiments on synthetic data with known formulas; no real image data or large models until after Gate G2 (sections 1, 4.1).
- Budget and hardware: $0; the owner's laptop CPU; free GPU notebooks optional (section 7).
- Run limit: every experiment prints a time estimate first; any run over 2 hours needs the owner's approval; sweeps are resumable; start at d = 2 and n up to 512 (section 7).
- Data: Gaussian mixtures in d ∈ {2, 8, 32} with 2 to 8 components; a circle, a sphere and a curled sheet embedded in d dimensions; n ∈ {64, …, 4096} drawn once per seed (section 4.1).
- Notation: x_t = a_t x_0 + s_t ε, smoothing width h (section 4.2).
- Models and training: small residual MLPs of about 10⁴ to 10⁶ parameters; denoising score matching; SGD with momentum and Adam; checkpoints at logarithmically spaced steps; at least 5 seeds for any setting behind a claim (section 4.3).
- Sampler: probability-flow ODE with fixed settings (section 4.4).
- Integrity rules: exploration separated from confirmation; predictions written in `ANALYSIS_PLAN.md` before confirmation runs; all seeds reported; numbers only from scripts; null results reported (sections 4.5, 4.6).
- Study programme: units U1 to U5 and reproductions R1 to R3, a note for each (section 5).
- Gates: G0, G1, G2 as in section 6. The owner makes every gate decision.
- Stack: Python 3.12 with uv; NumPy, SciPy, PyTorch on CPU; YAML configs validated by Pydantic; Parquet with DuckDB; Matplotlib; pytest and hypothesis; ruff, pyright, pre-commit, GitHub Actions; Astro with MDX and KaTeX; LaTeX (section 9).
- Roles: research, build and sceptic sessions with separate ownership, talking only through `FINDINGS.md` and `REQUESTS.md` (TRACKS.md).
Alternatives: not recorded in the spec, beyond the two dropped projects.
Why: see the spec.
Revisit if: a gate decision or a `G0_RECOMMENDATION.md` item changes one of them. Several are questioned there (starting dimension, sampler, evaluation points, the smoothing family).

## D-002  Project folder and source files
Date: 2026-11-13
Decided by: research (needs the owner's confirmation)
Decision: the project lives at `Quant/interlude`. `CLAUDE.md`, `docs/PROJECT_SPEC.md`, `docs/TRACKS.md` and `docs/DESIGN.md` were copied unchanged from the newest files in Downloads that carry the Interlude name (`CLAUDE_5.md`, `PROJECT_SPEC_4.md`, `TRACKS_3.md`, `DESIGN_4.md`).
Alternatives: the older files in Downloads with the same base names; they describe Pennyweight and Proofmark.
Why: only these four mention Interlude, and the kickoff file beside them says to discard the earlier ones.
Revisit if: the owner meant different versions.

## D-003  Final-report format for session 1
Date: 2026-11-13
Decided by: research (needs the owner's ruling)
Decision: session 1 ends with the report format in the project `CLAUDE.md`, and puts the long answers in `docs/research/G0_RECOMMENDATION.md`.
Alternatives: the owner's personal report format for all projects.
Why: the kickoff prompt asked for the project format by name.
Revisit if: the owner says which format this project should use (question 11 in the G0 file).

## D-004  Hypotheses reworded as proposals, not changed
Date: 2026-11-13
Decided by: research
Decision: `HYPOTHESES.md` version 0.2 carries narrowed wordings marked as proposals; spec section 3 was not edited.
Alternatives: edit the spec; or leave the hypotheses as in the spec and list changes only in the G0 file.
Why: TRACKS.md gives every gate decision to the owner, and the spec is the source of truth until edited.
Revisit if: the owner decides Gate G0.

## D-005  Gate G0 decided: proceed with narrowed hypotheses
Date: 2026-11-14
Decided by: owner
Decision: the owner accepted the Gate G0 recommendation. Gap 1 (what the learned score is in the window) is partly open; gap 2 (the quality dip) is still open; gap 3 (which noise levels turn sample-specific first) is partly open. The wordings of H1, H2 and H3 in `docs/research/HYPOTHESES.md` version 0.2 are now in force and replace spec section 3, which carries a note pointing there.
Alternatives: finish the remaining reading before deciding; or keep the spec's original wordings.
Why: evidence in `docs/research/G0_RECOMMENDATION.md` part 3.
Revisit if: the unread papers (four from spec section 2.1, and `RELATED_WORK.md` part F) or the weekly literature watch turn up work that closes a gap. The decision was taken with that reading unfinished.
Update, 14 Nov, after the remaining reading: verdicts unchanged; see the addendum in `G0_RECOMMENDATION.md`.
Not decided by this entry: questions 1 to 7 and 9 to 13 in `G0_RECOMMENDATION.md` part 4 (hardware, background, starting dimension, report format, study-unit code, remote repository). The other spec problems listed in part 2 of that file are also still open.

## D-006  Hardware
Date: 2026-11-14
Decided by: owner (a fact supplied by the owner)
Decision: all runs are sized for a MacBook Air with an Apple M2 chip and 8 GB of memory.
Alternatives: free GPU notebooks remain optional under the spec; whether the owner has used one is still unanswered.
Why: it is the owner's machine and the budget is $0.
Revisit if: the machine changes. Consequences for the build track (no fan, shared memory, timing runs of at least 20 minutes) are in the hardware note in `docs/research/G0_RECOMMENDATION.md`. No timing has been measured yet.

## D-007  Reading order on 14 November
Date: 2026-11-14
Decided by: research
Decision: the four spec papers were read to the end of their main text and the theorem statements of the lazy-regime paper were read; the other follow-up papers were opened only far enough to place them (abstract or one section each), and proof appendices were skipped throughout.
Alternatives: read every follow-up paper in full, which is several hundred pages.
Why: the aim was to learn whether any of them changes a Gate G0 verdict. None does. Depth per paper is recorded in `RELATED_WORK.md`, and the ones that need a full read before specific later work are listed in its part F.
Revisit if: the owner wants any of them read in full now.

## D-008  H3 becomes a two-sided test
Date: 2026-11-14
Decided by: owner
Decision: H3 no longer assumes that lower noise levels turn sample-specific later. It predicts a monotone power law in the noise level inside the informative band and lets the sign of the slope decide between "low noise last" and "low noise first". `HYPOTHESES.md` is now version 0.3.
Alternatives: keep the one-sided wording accepted at Gate G0.
Why: one published scaling argument gives "low noise last" (Favero et al., appendix E, eq. 18), and the bump-fitting rate in a second theory points to "low noise first" (Latourelle-Vigeant et al., section 3.2). The second direction is the research track's inference from a cited formula, not a statement read in that paper, and should be checked against the paper's theorems before it is quoted anywhere public.
Revisit if: a full read of Latourelle-Vigeant et al. shows the inference is wrong. H3 would still be testable but would lose its second picture.
Not decided by this entry: the participation-ratio definition of the informative band, and whether R3 targets the Li and Chen window first. Both remain proposals in the G0 addendum.

## D-009  Scaffold choices
Date: 2026-11-14
Decided by: build, under a plan the owner approved
Decision:
- Noise schedule: a_t = e^(−t), s_t = √(1 − e^(−2t)), the continuous-time variance-preserving process.
- The exact scores are written in PyTorch at double precision, and refuse single-precision input.
- Parquet files are written through DuckDB; the command line uses Python's built-in argparse. No package outside the spec's stack was added. PyYAML is counted as part of "YAML configs".
- Results layout: `<root>/tables/<table>/<run_id>/<part>.parquet`, one part per checkpoint, written under a temporary name and renamed, never overwritten.
- A run id is the config's name, a 12-character hash of every setting, and the seed.
- Every random draw comes from a stream fixed by the seed and a short purpose name.
- Fake runs write under `results/fake/`, never into the real tables.
- Every config carries a training-noise setting, default "fresh" (spec problem N1).
- Three small additions to the spec's layout: `config.py`, `fake.py` and `seeding.py` inside the package.
- On Linux the project installs the CPU-only build of PyTorch.
Alternatives: the discrete-step schedule of the original image papers; NumPy formulas with PyTorch only in tests; pyarrow; a command-line library; one file per table that grows.
Why: the continuous schedule is the one used by the two papers R2 and R3 reproduce (Bonnaire et al. eq. 1; Biroli et al. eq. 1). PyTorch formulas can be compared directly with a network's output later and differentiated in tests. Single precision gives wrong copying scores at low noise without any warning. One file per part makes resuming and "never overwrite" simple.
Revisit if: R2 needs a different schedule to match its source; evaluating scores on many points at once runs out of memory (the formulas hold all point-to-training-point differences at once).

## D-010  Remote repository and website
Date: 2026-11-14
Decided by: build, on the owner's instruction ("create a git repo, push the local stuff and also create a website"). The owner was away, so the choices below were made without a plan being approved first. Each one is the owner's to change.
Decision:
- The repository is on GitHub and is private. Nothing is public.
- The website is in `web/` and is not published anywhere. Publishing needs the owner's yes.
- The site is built with Astro 7, which needs Node 22.23.4 or newer. This laptop's default Node is older, so the site commands are run with the Node 26 that Homebrew already installed. Nothing on the system was changed.
- Mathematics is rendered when the site is built, with KaTeX, so pages ship no JavaScript. Astro 7's default Markdown processor does not render mathematics, so the site uses the `unified` processor from `@astrojs/markdown-remark`.
- Additions beyond the spec's stack, all free and used only to build the site: `@astrojs/markdown-remark`, three `@fontsource` packages (the fonts DESIGN.md names, served from the site itself), and `@astrojs/check`, `typescript` and `@types/node` for the type check.
- The site's address is not fixed. It is read from two environment variables when the site is built.
- The site shows no figure and no result, because none exists that a script produces from stored runs. Pages for notes exist; no note is written. The reading table and the hypothesis statuses are read from `RELATED_WORK.md` and `HYPOTHESES.md` when the site is built, and the build stops if `HYPOTHESES.md` moves on from version 0.3.
- The About page names no author and says that an AI model is used in the work.
- `web/scripts/check-site.mjs` runs after every build and in the GitHub checks: text contrast in both themes, no JavaScript on any page, the font budget, internal links, banned wording, and heading order.
Alternatives: a public repository (free hosting on GitHub Pages needs one); waiting for the owner before building; an older Astro that runs on the default Node; loading KaTeX in the browser; system fonts.
Why: private is the choice that can be undone, and the study notes record where the owner needed hints. Building now loses nothing because nothing is published.
Revisit if: the owner wants the repository public, wants the site published, or wants the author named or the AI statement worded differently.
Not done: the DESIGN.md step of showing the owner the pages at three widths, in both themes and in print, before the design is taken as accepted. The pages were checked that way by the build track only.

## D-011  Sampler, copy test, network, and measured training speed
Date: 2026-11-14
Decided by: build, after the owner approved the first two strengthening proposals ("Yes, start both")
Decision:
- Sampler: the probability-flow ODE, dx/dt = −x − score, followed backwards with Heun's method on times that shrink by a fixed ratio, then one denoising step to remove the last noise. Tested against a case solved by hand; its error falls fourfold when the number of steps doubles.
- Copy test: Bonnaire et al. eq. 6 with k = 1/3, as recorded in `RELATED_WORK.md` B1.
- Network: three residual blocks of width 128, 103,304 parameters for d = 8, predicting the added noise. Starting weights come from the run's own random stream. It can run in single or double precision.
- Training step: the whole training set at every step with fresh noise.
- Reproduction R1 exists as tests of the sampler, not as a finding (request R-003).
Measured on the owner's laptop (MacBook Air M2, 8 GB, CPU), command `uv run interlude time-training`, d = 8, momentum 0.95, learning rate 0.006:

| n | Precision | Steps per second | Hours per million steps |
|---|---|---|---|
| 128 | single | 903 | 0.31 |
| 128 | double | 544 | 0.51 |
| 1024 | single | 257 | 1.08 |
| 1024 | double | 119 | 2.34 |
| 4096 | single | 69 | 4.01 |
| 4096 | double | 30 | 9.41 |

Each row is one 8-second measurement. A separate 20-minute run at n = 4096 in single precision (`--sizes 4096 --sustain-minutes 20`) started at about 83 steps per second and settled at about 69 over its last five minutes, 16% slower, so plan with the settled figure. Other programs were open on the laptop during both measurements.
What this means: the source paper trained for up to 4 million steps. At n = 4096 that is about 16 hours here in single precision and about 38 hours in double. At n = 128 it is about 1.2 hours. So reproduction R2 fits on this laptop at small n, and its largest size needs either an overnight run the owner approves, fewer steps, or a free GPU notebook.
Alternatives: a stochastic sampler (the source paper used 1,000 Euler–Maruyama steps); double precision everywhere; minibatches.
Why: the ODE sampler is the one spec section 4.4 names. Single precision is more than twice as fast, and the network's output is converted to double before it is compared with the exact scores.
Placeholders, for the research track to settle before any real run (request R-003): how training draws its times (log-uniform between 0.001 and 3) and the optimiser's numbers (copied from the source paper for timing only).
Revisit if: R2 does not reproduce with the ODE sampler; single precision turns out to distort scores at low noise.
Not measured: sampling time inside a training run, checkpoint saving, the laptop's GPU, and whether results differ between precisions.
Superseded in part (15 Nov): the network, the time-draw placeholder and the speed table are replaced by D-015.

## D-012  Looking after the laptop
Date: 2026-11-14
Decided by: owner ("make sure that you will not break the laptop with higher computation").
Decision: one heavy job at a time; the owner is asked before any job expected to keep the processor busy for more than 30 minutes; a job's memory stays well under 4 GB; nothing is left running when a session ends. The rule is in `CLAUDE.md` under "Money and compute". The 2-hour limit built into the command line stays as a second guard.
Why: the laptop is a MacBook Air with 8 GB of memory and no fan. Heavy work does not damage it: the machine slows itself down when it gets hot (measured: 16% slower after 20 minutes, D-011). The real costs are a hot, slow laptop the owner cannot use meanwhile, and memory pressure if a job is too large.
Revisit if: a free GPU notebook is adopted for long runs.

## D-013  Copy baseline, training times, and writing up R1
Date: 2026-11-15
Decided by: owner, agreeing the research track's proposed answers to request R-003 ("Yes, agree all").
Decision:
- Every copy share is stored next to a chance baseline measured on fresh draws from the true distribution, with the same training set and the same test. Copying is claimed only where the share is clearly above its baseline across seeds, and only at d = 8 or higher. d = 2 is for exploration and pictures.
- Training draws one of 1,000 DDPM steps evenly, with the noise rate rising evenly from 0.0001 to 0.02, and converts it to Interlude's time by t = −½ log ᾱ (Bonnaire et al. eq. 21, appendix A.1). The paper does not say how its mixture experiment drew times; this is an inference from its face experiments. It replaces the placeholder in D-011.
- Reproduction R1 is written up as an exploratory finding at the small size the tests use.
Why: the k^d chance rate is only a guide for real samples; the placeholder time draw put far more weight on low noise than the paper's setup and none above t = 3; R1 costs seconds.
Revisit if: R2 does not reproduce. The time draw is the first thing to vary.

## D-014  How the generalisation and memorisation times are read
Date: 2026-11-15
Decided by: owner, agreeing the research track's proposal ("Yes, agree").
Decision: the rules in `docs/research/TIMESCALES.md`, fixed before any R2 run.
- Memorisation time: the first checkpoint at which the lower end of the 95% Wilson interval of the copy share lies above the upper end of the chance baseline's interval (D-013), still true at the next two checkpoints. Used only at d = 8 or above.
- Generalisation time: the first checkpoint at which the sliced Wasserstein distance to fresh draws is at or below a floor F, still true at the next two checkpoints. F is the largest of 20 distances between two independent sets of fresh draws of the same size.
- Both are recorded as a bracket between two checkpoints, or as "later than the last checkpoint". The step of the smallest distance, a 10%-of-the-way reading, the train/test loss split and the KL estimate (Bonnaire et al. eq. 28) are reported beside them but do not decide Gate G1.
Why: Bonnaire et al. read both times by eye, with no numeric threshold (sections 2 and B.2). A rule written before the data cannot be tuned to it. Sliced Wasserstein needs no assumption that the learned score is accurate, which the paper's KL estimate does.
Revisit if: the floor is never reached for any n at sizes the laptop can train. Any change is a new decision, and every run is then re-read with the new rule.

## D-015  The source paper's network and the agreed time draw
(Superseded in part by D-020: the activation, the skip, the time code and the draw of step 0 now follow the authors' code.)
Date: 2026-11-15
Decided by: build, doing request R-004 and answer (b) of D-013.
Decision:
- Network: one layer in (d to W), three residual blocks, one layer out (W to d). Each block first adds the time code to its input h, then returns LayerNorm(h + second(silu(first(h)))), where first and second are fully connected W-to-W layers. Parameter count W(2d + 13) + d + 6W², equal to Bonnaire et al.'s formula (appendix B.1, as recorded in `RELATED_WORK.md` B1) for every d and W tested: d = 1, 2, 8, 16, 50 and W = 2, 16, 64, 128, 256. 102,024 for d = 8, W = 128 (was 103,304).
- Time code: W fixed waves, sines and cosines of (frequency × log t), frequencies spaced evenly on a log scale from 1/8 to 16. It has no weights, which the paper's count requires: every parameter in the formula is accounted for by the layers and the three layer norms.
- Training times: each point's time is one of 1,000 DDPM steps picked evenly; β rises evenly from 0.0001 to 0.02; t = −½ log ᾱ with ᾱ the running product of (1 − β). Times run from 0.00005 to about 5.03. Tested against a step-by-step product and for evenness over steps.
Choices the record does not fix, made here and open for the research track to confirm against Fig. 8: the time code is fed log t rather than t or the step number; the activation is SiLU, inside the block between the two layers only; the layer norm acts on the sum after the skip. The parameter count is the same under every one of these alternatives, so the count test cannot tell them apart.
Alternatives: a learned layer on the time code (breaks the count); the step number as the time input (ties the network to one schedule, and the sampler uses continuous times); keeping log-uniform times (D-013 replaced it).
Measured on the owner's laptop with `uv run interlude time-training` (d = 8, momentum 0.95, learning rate 0.006, the new network and time draw), peak memory 0.5 GB:

| n | Precision | Steps per second | Hours per million steps |
|---|---|---|---|
| 128 | single | 876 | 0.32 |
| 128 | double | 531 | 0.52 |
| 1024 | single | 285 | 0.98 |
| 1024 | double | 111 | 2.51 |
| 4096 | single | 51 | 5.42 |
| 4096 | double | 31 | 9.08 |

Each row is one 8-second measurement with other programs open. Against D-011 the small sizes are unchanged within noise; n = 4096 in single precision is about a quarter slower (51 against 69 steps per second), which the extra layer-norm work may explain but one 8-second measurement cannot separate from noise. The 20-minute warm-up check was not repeated; D-011 found the settled rate 16% below the first minutes, so the n = 4096 figure may settle lower still.
What this means: 4 million steps at n = 4096 is now about 22 hours in single precision (was 16); at n = 128 about 1.3 hours, unchanged.
Why: R-004 (a different network may learn on a different timescale) and D-013.
Revisit if: the research track reads Fig. 8 differently on any of the three open choices; R2 does not reproduce.

## D-016  The training experiment: checkpoints, resuming, copy share and its baseline
Date: 2026-11-15
Decided by: build, under a plan the owner approved ("Yes, build it").
Decision:
- A new config kind, `experiment: kind: train`, holds the network size and precision, the optimiser (full-batch SGD: learning rate, momentum), the checkpoint steps, the number of samples M per checkpoint, the sampler's start time, end time and step count, and the copy threshold k. Every number in it is the research track's to set in `configs/`. Training noise must be "fresh"; "fixed" is refused until it is built. The time draw is D-013's and is not a setting yet (R-005 asks whether it should be).
- `interlude plan` and `interlude run` take the new kind; real runs write under `results/`, not `results/fake/`. The 2-hour guard (D-012) applies unchanged.
- A checkpoint holds the weights, the optimiser's momentum and the position of the training random stream, written under a temporary name and renamed, never overwritten. A stopped run started again loads its latest checkpoint and finishes with exactly the same weights and numbers as a run that never stopped (tested by stopping at step 5 both before and after the checkpoint is saved).
- At each checkpoint: M samples from the network by the probability-flow ODE, starting from a standard Gaussian at t_start, then one denoising step at t_end; their copy share by Bonnaire et al. eq. 6. The chance baseline (D-013) is the copy share of M fresh draws from the true distribution against the same training set; it does not depend on the step, so it is measured once per run, from its own random stream, and stored in every row.
- One new column, `sample_metrics.copy_baseline`, as D-013 requires. Parts stored before it existed read back with it missing; nothing stored is rewritten.
- Score errors, sliced Wasserstein, the distances and the KL estimate stay missing until their definitions are agreed (R-005). No `timescales` row is written: the two times are read afterwards by the D-014 rule, which is analysis.
- The run-time estimate times 20 training steps and one round of sampling on a throwaway network, scales training by the last checkpoint step and sampling by the number of checkpoints, and adds a fifth to training for the warm-laptop slowdown measured in D-011.
Alternatives: start sampling from noised true draws, as R1 did with exact scores (it would give the sampler knowledge of the true distribution that a trained model lacks; a_t is 0.05 at t = 3, so the difference is small either way); measure the baseline at every checkpoint (same number, more time); save only the weights (resuming would not reproduce the run, because momentum and the random stream would restart).
Measured once on the owner's laptop (CPU, single precision, d = 8, W = 128): sampling 2,000 points with 300 ODE steps takes about 1.1 seconds per checkpoint, so 40 checkpoints add under a minute. For R2's pilot at n = 128 (4 million steps, 40 log-spaced checkpoints, D-015 speeds) `interlude plan` estimates about 91 minutes. A 2,000-step run at that size finished in about 7 seconds of work, peak memory 0.4 GB. These are sizing checks, not results.
Why: `PROGRESS.md` and `R2_DESIGN.md`: R2 cannot run without checkpoints, resuming and per-checkpoint measurements.
Revisit if: R-005 changes what is stored; the research track wants the time draw or the sampler start as settings.

## D-017  Measurement columns may be empty
Date: 2026-11-15
Decided by: the owner ("Yes, allow empty"), answering request R-002.
Decision: the measurement columns stored as "value or missing" may stay empty when no honest value exists: `best_width` and `err_after_fit` in `score_errors`, all five measurements in `sample_metrics` (and `copy_baseline`), and both steps in `timescales`. An empty column means "not measured" or "does not exist for this run" (for example a KL estimate on data that is not a mixture, or a memorisation time for a run that ends before copying starts). It never stands for zero, and no placeholder number is ever stored in its place.
Alternatives: store a placeholder number such as 0 or -1 (forbidden by the integrity rules, and easy to mistake for a result); require every column to hold a value (impossible for the cases above).
Why: R-002; spec section 11 does not say; the integrity rules forbid invented numbers.
Revisit if: the research track names a column that must always hold a value for a given experiment kind; then that kind should refuse to finish without it.

## D-018  Definitions of the per-checkpoint measurements
Date: 2026-11-15
Decided by: the owner ("Yes, agree all"), answering requests R-005 and R-001 with the research track's proposed answers.
Decision: the full definitions are the "Proposed answers" under R-005 and R-001 in `REQUESTS.md`. In short:
- Sample measurements use M = 10,000 samples per checkpoint (was 2,000 in `R2_DESIGN.md`).
- Sliced Wasserstein: power 2, 512 unit directions fixed per run, against a reference set of M fresh draws fixed per run. The D-014 floor F (largest of 20 fresh-versus-reference distances) is stored in a new column `sample_metrics.sw_floor`.
- `dist_to_train` and `dist_to_true`: mean nearest-neighbour distance from each sample to the training set, and to a fixed set of n fresh draws.
- `kl_estimate`: KL(model ‖ true) from the exact density of the ODE sampler, for mixtures only. This replaces the eq. 28 estimate that D-014 named as a secondary reading.
- `score_errors`: 16 times log-spaced from 0.001 to 3. Errors are scaled by s_t² and divided by d. Three point sets go in a new column `eval_set` (`train`, `fresh`, `path`), with 1,024 points each. Two more new columns: `gap` (copying versus true score) and `rho` (position ρ as a ratio of sums).
- Sampling starts from a standard Gaussian. The training-time draw becomes a config setting: the D-013 draw by default, log-uniform as the only alternative.
- Item M3 and the bias-variance split are deferred to H1.
Alternatives: M = 2,000 (a sizing check showed it cannot see a 10% shift of the blob centres); directions redrawn at each checkpoint (adds noise across checkpoints); Bonnaire et al. eqs. 26 to 28 for KL (assumes an accurate score); unscaled score errors (dominated by the lowest noise levels, item M4).
Why: R2 and Gate G1 need τ_gen (D-014), and H1 and H3 need the score errors. Stored results are never rewritten, so these are fixed before the first real run.
Revisit if: the build track measures the exact-density KL at more than a few times the sampling cost (then compute it every fourth checkpoint, as the answer allows); or W(τ) never reaches F for any n.

## D-019  How the D-018 measurements are built
Date: 2026-11-15
Decided by: build, under a plan the owner approved ("Yes, build it").
Decision:
- Config: `experiment.time_draw` is `ddpm` (D-013, the default) or `log_uniform` with `t_low` and `t_high`. `experiment.measure` holds the D-018 numbers as defaults: 16 score-error times log-spaced from 0.001 to 3, 1,024 points per set, 512 directions, 20 floor sets, KL every 4 checkpoints. The score-error times must lie between the sampler's end and start times. `process.times` is not used by the `train` kind.
- New columns: `sample_metrics.sw_floor`; `score_errors.eval_set`, `gap`, `rho`. Older parts read back with them missing (D-017). `best_width` and `err_after_fit` stay missing (D-018 defers them to H1). `rho` is missing if the copying and true scores agree at every point, because the ratio does not exist then.
- Fixed per run, each from its own stream of the seed: the 512 directions, the reference set, the 20 floor sets, the n fresh draws for `dist_to_true`, the clean points of the `train` and `fresh` sets, and the starts of the `path` set. The clean points are the same at every time; the noise added is drawn separately for each time. The `train` set uses every training point as evenly as possible: random orderings of all n joined until there are 1,024 (with n = 128, each point 8 times with different noise).
- The `path` set is its own 1,024-point sampler run from its fixed starts, so it is the same points at every checkpoint. All sampling now uses the sampler's geometric grid with the 16 times added (a grid time within a relative 1e-9 of one is replaced), so paths pass those times exactly. This changes D-016's grid by up to 16 steps.
- KL: measured on the owner's laptop (throwaway network, d = 8, W = 128, 2,000 points, 300 steps), the exact density costs 15 times plain sampling with reverse-mode derivatives (30 times with forward mode). That is more than a few times, so by D-018's rule KL is computed at checkpoints 1, 5, 9, ... and always at the last. It starts from the same points as that checkpoint's samples but is integrated in a separate pass, so the samples themselves are identical whether or not KL is due. KL is missing if the final denoising step folds space over (determinant not positive), because the density formula then does not apply.
- Distances and the copy test are worked out 1,024 samples at a time, so memory stays low at n = 4,096.
Measured once on the owner's laptop, as sizing checks, not results: one full checkpoint at M = 10,000 with KL, n = 128, plus the run's fixed sets, took about 110 seconds with peak memory 1.0 GB. `interlude plan` estimated about 3 minutes for that, so the estimate is on the high side. For the R2 pilot at n = 128 (4 million steps, 40 checkpoints) it now estimates about 116 minutes (was 91 in D-016), under the 2-hour limit.
Tests: each measurement on a case with a known answer (`tests/test_measurements.py`): sliced Wasserstein by hand, for a reordered copy (0) and a shifted copy (exact); nearest distances by hand and for copies (0); score errors by hand, rho = 0 at the true score, 1 at the copying score, 1/2 halfway; the sampler's log density against the closed form for Gaussian data; the network's Jacobian against automatic differentiation.
Alternatives: take the path set from the first 1,024 of each checkpoint's samples (cheaper, but different points at each checkpoint, against R-001); compute KL from the same pass as the samples (saves one pass of about 6 seconds, but the samples would then differ in rounding between checkpoints with and without KL); KL on fewer samples (D-018 says M).
Why: D-018, R-005, R-001.
Revisit if: the estimate and the measured time drift apart on a real run; KL is missing at many checkpoints.

## D-020  The network and training follow the authors' code (R-006)
Date: 2026-11-15
Decided by: build, doing request R-006 under a plan the owner approved ("Yes, build it").
Decision: the five changes of R-006, from the authors' code (`TinyModels.SimpleTimeModel`, `Utils/Diffusion.py`, `Utils/GMM_data_scores.py` at commit de6d4c3; `RELATED_WORK.md` B1). Build also read `TinyModels.py` at that commit: GELU is constructed with no arguments, so PyTorch's exact form is used, and the layer norm has default settings.
- Each block is LayerNorm(h + second(GELU(first(h + code)))): GELU, and the skip carries h without the time code.
- The time code is the authors' table on the zero-based DDPM step k: column j is cos (even j) or sin (odd j) of k × 10⁻⁴^(2⌊j/2⌋/W). Between steps, k grows in proportion to t (log ᾱ straight between neighbouring steps), an inference because their sampler uses whole steps only. Times outside the 1,000 steps (about 5.0e-5 to 5.03) are refused. Times reach the network in double precision so that a whole step gives a whole k exactly; the code is then cast to the weights' precision. The sampler works the code out once per time, since every point shares it.
- Training draws zero-based steps 1 to 999, never step 0 (`training_times`).
- New data setting `split`: "random" (default, unchanged, so R1 and F-001 are unaffected) or "equal", exactly n/K points per component, needing equal weights and n a multiple of K. Build set `split: equal` in both R2 pilot configs, as R-006 asks.
- The parameter count is unchanged (102,024 at d = 8, W = 128).
Speed re-measured on the owner's laptop (`interlude time-training --sizes 128 1024 4096`, CPU, about 10 seconds per setting), in steps per second and hours per million steps: n = 128 single 846 (0.33 h), double 406 (0.68 h); n = 1024 single 283 (0.98 h), double 128 (2.17 h); n = 4096 single 72 (3.87 h), double 29 (9.44 h). Within the run-to-run spread of D-015, except n = 4096 single, which came out faster.
Pilot estimates (`interlude plan`, after several timing runs had warmed the laptop): `r2_pilot_n128.yaml` about 2.2 hours, `r2_pilot_n256.yaml` about 2.8 hours (3.2 on an earlier try). Both are over the 2-hour limit, so each needs the owner's approval before it runs. For n = 128 the parts were: training about 94 minutes at 852 steps per second (124 minutes at 647 once the laptop was warm), KL about 115 seconds at each of 11 checkpoints (21 minutes), samples and score errors about 9 seconds at each of 40 checkpoints (6 minutes). The 116-minute estimate of D-019 was for the old network and the pilot as it was sized then.
Alternatives: keep D-015's guesses (a pilot on a network that differs from the source's in three places says less about the paper); feed the code a time-based input (not what the authors run); make "equal" the only draw for two blobs (would change R1's training sets if R1 were re-run).
Why: R-006, R2.
Revisit if: the authors' code changes after de6d4c3; the fractional step between whole steps turns out to matter (it can be checked by sampling with whole steps only).

## D-021  The training loss is the mean over points and coordinates (R-007)
Date: 2026-11-17
Decided by: build, doing request R-007, which the owner approved ("Yes, send it").
Decision: `noise_guess_loss` in `train/loop.py` now returns the mean of all n × d squared entries of (eps_guess − eps), as PyTorch's `nn.MSELoss()` does in the authors' code (commit de6d4c3). Before, it summed over the d coordinates and averaged over points, so it was exactly d times larger (8 times at d = 8). Under SGD with momentum and no weight decay that is the same as an 8 times larger learning rate (derived in R-007). The function that minimises the loss is unchanged, because a constant factor does not move the minimum. A test checks on a fixed input that the new loss equals the old one divided by d and equals `nn.MSELoss()`.
- Everything stored before this change (the R2 pilot `r2-pilot-n128-c434f8bad8dc-s0`, the n = 1024 check `r2-check-n1024-e74d14557bff-s0`, their checkpoints and tables, and every speed measurement) was made with the old loss and is left as it is. Speeds are unaffected: the work per step is the same.
- The score-error measurements (D-018, D-019) already divide by d, so they were per coordinate before and need no change.
- Run ids: `config.run_id` is the config's name plus a hash of the config's settings and the seed. It does not depend on the code version, so this change does not change any run id by itself. Running an unchanged config again would give the old run id; `interlude run` would then find the old run's stored parts and resume from or skip them instead of starting fresh. A rerun under the new loss therefore needs a new config (a new name, or any changed setting), as the hard rule "a changed config is a new run" already asks. Build did not change how run ids are made.
Alternatives: keep the summed loss and divide the learning rate by d in the configs (same training under plain SGD, but every learning rate in the configs would then differ from the source's numbers, and the stored loss values would stay d times the authors'); add the code version to the run id (would protect against this kind of mix-up in future, but changes every run id and how stored runs are found, so it is a separate decision for the owner).
Why: R-007; R2 copied six to seven times earlier than the source's Fig. 9, and the 8 times step size is the leading candidate.
Revisit if: the optimiser gains weight decay or becomes adaptive (Adam), where the loss scale and the learning rate are no longer interchangeable; the owner wants the code version in run ids.

## D-022  The generalisation time is read where sample quality stops improving
Date: 2026-11-17
Decided by: owner, agreeing the research track's proposal ("Yes, agree").
Decision: the generalisation time rule of D-014 is replaced by the one in `docs/research/TIMESCALES.md`, "Proposed change to the generalisation time, 17 November 2026".
- W_min is the smallest sliced Wasserstein distance W(τ) over the checkpoints up to the start of the τ_mem bracket, or over all checkpoints if there is no τ_mem.
- δ is the largest minus the smallest of the 20 floor distances drawn for F.
- τ_gen is the first checkpoint with W(τ) ≤ W_min + δ that still holds at the next two checkpoints, recorded as a bracket or as "later than the last checkpoint".
- The memorisation rule of D-014 is unchanged.
- D-014's absolute reading (W ≤ F) and the n-aware readings of `scripts/r2_gen_bar.py` are reported beside it but do not decide Gate G1.
- Every run is read with this rule from now on, including the three exploratory runs already stored. No run keeps a D-014 reading of τ_gen as its result.
Alternatives: keep D-014, which no model learned from these n can pass (the two-Gaussian fit to the same points misses F threefold at n = 128), and end R2 as untestable; read τ_gen from KL, which is measured only every fourth checkpoint (D-018).
Why: D-014's revisit clause was met: W never reached F in any of the three runs. The source reads τ_gen as the time quality reaches its minimum (section 2; appendix B.2), not a fixed bar. G1 asks about timing.
Revisit if: W moves between neighbouring checkpoints by much more than δ, so the guard is never met; any change is again a new decision and every run is re-read.

## D-023  Sample quality is averaged over groups of five neighbouring checkpoints
Date: 2026-11-17
Decided by: owner ("Yes, use groups"), choosing to use groups although the wobble diagnostic missed the rule fixed in advance. It missed on the favourable side: block means varied 0.63 times what independence predicts, against a window of 0.67 to 1.5. This is a recorded departure from that rule. The schedule and reading below are the research track's detail of that choice, written before any grouped run.
Decision: D-022's δ and single-checkpoint reading are replaced, for R2 stage 2, by grouped checkpoints (`docs/research/TIMESCALES.md`, "Checkpoint wobble").
- Schedule: a checkpoint every 1,000 steps from 1,000 to 15,000, then five checkpoints 1,000 apart (centre − 2,000 to centre + 2,000) around each stage-2 grid step from 20,126 on. Configs `configs/r2_stage2g_n{256,512,1024,2048}.yaml`; the other settings are those of stage 2.
- A group is any five stored checkpoints 1,000 apart; its value C is their mean W.
- τ_mem: D-014, unchanged, read on the group centres in order.
- Tolerance: within each group remove a straight line in step from the five W values. Pool the leftover variance (3 degrees of freedom each) over non-overlapping groups before the τ_mem bracket. With s its square root, the tolerance is 2√2·s/√5, two standard errors of the difference of two group means (derived, standard).
- τ_gen: the first centre whose C is within the tolerance of the mean C of the later centres before the τ_mem bracket (quality no longer measurably worse than what follows), still true at the next two centres. It is recorded as a bracket of centres, or as "later than". `scripts/r2_read_groups.py` applies it.
- Not "within the tolerance of the smallest C". The smallest of many noisy means sits below the plateau by chance. On the diagnostic run that reading jumped from about 3,000 to about 27,000 steps when the tolerance was halved, while the later-mean reading stays between 3,000 and 4,000 from half to twice the tolerance. This choice was made after seeing the diagnostic, and no grouped run existed then.
- Reported beside it, not deciding Gate G1: half and twice the tolerance, the smallest C, and D-022 read on single checkpoints at the centres.
- The four ungrouped seed-0 stage-2 runs (three finished, n = 2048 never started) and the diagnostic stay recorded as they are. They are not replaced or dropped.
Alternatives: follow the advance rule as written, read τ_mem only and report τ_gen as unreadable at these sizes; smooth the stored log-grid runs (fragile: doubling the tolerance moved n = 1024 from about 30,000 to about 1,000 steps, `scripts/r2_gen_wobble.py`).
Why: the wobble comes mostly from the network (4.3, 1.7 and 1.2 times δ at n = 256, 512 and 1024). Neighbours 1,000 steps apart are uncorrelated (lag-1 −0.08) and averaging steadies W at least as much as independence predicts (`scripts/r2_wobble_check.py`, one exploratory run). The authors read densely spaced curves by eye, with checkpoints every 5,000 steps (cited from their code).
Known limit: the tolerance still grows with the wobble, which is larger at small n. That tilts τ_gen earlier at small n. Averaging makes the tilt about √5 smaller but does not remove it, and the G1 reading reports this caveat.
Revisit if: within-group leftovers are clearly correlated in the grouped runs, or the half and twice readings disagree by more than one grid step at most n.

## D-024  τ_gen is read from early runs against the level of the later grid groups
Date: 2026-11-18
Decided by: owner ("you can run now", agreeing the plan in `docs/research/R2_DESIGN.md`, "Early runs for τ_gen", and approving the four seed-0 early runs).
Decision: for R2 stage 2, τ_gen is read from an early-only run plus its grouped run (D-023), by `scripts/r2_read_early.py`, written before any early run was read.
- Early runs: `configs/r2_early_n{256,512,1024,2048}.yaml`, the grouped runs' settings with a checkpoint every 200 steps from 200 to 6,000. The same seed and settings retrace the grouped run's training; the largest W difference at the shared steps is reported and should be 0.
- Centres: groups of five 200 steps apart, centres 600 to 5,600, then the grouped run's centres after 5,600.
- Level P: the mean group value C over the grouped run's grid centres (20,126 on) before the τ_mem bracket.
- τ_gen: the first centre whose C is within the grouped run's D-023 tolerance of P, still true at the next two centres. τ_mem stays D-014 on the grouped run.
- Reported beside it, not deciding Gate G1: half and twice the tolerance, the D-023 reading on the merged centres.
Alternatives: keep D-023 and report τ_gen as an upper bound of 3,000 steps at every n (no G1 slope); weight the D-023 later-mean by time.
Why: under D-023 τ_gen was at or before the first group centre at every n (seed 0), because quality settles early and the later-mean leans on the many early groups. Chosen after seed 0 was seen, so seed 0 under D-024 is exploratory; seeds 1 to 4 under the same fixed rule are what G1 rests on.
Known limit: the tolerance still grows with the wobble at small n; at n = 256 the level rests on two grid groups; 200-step groups may wobble less independently than the 1,000-step groups the tolerance comes from.
Revisit if: the early and grouped runs differ at shared steps, or the half and twice readings disagree by more than two early centres at most n.

## D-025  After G1, confirm the two clocks at d = 16 (option C)
Date: 2026-11-24
Decided by: research track, on the owner's delegation ("choose whatever good - And I'm not in hurry and we can perform whatever possible on this laptop - we can spend time we just started with this and also we can run big runs at night"). The pass conditions in `ANALYSIS_PLAN.md` section 5 still need the owner's approval before seed 10 starts.
Decision: option C of `G1_OPTIONS.md`.
- G1 stays recorded as "not reproduced in kind by the advance rule" (τ_mem matches; τ_gen range 0.05 to 0.46 misses 0). Nothing in R2 is re-labelled.
- A confirmation, C1, is planned in `docs/research/ANALYSIS_PLAN.md`: d = 16, n = 192 to 1,536, seeds 10 to 14, after one pilot (seed 100, excluded) that fixes only run length and checkpoint spacing.
- τ_gen is read without a tolerance: the step where W has made three quarters of its log-scale fall from step 200 to the settled level P. Chosen on the R2 runs (`scripts/r2_drop_time.py`, exploratory).
- Proposed pass rule for τ_gen: slope range inside −0.5 to 0.5 and slope gap to τ_mem above 0.5, instead of R2's "contains 0", which the exploration showed tests measurement precision rather than the claim.
Alternatives: A, move to Phase 3 with the caveat (cheaper, but departs from spec section 6 and leaves τ_gen unresolved); B2, a stochastic sampler first (B1 pointed at the reading rule, not the sampler); more d = 8 seeds (would stop when the answer looks good).
Why: C is the only route to a non-exploratory claim, the owner has night-time laptop hours, and spec section 6 asks to settle the harness question before moving on. B1 showed the obstacle is the reading rule, which a fresh, pre-written rule can fix.
Revisit if: the pilot shows no copying by 300,000 steps at n = 384, or τ_gen is undefined there (ANALYSIS_PLAN.md, rule 2.3); the confirmation would take more than about eight nights.

## D-026  Gate G1 passed; Phase 3 starts with H1
Date: 2026-11-27
Decided by: owner ("Pass G1, approve", in reply to the ask "Do you pass Gate G1 and approve the H1 plan's order?").
Decision:
- Gate G1 is passed on the strength of F-002 (confirmation C1, sceptic-passed 27 Nov): at d = 16, copying starts later in proportion to n (τ_mem slope 1.20, 95% range 1.15 to 1.26) while good samples barely wait for n (τ_gen slope 0.07, −0.01 to 0.12). R2 at d = 8 stays recorded as exploratory and, by its own advance rule, not reproduced (D-025); nothing there is re-labelled.
- Phase 3 starts. H1 goes first, in the order of `docs/research/H1_PLAN.md`: the readings listed in `RELATED_WORK.md` part F, then a build request for families 2 to 4 with tests (R-008), then an exploratory pilot on the stored R2 runs. The pilot (about 70 minutes) still needs its own approval when it is ready.
- R1 and R3 are not finished (Phase 2 lists them). G1 as written in spec section 6 asks only about R2, so they do not block it; they stay open on the checklist.
Alternatives: hold G1 until R3 is done; run more d = 8 seeds under the R2 rule.
Why: spec section 6 defines G1 by R2 alone, and the confirmation answers it under a rule fixed before its data.
Known limit: one data family, one network, the smooth ODE sampler (F-002 limits).

## D-027  How families 2 to 4 of H1 are built (R-008)
Date: 2026-11-27
Decided by: build track, within request R-008. Choices the papers leave open or that VP form forces; none changes what H1 measures.
Decision:
- Family 2 (Gabriel et al. arXiv 2505.22841, section 4, Definition 1): h is the standard deviation of the position average and is measured in clean-data units, so in x_t space the blob has width a_t h. That makes h the same kind of number as family 1's blur. The paper's G_h has variance h, and has no drift (VE). Since H1 fits h separately at each noise level, a width in x_t units would give the same scores with h relabelled by a_t.
- Family 2 has no closed form, so the average over positions uses D Gaussian draws in ± pairs, fixed by the seed (stream "family2-draws"). The draw count is the caller's choice; the timing default is 64.
- Family 3 (Zhou, Zhang, Wright arXiv 2601.19285, section 3.2): one temperature T for all training points at a given noise level. Their per-shell temperatures and the −(d − 2) ln σ term drop out because our copying score has one noise level per time.
- Family 4 (Wang and Vastola arXiv 2412.09726, appendix A.5): full-batch Lloyd k-means with k-means++ starts, in torch, stream "fit-mixture-K{K}" from the run's seed. The paper used scikit-learn's mini-batch k-means (batch 2,048, seed 0). A cluster's covariance divides by its size N_i, not N_i − 1, so a one-point cluster has zero spread and K = n is exactly the copying score. No ridge is added; a_t² Σ + s_t² I is positive definite whenever s_t > 0. An emptied cluster takes the point farthest from its own centre.
Alternatives: h in x_t units; a fixed quadrature for family 2 (feasible only in d = 2); scikit-learn (a new dependency); divisor N_i − 1 (undefined for one-point clusters); a small ridge (would break the K = n end value).
Why: the same units for the two width knobs; seeded and deterministic; no new dependency; the K = n end value is exact.
Known limit: family 2's value carries a random error from its D draws (antithetic pairs remove the first-order part); the fit's noise floor at 64 draws is not yet measured. Family 4's k-means finds a local optimum, which depends on the seed.
Revisit if: family 2's draw error turns out comparable to the differences H1 reads; the research track wants family 2's h in the paper's units.

## D-028  H1's informative band: where the copying-versus-true gap is at least a tenth of its largest
Date: 2026-11-28
Decided by: owner ("keep the useful noise rangeb", in reply to the ask "Do you want to keep the current stand-in as the useful noise range, or should I write up two or three options for you to choose from?").
Decision:
- For each run (one n, one seed), on noised fresh points, take the copying-versus-true gap at each of the 16 noise levels (the `gap` column of `scripts/h1_pilot.py`: s_t² times the mean squared difference of the two scores per coordinate) and its median over the run's checkpoints. The band is the noise levels whose median gap is at least 0.1 times the largest median gap of that run.
- This is the stand-in already used by `scripts/h1_read_pilot.py` and `scripts/h1_read_family4.py` (GAP_SHARE = 0.1). At seed 0 it picks the 5 lowest-noise levels at every n *(measured)*.
- It replaces the "pending" band item in `H1_PLAN.md` sections 3 and 9. Stage 2 uses the same rule, unchanged, in its binding plan.
Alternatives: the participation-ratio definition (G0 addendum, cited from C5 eq. 44); another share than 0.1; one band shared across runs.
Why: simple, already computed from stored results, and close to the meaning in the plan (levels where the two reference scores differ enough to tell families apart).
Known limit: chosen after seed 0 of stage 1 was seen, so seed 0 is exploratory under it (stage 1 is exploratory anyway). The share 0.1 is a round number, not derived. The band can differ from run to run.
Revisit if: at some seed or n the band holds fewer than 3 levels, or the H1 reading changes sign when the share is 0.05 or 0.2 (to be reported beside the main reading, not used to choose).

## D-029  H1 is closed as not supported in this setting; stage 2 does not run; H2 is next
Date: 2026-12-16
Decided by: research track, on the owner's instructions ("give me the H1 verdict after the push", "start H2 after the verdict").
Decision:
- H1's stop condition (`HYPOTHESES.md`) is read as met: on noised fresh points in the D-028 band, at three values of n (512, 1,024, 2,048) and five seeds, no family's average over seeds is below the baseline's (F-003).
- At n = 256 the fitted mixture does beat the baseline in 5 of 5 seeds (0.793 against 0.826). This is reported with the verdict. It is not enough for P1a, which names an average over the band and seeds, and it disappears when checkpoints count by log step or the band share is 0.2.
- `H1_PLAN.md` stage 2 (confirmation) does not run: it was for a pass in stage 1.
- The label stays exploratory. "Not supported" means these four one-knob descriptions do not describe this network better than a mix of the two exact scores. It does not show that no simple description exists.
Alternatives: hold H1 open and test n below 256, where the mixture's win is largest; confirm the n = 256 result on new seeds; add families fitted to the true distribution.
Why: three families lose in all 20 runs, the fourth wins at one n of four, and each alternative would be a new hypothesis suggested by the data, not a test of this one.
Known limit: one data family (two blobs), one network, d = 8. At band share 0.05 the mixture also wins, narrowly, at n = 512 (0.873 against 0.883), so the literal count of three n depends on the band rule, which was fixed on 28 Nov after seed 0 was seen.
Revisit if: the sceptic pass on F-003 finds an error, or H2 or H3 gives an independent reason to expect a small-n effect.

## D-030  How Adam, the stochastic sampler and runs that start from stored ones are built (R-009)
Date: 2026-12-17
Decided by: build track, within request R-009, which the owner accepted ("Yes, build them"). Choices the request leaves open.
Decision:
- Adam: PyTorch's, full batch, no weight decay, default averages (0.9, 0.999). The learning rate is the research track's to set.
- Stochastic sampler: at each step, form the best guess of the clean point and draw from the exact Gaussian step back given that guess (the DDPM posterior step, derived in `sample/stochastic.py`), on the same geometric times as the ODE. Not plain Euler-Maruyama, which Bonnaire et al. use (appendix B, 1,000 steps): both tend to the same reverse equation as steps shrink, and this one is exact when the clean point is known, which is the copying case. Its error halves when the steps double, tested on one Gaussian.
- With the stochastic sampler the KL is stored as missing, because it comes from the ODE's exact density. The "path" score errors always follow the ODE, so the set means the same in every run.
- A config may name a stored run in `source`, with that run's config hash. "continue" trains on from one checkpoint; "resample" draws new samples from stored checkpoints. Both get their own run id, only read the stored run, and refuse to start if a setting that shaped its training differs.
- Run ids of existing configs do not change: `source` is left out of the hash when absent, and the ODE sampler keeps having no `kind`.
Alternatives: Euler-Maruyama in 1,000 steps, closer to the source paper; letting a run extend its own checkpoint list (would change its hash, so its id); a separate command for resampling.
Why: one mechanism, nothing stored is touched, and the copying end is sharp.
Known limit: W over a stored run and its continuation must be joined by the reading script, since they are two run ids. `h2_read_stored.py` does not do that yet.
Revisit if: the two samplers disagree on a trained network by more than the seed spread; then Euler-Maruyama should be tried as a third check.

## D-031  The sampler check is read by a new script that takes rho from the source run
Date: 2026-12-20
Decided by: the owner ("New reading script"), after the single read with the frozen `scripts/h2_confirm_read.py` stopped on the report-only P2c line for both resampled cells (seed 20 of each printed before it stopped; outputs kept as `results/tables/h2/samp_*_seeds20-24_crashed.txt`).
Decision: `scripts/h2_samp_read.py` is the frozen reader's `main` with one change: for a `resample` config, score errors (which give rho) are also taken from the source run, because rho belongs to the trained network, which the two runs share. Samples, S, tol, floors, P2a, P2b and the cell verdict use the frozen functions, imported unchanged. On the two confirmation configs it reproduces the stored cell A and cell B reads byte for byte (checked before reading the sampler cells). Each sampler cell is read once with it. It also prints the report-only comparison of H2_SAMPLER_PLAN.md section 4, made concrete here before reading: at each grid centre, stochastic C minus the source run's ODE C; a seed "differs" when the mean |difference| over the centres exceeds S; "most seeds" means at least 3 of 5.
Alternatives: a one-line fix to the frozen reader (would change a frozen file); taking the verdict from the crashed output (only seed 20 was printed).
Why: the frozen rules stay untouched and their reuse is shown by the byte-for-byte check.
Known limit: the "differs" rule above was written after seeing seed 20's P2a and P2b lines, though before any ODE-versus-stochastic comparison was computed; it decides nothing.
Revisit if: a later resampled cell needs a different per-run measure.

## D-032  H3 plan approved; step 1 reads the stored runs
Date: 2026-12-20
Decided by: the owner ("Approve, run step 1"), after a walkthrough of `docs/research/H3_PLAN.md`.
Decision: the plan is binding. Step 1 reads crossing times by noise level from the stored runs with a new `scripts/h3_read_stored.py`, checked on one run before the rest are read, output under `results/tables/h3/`. Groups read: d = 8 at n = 256, 512, 1,024, 2,048 (R2, early and grouped runs joined, n = 256 also with its H2 continuation), seeds 0 to 4; d = 16 at n = 192 (C1 joined with its H2 continuation), 384, 768, 1,536, seeds 10 to 14; H2 cell A (d = 16, n = 192) and cell B (d = 24, n = 160), seeds 20 to 24. A bracket whose first checkpoint already has rho > 1/2 uses that checkpoint in the fit. Steps 2 and 3 still need their own approval with a time estimate.
Alternatives: wait for d = 32 before reading anything; read d = 8 only.
Why: the stored runs already hold rho at all 16 levels, so step 1 costs minutes and says whether new training is worth asking for.
Known limit: exploratory throughout; the runs were not designed for H3 and all share one optimiser, width, learning rate and sampler.
Revisit if: step 1 shows no band with at least 3 levels in most runs.

## D-033  How the two R-010 reference scores and the remeasure run are built
Date: 2026-12-20
Decided by: build track, within request R-010. Choices the request leaves open.
Decision:
- Best Gaussian fit: N(a_t m, a_t² C + s_t² I) with m the training set's mean and C its covariance dividing by n (the maximum-likelihood fit, as D-027 for family 4), not n - 1. Centred, so the mean of our uncentred data is part of the fit.
- Pure-noise score: -x / s_t², exactly as B4 writes it (section 3.2, Theorem 1 remark (c)), not re-centred at a_t m. B4's data has mean zero (Assumption 2(a)), where the two agree; ours does not, so the literal form is kept and flagged for research.
- A third `source` kind, `remeasure`, next to `continue` and `resample` (D-030): own run id, only reads the stored run, trains nothing, draws no samples. Only the checkpoint steps may differ from the stored config; `measure` must match, because the evaluation points come from it.
- It measures the "fresh" set only, as R-010 asks, and repeats the four existing numbers next to the two new ones in the same row, so a reader can check the reproduction from stored rows alone.
- The two new errors are new optional columns of `score_errors` (missing in every stored row), not a new table.
Alternatives: dividing by n - 1; re-centring the pure-noise score at a_t m; a separate `reference_errors` table; all three evaluation sets; storing only the two new numbers.
Why: smallest change that keeps one table per measurement and one mechanism for runs built on stored ones; the repeated four numbers make every remeasure self-checking.
Known limit: the "path" and "train" sets are not remeasured; no reference-against-true distance is stored for the new scores.
Revisit if: research needs the other sets, a centred pure-noise score, or the reference-against-true distances.

## D-034  H3 step 1c: reference-to-reference distances from a research script, reading rule fixed first
Date: 2026-12-20
Decided by: owner ("Approve and run"), on research's plan in `H3_PLAN.md` section 3b.
Decision: measure D_tn (true against pure noise) and D_cn (copying against pure noise) on each stored run's "fresh" points with a research script built from existing tested functions, self-checked by reproducing the stored gap to 1e-12 relative; read the off-plane share and noise weight under the rule written in section 3b before the distances existed.
Alternatives: a build request (R-011) adding the two distances as remeasure columns; reading F-009 as it stands.
Why: no new formula is needed, the self-check guarantees the same points, and it takes minutes; a build round would add a session for two numbers per run and level.
Revisit if: the self-check fails, or the distances are needed on other point sets.

## D-035  H3 step 1d: describe the leftover direction with labels fixed first
Date: 2026-12-20
Decided by: owner ("Approve and run"), on research's plan in `H3_PLAN.md` section 3c.
Decision: describe the part of the network's low-noise movement left after the copying and pure-noise directions (F-010) by three measures with labels written before any number existed: shared or seed-specific (cosine across seeds on the same points), which way it points (blob axis and radial shares against 1/d), and whether it keeps its direction (last against middle checkpoint). Research script from existing tested functions, self-checked against the stored remeasure rows.
Alternatives: name more candidate references first (F-003 already rules out the one-knob smoothings); move to H3 step 2.
Why: a description says which kind of explanation to look for next, at the cost of minutes and no training.
Revisit if: the self-check fails.

## D-036  H3 step 2: two pilots first, the learning rate before d = 32
Date: 2026-12-21
Decided by: owner ("Approve and run"), on research's plan in `H3_PLAN.md` section 4.
Decision: before any five-seed set, run two exploratory pilots, seed 100, one after the other: (a) d = 8, n = 256 at learning rate 0.0015, a quarter of the stored 0.006, read by rules fixed in section 4 (does the band cross; is it the rate or only time, compared at equal rate × steps); (b) d = 32, n = 128 at 0.006, to find the run length before copying passes 0.9. Both to 2,453,267 steps, 32 checkpoints. Planner about 110 and 115 minutes.
Alternatives: train d = 32 sets at the stored rate straight away (F-007 suggests the band would again be unreadable); a larger learning rate (Wu et al. point the other way); carry the stored runs on longer (the n = 256 runs at about 1 million steps already show band ρ of at most 0.41).
Why: the band never crosses at the stored rate, and Wu et al. name the rate as a force that protects the lowest levels; the pilots cost hours, the sets tens of hours.
Revisit if: pilot (a) reads "yes" or "the rate matters" (section 4 says what follows), or pilot (b) never reaches 0.9.

## D-037  H3 step 2a: one continuation of the learning-rate pilot, and no more
Date: 2026-12-21
Decided by: owner ("Approve and run"), on research's plan in `H3_PLAN.md` section 4, "Step 2a, continuation".
Decision: carry the pilot run (learning rate 0.0015, seed 100) on from 2,453,267 to 3,987,316 steps, the same learning rate × steps as the stored d = 8, n = 256 runs at 996,829, and read it once by `scripts/h3_read_lr_more.py` under rules fixed before the run. If no band level crosses, no further continuation. Planner about 61 minutes.
Alternatives: stop at the pilot and take the outside-band order to confirmation now (F-012 rule 2 said "the rate matters", which the plan said to follow up once); a smaller rate again (slower still, and the sets could not be carried on this laptop); several further continuations (each grid step costs more than the last).
Why: F-012 read "no" and "the rate matters", and section 4 fixed one continuation as the next step for that outcome; matching at 996,829 makes the comparison exact rather than bracketed.
Revisit if: the continuation reads "yes".

## D-038  Widen H2: three one-change cells, Adam length pilot first
Date: 2026-12-21
Decided by: owner ("Approve and run"), on research's plan `H2_WIDEN_PLAN.md`, after declining to stop at the G2 draft ("we cannot stop now").
Decision: `H2_WIDEN_PLAN.md` is approved and binding: cells D (d = 32, n = 128), E (cell A with Adam, learning rate 0.001) and F (cell A at width 256), seeds 30 to 34, each predicted to meet P2a and P2b, read by the frozen `h2_confirm_read.py`. Step 1, the Adam length pilot (seed 100, exploratory, planner about 2.2 hours), runs now. Each later step is asked for on its own.
Alternatives: pass Gate G2 now and move to writing (`G2_DECISION.md` option A); confirm H3's above-band order first (option B); search H2's full grid (d = 8 and 32, four n, two widths, two optimisers, two samplers).
Why: H2 is the project's confirmed result, and the sceptic named optimiser, model size and the grid's d as untested; one change per cell says what the effect depends on.
Revisit if: a pilot never reaches a copy share of 0.9, or a cell fails P2a.

## D-039  Test the width-256 dip on denser centres, with new seeds
Date: 2026-12-29
Decided by: owner ("Approve and start"), on research's plan `H2_DENSE_PLAN.md`, after the sceptic pass narrowed F-017.
Decision: `H2_DENSE_PLAN.md` is approved and binding: cell F's settings at new seeds 40 to 44 (confirmation, `configs/h2_dense_w256_d16_n192.yaml`, 77 checkpoints to 123,898), read once by `scripts/h2_dense_read.py` on 14 non-overlapping centres (10,000 to 60,000 every 5,000, then 66,872, 90,286, 121,898) with the frozen reader's rules; prediction P2a in at least 4 of 5. About 15 hours of laptop time approved, one seed at a time with the usual guards.
Alternatives: update the Gate G2 draft with F-015 and F-017 now; re-read seeds 30 to 34 on denser centres (rejected: their dense data has already been seen); a full width-256 cell to 300,000 again (rejected: P2b is already found, and the dip lies early).
Why: the sceptic's strongest alternative to F-017 is that the grid, set for width-128 timing, misses a short dip at width 256; only new seeds with rules fixed in advance can test that.
Revisit if: a seed cannot finish, or the reader's self-check stops passing before the read.

## D-040  Gate G2 passed on H2; H1 and H3 closed at the exploratory level; Phase 4 starts
Date: 2026-12-30
Decided by: owner ("Pass G2, start writing"), on research's walkthrough of `G2_DECISION.md` brought up to date in its section 8.
Decision: Gate G2 passes. H2 (a) and (b) are confirmed in kind on fresh seeds with rules fixed in advance in cells A and B (F-004, F-005), D (F-015), and for the dip at width 256 on denser centres (F-018), each sceptic-passed; F-017 stays as recorded. H1 is closed as not supported in this setting (F-003). H3 is closed as not testable in this harness (F-007, F-012, F-013); the above-band order is reported as exploratory. Cell E is not run (F-014). The project moves to Phase 4; no further training is planned. The Phase 4 work is set out in `docs/research/PHASE4_PLAN.md` for the owner's approval.
Alternatives: plan an Adam test before deciding (a new rule, since Adam never reaches a copy share of 0.9; about a week of nights, possibly unreadable); confirm H3's above-band order first; search H2's full grid.
Why: the gate's bar (a prediction fixed in advance, met in at least four of five fresh seeds, sceptic-passed) is met in four settings; the remaining options cost many laptop nights for narrow or uncertain gains, while the checked findings are not yet written up or released.
Revisit if: a sceptic pass fails F-004, F-005, F-015 or F-018 on re-reading, or a paper appears that already reports the H2 result in this form.
Note, 30 Dec 2026 (sceptic pass S5): the Alternatives line's "Adam never reaches a copy share of 0.9" means "did not reach it by 2.45 million steps, one seed, one learning rate". The decision is unchanged: cell E not running was the rule's correct outcome. Also (S4): H3 is "not testable as planned (on fresh points)"; on noised training points the band does cross (read after the fact).

## D-041  Phase 4 plan approved: sceptic passes, figures, site article, paper, release
Date: 2026-12-30
Decided by: owner ("Approve and start"), on research's plan `docs/research/PHASE4_PLAN.md`.
Decision: the plan is binding. Sceptic passes S1 to S5 (F-001; F-003; F-006; F-007 to F-013; F-014 and F-016), each in a fresh read-only session; one figure script per figure from stored results; a plain-English site article after the owner's design review; a short paper in `paper/` built with Tectonic; release steps (public code, site, preprint) each asked for separately. No training.
Alternatives: write the paper before the sceptic passes (rejected: only sceptic-passed findings may be published); a site article only, no paper (the spec's outputs include one paper).
Why: Gate G2 passed (D-040); the checked findings are not yet written up or released.
Revisit if: a sceptic pass fails a finding the paper relies on, or the literature watch finds the H2 result already published in this form.

## D-042  The paper cites Noor et al. (arXiv 2612.30415) as independent agreement, not a replication; nothing is published without the owner's approval
Date: 2026-12-30
Decided by: owner ("well do not publish without my approval and go for Independent agreement"), on research's report of the 30 December literature watch.
Decision: the paper keeps its own framing (a pre-registered test of the quality dip with an exact copying floor in a setting where the true distribution is known) and cites Noor, Bonnaire, Decelle, Aghanim (2612.30415) in the introduction, the limits and related work as an independent report of the same shape in different data and measures, with its partial-pull model as a published version of the "one copying process" reading. The paper does not claim to be the first to see the shape. Restated by the owner: no publishing step (site deploy, public repository, preprint) without the owner's approval, each asked for separately.
Alternatives: reframe the paper as a replication of 2612.30415 (rejected by the owner; that paper has no copying level in the same distance, no fixed predictions and one run per dataset (its Gaussian random fields do have a known spectrum), so this is not the H2 result "in this form", D-040's revisit condition).
Why: `PHASE4_PLAN.md` section 6 leaves this to the owner when the watch finds an overlap.
Revisit if: a later version of 2612.30415, or another paper, reports a pre-registered dip test against an exact copying floor.

## D-043  The site's figures are SVG drawn into the page, in two widths, styled by the site's tokens
Date: 2026-12-30
Decided by: build, under R-012.
Decision: `scripts/fig_h2_svg.py` writes each figure as plain SVG whose marks carry classes and no colours or fonts; the site's figure step inlines it into the page, where `base.css` styles the classes from the tokens. Each figure is drawn at two widths (about 720 and 360 units) and the stylesheet shows the narrow one under 40rem; print always shows the wide one.
Alternatives: Matplotlib's SVG export (fixed colours and fonts, so no dark theme, and its text becomes paths or needs fonts the image cannot load); SVG linked as an image with fonts embedded (about 20 KB of font per file, and the page's print colours would not reach it); one width scaled down on phones (text about 7 px at 375 px).
Why: DESIGN.md section 6 asks for SVG with fonts and colours from the same tokens; only an inlined SVG takes the page's fonts, theme and print stylesheet, and a second drawing is the only way to keep tick labels legible on a phone without the figure scrolling sideways.
Revisit if: the page weight matters (the H2 note grows by about 90 KB of SVG, no JavaScript), or a figure needs interaction.

## D-044  The owner's personal email is replaced by GitHub's noreply address in the whole history
Date: 2026-12-30
Decided by: owner ("Replace with noreply"), on research's release step 1 preparation.
Decision: every commit's author and committer email on `main` and `research/r2-c1` (69 commits) is rewritten to the owner's GitHub noreply address; names, dates, messages and files are unchanged. This repository's own git setting now uses the noreply address, so new commits do not bring the personal email back. Both branches are force-pushed to the private repository. The old-to-new commit ids are in `docs/research/COMMIT_MAP.md`; stored results and documents that cite old ids are left as written. A full backup of the old history is kept outside the repository, on this laptop only.
Alternatives: keep the personal email (it would become public with the code); start a fresh repository with one squashed commit (loses the record of when plans and readers were fixed before runs, which the method section relies on).
Why: release step 1 would otherwise publish the personal email.
Revisit if: before the repository is made public, GitHub may still serve the old commits by their old ids (they are cited in the docs); that is checked and dealt with at release step 1, with the owner.

Note, 30 Dec 2026: GitHub did still serve the old commits by id. Owner: "Fresh repository". The old repository was renamed `interlude-old-history` (private, to be deleted by the owner) and a new private `hulagerushikesh/interlude` holds only the rewritten history; none of three old ids checked is served there. Lost with the old repository: its CI run history and one star. Nothing else was in it (no issues, releases, secrets, webhooks or keys).

## D-045  Licences: MIT for the code, CC BY 4.0 for the writing and figures
Date: 2026-12-30
Decided by: owner ("MIT + CC BY 4.0"), on research's suggestion for release step 1.
Decision: `LICENSE` puts the code (`src/`, `tests/`, `scripts/`, `configs/`, the site's code) under MIT; `LICENSE-TEXT.md` puts the writing and figures (`docs/`, `paper/`, the site's notes and figures, `README.md`, `CLAUDE.md`) under CC BY 4.0, linking the official legal text rather than copying it. Copyright holder: Rushikesh Hulage. The preprint is posted under CC BY 4.0 too.
Alternatives: MIT for everything (a software licence is a poor fit for prose and figures); no licence (others could not legally reuse the code); a share-alike or non-commercial licence (limits reuse, which the project wants).
Why: release step 1 needs a licence; both are the most common permissive choices for research code and its text.
Revisit if: a venue for the paper requires a different licence.

## D-046  H2 cause plan approved: find the noise band that carries the rise, by swapping scores on stored checkpoints
Date: 2026-12-30
Decided by: owner ("Approve and run"), on research's `docs/research/H2_CAUSE_PLAN.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_cause_swap.py` on cell A (seeds 20 to 24, exploratory for this question); step 2 writes the predicted band into the plan's section 6 and pushes it before any cell B swap is drawn; step 3 reads cell B once by the rule in section 4. The script and plan are committed and pushed before step 1 runs. No training.
Alternatives: publish H2 as it stands (the owner judged that the spec's gap is not closed); new training runs that remove candidate causes (noise weighting, optimiser), which cost hours to days each; read the stored score errors first (they say where the network is wrong, not which error changes the samples).
Why: the spec's H2 asks for the cause; the rise begins while copy share is near chance (F-004, F-005), and no stored measurement says where in the noise it is made.
Revisit if: the no-swap reproduction fails, or sampling alone moves W by about as much as the rise (plan section 8).

## D-047  Revised H2 cause plan approved: R over five-checkpoint averages, cells A and B looked at again, cell D confirms
Date: 2026-12-31
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_CAUSE_PLAN_2.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_cause_mean.py` on cells A and B (exploratory, both seen); step 2 writes the band and threshold into the plan's section 6 and pushes them before any cell D swap; step 3, cell D, is read once by the rule in section 4 and needs its own yes.
Alternatives: report F-019 and F-020 as they stand (the method's single-checkpoint R cannot carry a cause claim); confirm on cell D without looking again at A and B (the prediction's size would rest on the flawed numbers); a new training run (hours to days).
Why: cell B's confirmation failed and showed that R read on one checkpoint can flip sign from wobble; the five-member R has the frozen rule's own rise as its bottom line.
Revisit if: a no-swap member set fails to reproduce its stored row (plan section 8).

## D-048  Placebo swap plan approved: band 6 swapped between two same-stage peak checkpoints on cell D
Date: 2026-12-31
Decided by: owner ("Approve and run"), on research's `docs/research/H2_PLACEBO_PLAN.md`.
Decision: the plan is binding. `scripts/h2_cause_placebo.py` runs once on cell D (seeds 30 to 34); `scripts/h2_cause_placebo_rule.py` reads it once by the prediction in section 5, fixed before any placebo swap is drawn.
Alternatives: plan the "why" study first and leave the swap's own cost unmeasured (the sceptic pass showed a swap has a cost, so the why study could start from the wrong band); run cells A and B too (about an hour more; left for a later ask).
Why: the sceptic pass on F-019 to F-022 found that the exact true score also worsens W in the middle bands, so a band swap carries a cost of its own that no run has measured.
Revisit if: a no-swap member set fails to reproduce its stored row (plan section 8).

## D-049  Score-error plan approved: which noise level's stored error moves with the dip
Date: 2026-12-31
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_ERROR_PLAN.md`.
Decision: the plan is binding. Step 1 reads cells A and B (exploratory) with `scripts/h2_error_track.py`; step 2 writes the named level and threshold into the plan's section 6 and pushes them before cell D is read for this question; step 3 reads cell D once by the rule in section 4.
Alternatives: a cleaner placebo swap (about 45 to 55 minutes; a band-6 swap hands over most of any W difference, so it would likely repeat F-023); a "where is quality lost" ladder of true-score swaps (about an hour per cell, still a swap); a training change that removes a candidate cause (hours to days, worth it only once a level is located).
Why: F-023 showed single-pair swaps cannot separate the rise from ordinary checkpoint differences; the stored score errors cover every checkpoint at 16 levels and cost minutes to read.
Revisit if: the script's centres differ from the frozen reader's (plan section 8).

## D-050  Score-error plan amended: the deciding test becomes a rise-then-fall check
Date: 2026-12-31
Decided by: owner ("Yes, change the test"), after step 1 of `docs/research/H2_ERROR_PLAN.md` (F-024) and before cell D is read for this question.
Decision: a level follows the dip in a seed if its error is higher at the peak than at the min and lower at the fall centre than at the peak. Step 2 is redone with this test on cells A and B; the named level or "no single level" is written into section 6 and pushed before cell D is read once with `scripts/h2_error_rule.py`.
Alternatives: follow the plan as written (a level up to t = 0.6 with κ* = 0.05, which by F-024 would confirm a steady time trend, not the dip); close the question on cells A and B alone (cell D would go unread).
Why: in cells A and B every level's error moves steadily with training time through the window, so the plan's rank correlation cannot tell a level that follows W from one that follows time.
Revisit if: the centres differ from the frozen reader's (plan section 8).

## D-051  Sample-shape plan approved: five fixed ways the samples can be wrong, confirmed on cell G
Date: 2026-12-31
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_SAMPLES_PLAN.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_sample_shape.py` on cells A and B (exploratory, about 30 minutes); step 2 writes the named measure or "no single measure" into section 6 and pushes it before any cell G set is drawn for this question; step 3, cell G, needs its own yes.
Alternatives: test the sampling-path lead from the score errors (minutes, but spotted after the fact in some seeds only); read the other stored sample measures (likely the same steady trends as F-024); a training change (hours to days, nothing located yet).
Why: the dip is measured in the samples, and neither swaps (F-019 to F-023) nor fixed-point score errors (F-024, F-025) located it.
Revisit if: a no-swap set does not reproduce its stored row (plan section 8).

## D-052  Undo-the-shrinking plan approved: how much of W's rise is left once the spread is put right
Date: 2026-12-31
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_UNDO_PLAN.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_shape_undo.py` on cells A and B (exploratory, about 25 to 30 minutes); step 2 writes the category, the side of 0.5 and the prior chance of passing into section 6 and pushes it before any cell D set is drawn for this question; step 3, cell D, needs its own yes.
Alternatives: trace when the shrinking starts over every checkpoint; measure the network's pull towards the blob centres; a training change (hours to days).
Why: F-026 and F-027 show the samples shrink while W rises; whether that accounts for the rise is not shown.
Revisit if: a set does not reproduce its stored row (plan section 8).

## D-053  Breakdown plan approved: fair (Shapley) shares of W's rise for four kinds of sample error
Date: 2027-01-01
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_BREAKDOWN_PLAN.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_breakdown.py` on cells A and B (exploratory, about 30 minutes); step 2 names the largest-share correction, with its chance of passing anyway, in section 6 and pushes it before any cell G set is drawn for this question; step 3, cell G, needs its own yes.
Alternatives: measure the network's pull towards the blob centres; a training change (hours per seed); write up F-019 to F-029 as a draft section.
Why: the sceptic pass on F-028 and F-029 found the share of the rise left depends on which other errors are corrected; averaging over every order gives each its fair share.
Revisit if: a set does not reproduce its stored row (plan section 8).

## D-054  Trace plan approved: where along sampling the peak's squeeze across the blob axis starts
Date: 2027-01-01
Decided by: owner ("Approve, run step 1"), on research's `docs/research/H2_TRACE_PLAN.md`.
Decision: the plan is binding. Step 1 runs `scripts/h2_trace.py` on cells A and B (exploratory, about 25 to 30 minutes); step 2 names the onset band (high, middle or low noise), with two chances of passing anyway, in section 6 and pushes it before any cell D set is drawn for this question; step 3, cell D, needs its own yes.
Alternatives: measure the network's inward pull at fixed points (risks F-024's steady trend again); a training change (hours per seed, nothing to aim it at yet); write up F-019 to F-031 as a draft section.
Why: F-026 to F-031 show the finished samples are squeezed across the blob axis and that this carries a large share of W's rise; where in sampling the squeeze appears says which noise range a training change should target.
Revisit if: a set does not reproduce its stored row, or true noised draws do not give spread 1 (plan section 8).

## D-055  Learning-rate plan approved: cell A retrained at half the rate, first two seeds
Date: 2027-01-01
Decided by: owner ("Approve, start 2 seeds"), on research's `docs/research/H2_LR_PLAN.md`.
Decision: the plan is binding. Seeds 20 and 21 of `configs/h2_lr_half_d16_n192.yaml` (learning rate 0.003, else cell A) run now, one after the other (about 84 minutes each); seeds 22 to 24 need their own yes, in parts of at most two seeds; the reading, step 2's prediction and cell B follow the plan.
Alternatives: weight averaging or middle-noise loss reweighting (need build work first); Adam (its dip may not show in a useful time, F-014); writing up F-019 to F-033.
Why: F-026 to F-033 locate the squeeze in the samples and along sampling; only a training change can show why training produces it, and the learning rate is the one change that needs no new code.
Revisit if: a run is more than a quarter slower than planned, reaches no fall by 405,038, or cell A on the shorter centre list gives a different min or peak (plan sections 4 and 8).

## D-056  Learning-rate test changed after step 1: ratios read at each run's own min and peak, not zeroed
Date: 2027-01-02
Decided by: owner ("Yes, change the test"), after step 1 of `docs/research/H2_LR_PLAN.md` (F-034) and before any cell B run.
Decision: section 3's zeroing (ratio 0 for a half-rate run with no dip by the frozen rule) is dropped; the rise and squeeze ratios are read at each run's own min and peak whatever the dip rule says, and the dip rule is reported only. Step 2 is done on that reading (section 6); `scripts/h2_lr_read.py --no-zero` applies it to cell B.
Alternatives: keep the rule as written (cell B would then test the frozen tolerance, three times larger in the half-rate runs, not the question); stop at cell A.
Why: every half-rate run has a rise and a fall; "no dip" came from the tolerance, so the zeroing's "smaller" did not describe the runs. Made after seeing step 1, so it is marked as such wherever it is used.
Revisit if: a cell B half-rate run has no rise at all (its squeeze ratio is then read as it falls, and reported).
