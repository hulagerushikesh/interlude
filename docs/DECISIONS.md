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

