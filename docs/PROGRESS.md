# Progress

Read this at the start of every session. Update it at the end.

Last updated: 15 November 2026, build track (R-006 built, D-020).

## Where things stand

Phase 0. Gate G0 was decided on 14 November 2026: proceed with the narrowed hypotheses (decisions D-005, D-008). The build scaffold exists and its checks pass. Phase 0 is not finished: some owner questions are unanswered and no training speed has been measured. No experiment has been run; the only run on disk is the fake pipeline check.

## Next step for each track

- **Owner:** answer the remaining questions in `docs/research/G0_RECOMMENDATION.md` part 4 (background first; the first study session needs it) and decide the two proposals in its addendum.
- **Research:** the R2 pilot at n = 128 (seed 0, exploratory) is running, started 15 Nov 2026 in the evening with the owner's approval ("Yes, start it"); run id `r2-pilot-n128-c434f8bad8dc-s0`. The planner said about 2.5 hours at start (2.2 earlier; the laptop was warm). It resumes if interrupted. When it ends: read the two times by the D-014 rules, then size the n = 256 run from it (`R2_DESIGN.md`) and ask the owner. Next weekly watch due 22 November; the reads "before H1" in `RELATED_WORK.md` part F can be done meanwhile.
- **Build:** the network and training now follow the authors' code (D-020, R-006): GELU, a skip without the time code, their step-indexed time code, steps 1 to 999, and an equal-blob training set (set in both pilot configs). Every D-018 measurement is built (D-019). Re-measured pilot estimates: about 2.2 hours at n = 128 and 2.8 hours at n = 256, both over the 2-hour limit, so each needs the owner's approval. Nothing real has been run.

## Phase 0: reading and scaffold

Research
- [x] Read the "Not read" papers of spec section 2.1 that decide H1 (score smoothing: 2502.19499, 2505.22841, the CVPR 2026 paper) and Favero et al. (2505.16959)
- [x] Re-read the main text of Marion and Wu, Bonnaire et al., Kaiser and Kollmann, Kamb and Ganguli, Biroli et al.
- [x] Finish the spec section 2.1 papers not yet read to the end: Urfin et al., Li and Chen, Ambrogioni, Handke et al. (main text of each done 14 Nov; proof appendices not read)
- [x] Search again for newer work (first pass: found and read parts of six papers not in the spec)
- [x] Open the follow-up papers and read the theorem statements of Latourelle-Vigeant et al. (14 Nov: eleven opened, most at abstract depth; see `RELATED_WORK.md` part D2)
- [x] Check the "low noise first" inference behind H3 against the theorems of Latourelle-Vigeant et al. (sections 3 and appendix E), before H3 is designed in detail (15 Nov: the direction follows from the paper's formula but the paper does not state it, and it concerns training-loss overfitting rather than H3's crossing; `RELATED_WORK.md` B4)
- [ ] Before the work each bears on: the fuller reads listed in `RELATED_WORK.md` part F (before H1, before H2, before R2), and the seven papers not yet fetched (15 Nov: all seven opened, two read properly; part D3)
- [x] Write `docs/research/RELATED_WORK.md`
- [x] Confirm the copy criterion's exact definition (Bonnaire et al. eq. 6; recorded in `RELATED_WORK.md` B1)
- [x] Write a Gate G0 recommendation (`docs/research/G0_RECOMMENDATION.md`)
- [x] Write `docs/research/HYPOTHESES.md` (proposed version 0.2)
- [x] Start `docs/research/LITERATURE_WATCH.md` with the first weekly entry (15 Nov)
- [x] Define "generalisation time" and "memorisation time" operationally, before R2 (15 Nov: `docs/research/TIMESCALES.md`, agreed as D-014)

Build
- [x] Repository scaffold (14 Nov; choices in D-009)
- [x] Exact-score module with tests: true, copying and smoothed scores agree with automatic differentiation in 2 and 8 dimensions
- [x] Results store: the five spec tables as typed records in Parquet
- [x] Fake experiment that runs end to end in under a second and writes to every table
- [x] Command line: `plan` (estimate, starts nothing) and `run` (resumable)
- [x] Measure how fast training runs on the laptop (14 Nov; table in D-011: about 4 hours per million steps at n = 4096, 0.3 hours at n = 128, single precision)
- [x] Match the source paper's network (R-004) and draw training times over the 1,000 DDPM steps (D-013); speed re-measured (15 Nov; D-015: 0.32 hours per million steps at n = 128, 5.4 at n = 4096, single precision)
- [ ] Set the sizes in `configs/` from those speeds (research track's call; waits on request R-003)
- [x] Sampler (probability-flow ODE) and the copy test, with tests; reproduction R1 passes in miniature as tests (14 Nov; D-011)
- [x] Small network and training step, with tests (14 Nov; D-011)
- [x] Training experiment: config kind, checkpoints, exact resuming, copy share and measured baseline per checkpoint (15 Nov; D-016)
- [x] The remaining per-checkpoint measurements: score errors, sliced Wasserstein and its floor, distances, KL estimate (15 Nov; D-018, D-019)
- [x] Push to a remote and see the GitHub Actions workflow pass (14 Nov: private GitHub repository; D-010)
- [x] Website frame in `web/`: home, notes list and note page, the question, reading log, about (14 Nov; built and checked, not published; no note, figure or result on it yet; D-010)
- [ ] Owner looks at the site at phone, tablet and desktop widths, both themes and print, and accepts or changes the design (DESIGN.md process step 4)

Owner
- [x] Hardware: MacBook Air, Apple M2, 8 GB (D-006)
- [ ] Answer the remaining Phase 0 questions: hours the laptop can run unattended, free GPU notebook experience, background in calculus, linear algebra, probability and Python, and decisions 10 to 13
- [x] Two-sided wording of H3 adopted 14 Nov (D-008; `HYPOTHESES.md` version 0.3)
- [ ] Decide the remaining proposals in the G0 addendum: R3 targeting the Li and Chen window first, and the participation-ratio definition of the informative band
- [x] **Gate G0:** decided 14 November 2026. Gap 1 partly open, gap 2 still open, gap 3 partly open; hypotheses version 0.2 accepted (D-005)

## Phase 1: foundations (one note per unit)

- [ ] U1 Probability refresher: densities, expectation, Gaussians in d dimensions, mixtures, conditional distributions (sessions 1 and 2 on 14 Nov covered densities, expectation, variance, the 1D Gaussian, conditional probability and Bayes' rule, mixtures and responsibilities, and the Gaussian with equal spread in d dimensions; session 3 began covariance matrices and stopped early; still to do: finish covariance matrices, the plotting exercise, and the owner's note; work in `docs/study/U1/`)
- [ ] U2 The noising process: step by step, the continuous-time limit, the distribution at time t
- [ ] U3 The score, Tweedie's formula, and why training a denoiser learns the score
- [ ] U4 Exact scores for a mixture and for a finite training set
- [ ] U5 Running the process backwards: the reverse process, the probability-flow ODE, simple samplers

## Phase 2: reproductions (one note each)

- [ ] R1 Sampling with the exact copying score returns training points; with the true score, new points (15 Nov: finding F-001 proposed, exploratory, no sceptic pass yet; the note is still to write)
- [ ] R2 Two training timescales on a Gaussian mixture
- [ ] R3 The time during generation when a sample commits to a class, and how it moves with dimension
- [ ] **Gate G1:** R2 reproduces in kind

## Phase 3: the question

- [ ] H1
- [ ] H2
- [ ] H3
- [ ] **Gate G2 (week 16):** at least one hypothesis shows a clear signal across seeds

## Phase 4: confirmation and writing

- [ ] Analysis plan committed
- [ ] Confirmation runs
- [ ] Sceptic pass on every finding
- [ ] Paper draft, preprint, site updated, code released

## Session log

- 13 Nov 2026, research, session 1. Created the project folder under `Quant/interlude` from the four source documents. Fetched more than 20 papers from arXiv; read the main text of 9 and parts of 11 (depth per paper in `RELATED_WORK.md`). Wrote the related-work file, the G0 recommendation, proposed hypotheses 0.2, and this file. No code, no runs, nothing committed.
- 14 Nov 2026, research, session 1 (continued). Owner accepted Gate G0. Recorded as D-005; hypotheses 0.2 marked in force; pointer added to spec section 3.
- 14 Nov 2026, research, session 1 (continued). Second reading pass: main text of the four unfinished spec papers, theorem statements of the lazy-regime paper, eleven follow-up papers opened. No Gate G0 verdict changed. Added an addendum to the G0 file (two new spec problems, two proposals, hardware note). Hardware recorded as D-006. No code, no runs, nothing committed.
- 14 Nov 2026, research (continued). Owner adopted the two-sided H3 (D-008).
- 14 Nov 2026, build. Scaffold written under an approved plan: project file, data, noise schedule, exact scores, results store, config format, fake experiment, command line, pre-commit, GitHub workflow, README. 81 tests, lint and type checks pass. First commit made. Requests R-001 and R-002 filed.
- 14 Nov 2026, study, U1 session 1 (60 minutes). Densities, expectation, variance, the 1D Gaussian. Owner derived Var(X) = E[X²] − μ² and Var(aX + b) = a²Var(X) with hints; asked for the full answer on the log of a Gaussian. Reading list (checked), derivations and five exercises saved in `docs/study/U1/`. Explain-back moved into the exercises because the hour ran out.
- 14 Nov 2026, study, U1 session 2. Conditional probability and Bayes' rule (no hints), variance of a mixture, typical distance √d in d dimensions, responsibilities in a mixture (full working given on request). Explain-back done and corrected. Exercise set 2 and a plotting script (`docs/study/U1/mixture_plot.py`, run once to check) saved.
- 14 Nov 2026, study, U1 session 3 (stopped early by the owner). Covariance of three small cases correct without hints; covariance matrices and σ²I needed the full answers. One check question left open; no explain-back. Next session should start by asking whether matrices are new.
- 14 Nov 2026, study (reading material, owner away). Wrote `docs/study/U1/primer_matrices.md` (covariance matrices, slowly, with self-check) and, ahead of U2, `docs/study/U2/preview.md` and a checked `docs/study/U2/reading.md`. Every number in them was checked by simulation. U1 session 4 not started.
- 14 Nov 2026, build (owner away, on the owner's instruction). Created a private GitHub repository and pushed; the GitHub checks passed. Built the website in `web/`: six pages, mathematics rendered at build time, no JavaScript, fonts 137 KB. Checked at 375, 768 and 1440 pixels, light and dark, and in print. Not published. Choices recorded in D-010. Open for the owner: public or private, whether and where to publish, author name, wording of the AI statement.
- 14 Nov 2026 (later). Owner chose to keep the repository private and the site unpublished. Wrote a private design document for the owner, "Interlude: research product design" (https://claude.ai/artifact/7i5vsVK8nfmr2abSCokuoX): the product, hypotheses, method, system, rules, plan, current state, and ten ranked proposals to strengthen the project. The first two proposals were then approved by the owner.
- 14 Nov 2026, build. Built the sampler, the copy test, a small network, the training step and a speed command (D-011). With the copying score in 8 dimensions every one of 2,000 samples landed on a training point and all 64 training points were reached, over three seeds; with the true score fewer than 0.5% counted as copies. In 2 dimensions about 1 fresh point in 9 passes the copy test by chance, so the copy share needs a baseline there (request R-003). Training speed measured: reproduction R2 fits at small n; its largest size would take about 16 hours. 117 tests, lint and types pass. Not committed.
- 15 Nov 2026, research. Proposed answers to request R-003, after reading Bonnaire et al. appendices A.1 and B.1: store each copy share next to a measured chance baseline and make copy claims only at d = 8 or above; draw training times over the paper's 1,000 DDPM steps (an inference: the paper does not say how it draws them); write R1 up as a small exploratory finding. Found that the paper's network has layer normalisation and adds time to every block, unlike ours; filed request R-004 to the build track. Waiting on the owner's agreement. No runs.
- 15 Nov 2026, research (continued). Owner agreed all three answers (D-013; R-003 accepted). Wrote `configs/r1.yaml` and `scripts/r1_exact_scores.py` and ran R1: in d = 8 the copying score gave copy share 1.0 on all three seeds and the true score at most 0.0005, equal to fresh draws; in d = 2 fresh draws pass the copy test about 1 time in 10. Entered as finding F-001 (proposed, exploratory). Run time 11 s, memory 0.3 GB.
- 15 Nov 2026, research (continued). Re-read Bonnaire et al. for how they measure the two times: by eye from curves, with no numeric threshold. Proposed mechanical definitions in `docs/research/TIMESCALES.md`: memorisation time from copy share against the measured chance baseline, generalisation time from sliced Wasserstein distance against a measured floor, both fixed before R2. Owner agreed (D-014). No runs, nothing committed.
- 15 Nov 2026, research (continued). First literature watch (15 Sep to 14 Nov), abstracts only. Eleven new papers. Two overlap hypotheses: Urfin et al. 2609.35377 (the tangent-kernel spectrum explains the two timescales; bears on H1) and Verma et al. 2610.11670 (basins around training points form before copies appear, onset proportional to n, on a Gaussian mixture too; bears on H2 P2c and H1 (c)). No hypothesis changed; both added to the reading list. No runs.
- 15 Nov 2026, research (continued). Read both overlapping papers (main text and relevant appendices; `RELATED_WORK.md` B12, B13). Neither answers H1, H2 or H3: Urfin et al. is for frozen noise copies and a kernel limit; Verma et al. never compare with the true or copying score. Verma et al. used exactly the Bonnaire et al. mixture settings, including the linear 1,000-step schedule behind D-013. Inference noted: for frozen noise, Urfin et al.'s formula suggests lower noise memorises later, which bears on the H3 check. No runs, nothing committed.
- 15 Nov 2026, research (continued). Checked the "low noise first" inference behind H3 against Latourelle-Vigeant et al. section 3: the paper states the bump-fitting time only as about n at one noise level; the direction follows from its eq. 36 and Assumption 4 (derived here; for its example kernel, about 13n at t = 0.01 against 655n at t = 0.5, checked numerically), but it is about training-loss overfitting, not H3's crossing. H3 unchanged; caveat and a suggested extra measurement added to `HYPOTHESES.md`. Nothing committed.
- 15 Nov 2026, research (continued). Opened the seven never-fetched papers of part F (`RELATED_WORK.md` D3). Read properly: Wu et al. (a large learning rate keeps SGD off the copying score at low noise; threshold scales with σ²) and Farghly et al. (test loss stays bounded up to a training time of order 1/s_t², longest at low noise); main text of Song et al. on selective underfitting; the rest at abstract depth. No hypothesis changed. H3 now has three "low noise last" sources against one, and the learning rate must be fixed and varied deliberately when H3 is designed. Nothing committed.
- 15 Nov 2026, research (continued). Read Bonnaire et al. appendix A in full and George, Veiga, Macris (main text). Neither gives the step at which either time falls for the mixture; that number is only in a figure image. Proposed an R2 design in `docs/research/R2_DESIGN.md`: a one-seed pilot at n = 128 and 256 to find the two times and the real cost, then n = 128 to 512 (1024 if affordable) with five seeds. Cost grows roughly like n². Waiting on the owner and the build track. Nothing committed.
- 15 Nov 2026, build. Did request R-004 and answer (b) of D-013 (D-015). The network now has three residual blocks with layer normalisation and a weight-free time code added to every block; its parameter count equals Bonnaire et al.'s formula for 25 combinations of d and W (102,024 at d = 8, W = 128). Training now picks one of 1,000 DDPM steps evenly, β from 0.0001 to 0.02, t = −½ log ᾱ. Speed re-measured: unchanged at n = 128, about a quarter slower at n = 4096 single precision (51 steps per second; one 8-second reading each, peak memory 0.5 GB). Three network details the record does not fix are listed in D-015 for the research track. 145 tests, lint and types pass. Not committed.
- 15 Nov 2026, build. Built the training experiment under an approved plan (D-016): a `train` config kind, checkpoints that hold weights, momentum and the random stream's position, resuming that reproduces an uninterrupted run exactly, and at each checkpoint the copy share of M ODE samples next to a once-per-run chance baseline (new column `copy_baseline`). The other measurements are left missing; their definitions are asked for in R-005. Sizing: sampling costs about 1.1 seconds per checkpoint; R2's pilot at n = 128 plans at about 91 minutes. No real run. 155 tests, lint and types pass. Not committed.
- 15 Nov 2026, build. The owner answered R-002: measurement columns may stay empty when no honest value exists, never a placeholder number (D-017). Docs only; no code change was needed.
- 15 Nov 2026, research. Proposed answers to R-005 and R-001 in `REQUESTS.md`: sliced Wasserstein with 512 fixed directions and a stored floor; 10,000 samples per checkpoint instead of 2,000, because a throwaway check showed 2,000 cannot see a 10% error in the blob centres; novelty and fidelity as nearest-neighbour distances against equal-sized sets; KL from the ODE's exact density instead of the paper's estimate; score errors on three point sets, scaled to noise-prediction error, with new columns `eval_set`, `gap` and `rho`. Waiting for the owner. Nothing committed.
- 15 Nov 2026, research. The owner agreed the R-005 and R-001 answers ("Yes, agree all"); recorded as D-018. `R2_DESIGN.md` now uses 10,000 samples per checkpoint and no longer says our network differs; `TIMESCALES.md` notes the KL change. Nothing committed.
- 15 Nov 2026, build. Built the D-018 measurements under an approved plan (D-019): new columns `sw_floor`, `eval_set`, `gap`, `rho`; the time draw as a setting; KL from the sampler's exact density, measured at 15 times the sampling cost, so every fourth checkpoint. One full checkpoint at M = 10,000 took about 110 seconds, peak 1.0 GB. R2 pilot estimate about 116 minutes. Not committed.
- 15 Nov 2026, research. Wrote the two R2 pilot configs (n = 128 and 256, seed 0, 40 checkpoints from 1,000 to 4 million steps, the source's network, optimiser and data, D-018 measurements). The planner estimates about 119 minutes and about 2.5 hours; nothing was started. `R2_DESIGN.md` says to run n = 128 first and size n = 256 from it. Nothing committed.
- 15 Nov 2026, research. Checked D-015's three open network details. Fig. 8 shows the skip leaving before the time code enters and shows no activation; the authors' public code fixes all three, and all three differ (GELU, skip without the time code, a sinusoidal table on the step number). Two training details also differ (no step 0; exactly n/2 per blob). Recorded in `RELATED_WORK.md` B1, which also corrects the earlier "no code link" note; request R-006 opened. Nothing committed.
- 15 Nov 2026, build. Built R-006 under an approved plan (D-020): GELU, the skip without the time code, the authors' time-code table on the (fractional) DDPM step, training on steps 1 to 999, and a `split: equal` data setting, turned on in both pilot configs. Speed table re-measured (n = 128 single precision 846 steps per second). Pilot estimates now about 2.2 hours (n = 128) and 2.8 hours (n = 256). 184 tests, lint and types pass. Not committed.
- 15 Nov 2026, research. Checked R-006 (D-020): 184 tests pass, the planner gives 2.2 and 2.9 hours. The owner approved the n = 128 pilot; started it (the planner then said 2.5 hours). First checkpoint written, about 0.7 GB of memory. Research notes not committed.
