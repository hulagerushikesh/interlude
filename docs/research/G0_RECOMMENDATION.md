# Session 1 report: project summary, spec review and Gate G0 recommendation

Research track, 13 November 2026. No code was written and nothing was run.

This file holds the four things the kickoff prompt asked to be told directly: the summary (part 1), the problems in the spec (part 2), the Gate G0 recommendation (part 3) and the questions for the owner (part 4). The reading behind it is in `RELATED_WORK.md`. Entry labels such as "B4" refer to that file.

Every mathematical statement is labelled **derived here**, **checked numerically** or **cited**. Nothing in this session was checked numerically, because that needs code.

---

## Part 1. The project in ten sentences

1. A diffusion model, trained for a while, makes good new samples; trained for much longer, it starts handing back its own training data.
2. Interlude asks what the model has actually learned in the stretch between those two moments, and why sample quality has been seen to get worse and then better again inside it.
3. Hypothesis H1 says that in this stretch the model behaves as if it had learned the training set with each point blurred by a Gaussian of some width h, and that h shrinks as training goes on, in the same way for every training-set size once time is divided by that size.
4. Hypothesis H2 says the dip in quality can be produced in a small setting where everything is computable, and that its cause can be found by removing suspects one at a time.
5. Hypothesis H3 says the model does not start copying at all noise levels at once: middle noise levels go first, in an order that can be predicted from the data.
6. The method is to train small networks on synthetic data (mixtures of Gaussians and simple shapes), where the ideal answer, the copying answer and every blurred version in between are given by formulas, and to compare the network against those formulas at many saved moments during training.
7. Before attacking the question, the owner learns the mathematics in five study units and reproduces three known results, publishing a note for each.
8. There are three gates: G0 (now) asks whether the three gaps are still open; G1 asks whether the known two-timescales result reproduces; G2, at week 16, asks whether at least one hypothesis shows a clear signal across random seeds.
9. Results are protected by rules: at least five seeds, exploration kept apart from confirmation, predictions written down before confirmation runs, null results reported, and nothing called proven without a written proof and a sceptic pass.
10. The outputs are a public site of notes, an open code repository and one paper, all made on a laptop with a budget of $0.

---

## Part 2. Problems in the spec

Ordered by how much they matter. "Section" means a section of `docs/PROJECT_SPEC.md`.

### The mathematics of section 4.2

**The three formulas are correct.** Derived here:
- True score. If x_0 is drawn from component k, so x_0 ~ N(μ_k, Σ_k), then x_t = a_t x_0 + s_t ε is a Gaussian with mean a_t μ_k and covariance a_t² Σ_k + s_t² I, because scaling a Gaussian scales its mean by a_t and its covariance by a_t², and adding independent Gaussian noise adds covariances. Mixing over k gives the stated mixture.
- Copying score. Put x_0 = x_i with probability 1/n. Then x_t ~ N(a_t x_i, s_t² I). Stated mixture follows.
- Smoothed score. Put x_0 = x_i + h η with η a standard Gaussian. Then x_t = a_t x_i + a_t h η + s_t ε, a Gaussian with mean a_t x_i and covariance (a_t² h² + s_t²) I. Stated mixture follows, and h = 0 gives the copying score.

Small omissions, not errors: the true mixture needs its component weights π_k in the formula; the training points must be distinct; and "reproduces training points" is exact only in the limit of zero final noise.

**M1. The smoothed score is the copying score at a higher noise level, relabelled.** Derived here, not yet checked numerically. Write p_copy(x; a, s) for the mixture of N(a x_i, s² I). The smoothed density at time t is the mixture of N(a_t x_i, (a_t² h² + s_t²) I). Choose a second time t′ by a_t′² = 1 / (1 + h² + s_t²/a_t²) (for a VP process, where a² + s² = 1), and let c = a_t′ / a_t. Then the smoothed density at x equals c^d times p_copy(c x; a_t′, s_t′), so

  smoothed score at (x, t, h) = c × copying score at (c x, t′).

For a VE process (a = 1) it is simpler: the smoothed score with width h at noise σ is the copying score at noise √(σ² + h²). This matches eq. 8 of Kaiser and Kollmann (cited, B7).
Consequence: fitting h at one noise level asks "which noisier version of the copying score does the network resemble here?". That is a meaningful question, but H1 should be described that way, and it makes clear that this family adds nothing the copying score does not already contain.

**M2. The family is isotropic, and for the shape datasets that is known to be the wrong kind of smoothing.** Sampling with the smoothed score gives training points plus Gaussian noise of width h in every direction (derived here: it is the exact reverse of noising the blurred training set). Chen shows trained networks on a circle smooth along the circle and not across it (cited, A1 section 6.2 and the remark in section 5). Gabriel et al.'s smoothing also stays on the data's subspace (cited, A2 Proposition 1). So on the circle, sphere and sheet datasets of section 4.1, H1 as written is likely to fail for a reason unrelated to its main idea.

**M3. The width cannot be identified at high noise.** Derived here: when s_t is large compared with a_t times the spread of the data, the true, copying and smoothed scores are all close to −x/s_t², for any moderate h. The fit of h is then flat and its value is noise. The fit means something only in a middle band of noise levels. The results table (section 11) has no column recording how well determined h is.

**M4. Section 4.4 does not say how errors at different noise levels are scaled.** Derived here: score magnitudes grow like 1/s_t as noise falls, so raw squared error is dominated by the lowest noise levels. Errors need a stated scaling (for example multiplying by s_t², which turns score error into error in the predicted noise) before any two noise levels can be compared. H3 compares noise levels, so it depends on this.

**M5. Section 4.4 evaluates only on points drawn from the noised true distribution.** Training supervises the network only near noised training points, and sampling visits yet other regions (cited, B7 section 4). The same network can look "true-like" on one set of points and "copy-like" on another. One evaluation set is not enough; three are needed: noised training points, noised fresh points, and points along sampling paths.

### Hypotheses

**H-a. H1's baseline is not a fair opponent.** The stop condition compares a one-parameter fit (h) with "interpolating between the true and the copying score", without saying whether the mixing weight is fitted. Both sides should have exactly one fitted number per noise level.

**H-b. H1 does not say whether there is one width per checkpoint or one per checkpoint and noise level.** The statement says "some width h"; the test says "at each checkpoint and noise level, fit the width". The second is far more flexible and far easier to satisfy.

**H-c. H1's expected behaviour inside the window conflicts with a known result.** Two networks trained on different training sets learn nearly the same score until copying begins (cited, B2 Fig. 2 and Fig. 6b). A blurred training set depends on the training set. Those can both hold only if h is at least as large as the typical gap between neighbouring training points. So inside the window h should sit at a floor set by n and d, and drop only near the onset of copying. "h shrinks as training goes on" probably describes the end of the window, not the window.

**H-d. H3's crossing test is undefined where the two reference scores coincide.** "The training time at which the network becomes closer to the copying score than to the true score" has no meaning at noise levels above the collapse time, where the two scores are nearly equal (cited, C2 eq. 5), and tiny fluctuations decide the answer. It needs a normalised position between the two scores and a rule for which noise levels are included.

**H-e. H2's stop rule is by calendar, not by coverage.** "Four weeks of search without a dip" does not say which settings must have been tried. Since the one matching synthetic study reports no dip (cited, B1 appendix B, Fig. 9), a null is a likely outcome and should be defined by a fixed list of settings.

**H-f. "Generalisation time" and "memorisation time" are never defined.** Section 4.4 lists them as derived quantities and section 11 has a `method` column, but no threshold or rule is given. They must be fixed before R2, since Gate G1 is judged on them.

### Measurement

**C1. The copy criterion breaks at d = 2, where the spec says to start.** Derived here, by a standard argument, not checked numerically: for points scattered at roughly uniform density in d dimensions, the ball around a query point out to its second-nearest neighbour contains the nearest neighbour at a uniformly random fraction of its volume, so (r₁/r₂)^d is uniform between 0 and 1 and the chance that r₁/r₂ < 1/3 is (1/3)^d. For perfectly honest fresh samples that is about 11% at d = 2, 0.015% at d = 8 and negligible at d = 32. At d = 2 one fresh sample in nine would be labelled a copy. The criterion (cited, B1 eq. 6) was designed for images. Either subtract this baseline or measure copying only from d = 8 up.

**C2. Also at d = 2, the copying and true scores differ only at almost zero noise.** Derived here from the cited formula C2 eq. 10 with unit variance: t_C ≈ 0.001 for n = 512. There may be no window to study in two dimensions with hundreds of points. Two dimensions are good for pictures and for learning, and poor for H1 to H3.

**C3. The sampler differs from the result being reproduced.** The spec fixes the probability-flow ODE; the timescales paper's mixture experiment used a stochastic sampler (cited, B1 appendix B). With an imperfect score the two give different distributions. R2 should state this as a known difference or run both.

**C4. The KL estimate is unspecified, and the published one assumes what we are testing.** The estimator in the timescales paper assumes the learned score is accurate (cited, B1 text after eq. 28). In low dimension the ODE sampler allows the model's exact log-density to be computed along each path; that is the better choice and should be requested from the build track.

**C5. Reference-set size affects every distance.** A model that outputs exact training points has a non-zero distance to the truth that depends only on n. That floor should be computed and drawn on every quality plot; without it "recovery" cannot be told from "now copying".

### Compute and schedule

**K1. Gate G1 as described may not fit on a laptop.** The reproduction target used up to 4 million full-batch steps, n up to 4,096, and about 10 GPU-hours for the largest run (cited, B1 appendix B). τ_mem grows with n and shrinks with width. A laptop version must use small n (64 to 512) and probably a different learning rate, and "reproduces in kind" must be defined for that reduced range before the runs.

**K2. Some settings in section 4 can never reach copying.** For a fixed network there is a training-set size above which it cannot memorise however long it trains (cited, B1 Fig. 1 right and section 2). With 10⁴ parameters and n = 4,096 the instruction to checkpoint "well past the onset of copying" may be impossible.

**K3. The timetable is tight in two places.** Phase 0 asks for every paper to be read in full in one week; this session got through most but not all, and found about fifteen more that matter. Phase 1 gives five weeks for five units that include stochastic differential equations and Tweedie's formula, for someone new to the mathematics.

### Process and wording

**P1. Who writes the code in the study units?** Section 5 gives each unit a "Code" column (U4: "the three reference scores, with tests"), but TRACKS gives `src/` and `tests/` to the build track and the units to study sessions, which are research. Suggested reading: the owner's unit code lives in `notebooks/` or `docs/study/`, the library version is built separately by the build track, and Phase 0 builds the exact-score module before the owner has studied U4.

**P2. Two report formats.** The project `CLAUDE.md` sets one final-report shape; the owner's personal instructions for all projects set another. This session used the project's, because the kickoff prompt asked for it. The owner should say which wins here.

**P3. Small factual updates to section 2.1.** The Kaiser and Kollmann paper now has a different title (B7). The Biroli et al. paper is arXiv 2402.18491. The "CVPR 2026 paper" is very likely arXiv 2601.19285 (A3). Section 2.3's first kill condition has partly triggered: see part 3.

**P4. Sections 6 has Phase 0 in week 1 and Phase 1 in weeks 1 to 5.** Presumably they overlap on purpose (build scaffolds while the owner starts U1), but Gate G0 sits between them and TRACKS says work stops at a gate.

---

## Part 3. Gate G0 recommendation

The decision is the owner's. These are recommendations with their evidence.

### Gap 1: what the learned score is inside the window. **Partly open.**

Closed parts:
- The blurred-training-set family and the idea that its width plays the role of training time are published (B7, eq. 8 and the sentence after it).
- Fitting formula scores to a network checkpoint by checkpoint and noise level by noise level is published, with a different family, on images (B6, section 5, Fig. 12), and with exact references and 15 seeds on discrete synthetic data (B5, Fig. 1b and Fig. 6).
- For very wide networks in high dimension with n about d, the learned score at every training time is known exactly, and it is a linear map plus bumps, not a blur (B4, section 1.2).

Open parts:
- No paper read measures, on continuous data with a known true score, how a smoothing parameter depends on training time, n and noise level, or tests the collapse against time divided by n.
- No paper read compares the competing one-parameter families against each other.
- Interlude's corner (low dimension, n much larger than d, small networks that learn features, non-Gaussian data) is explicitly outside B4 and untouched by the others.

**Recommended narrowing.** Keep H1, but turn it from "the score is a Gaussian blur" into a contest: which one-parameter family best describes the network between τ_gen and τ_mem, and how does its parameter move? See H1 in `HYPOTHESES.md`.

### Gap 2: the dip and recovery of quality over training time. **Still open, with a real risk it cannot be produced here.**

Evidence it is open: the paper that reported it says the mechanism is unknown (B3, section 3.2); the group that found the two timescales says, four months later, that their double descent is a different phenomenon and offers no explanation (B8, appendix A); a second, independent report in a different setup gives no cause in the part read (B9, section 4.2).

Evidence for the risk: the only synthetic study close to ours shows quality falling and then rising, with no dip before the rise (B1, Fig. 9). The original authors did not see the dip on ImageNet (B3).

New since the spec: one theory paper describes a stretch of training in which the model "generates neither the data distribution nor the training set", followed by collapse onto the training set (B4). Nobody has connected this to the dip.

**Recommended sharpening.** Replace "find the cause by elimination" with two stated predictions that can each fail. See H2 in `HYPOTHESES.md`.

### Gap 3: which noise levels turn sample-specific first. **Partly open.**

Closed parts: at the end of training, in image models, copying is formed at intermediate noise levels and the band can be predicted from the data (C1, Table 1 and section 4); the train-test gap peaks at intermediate noise and its onset per noise level over training has been plotted for real models (B7, Fig. 2).

Open parts: the order in training time, measured against exact true and copying scores; and a test of the two published formulas for it (B2 eq. 18, τ_mem ∼ P/σ^ν; B1 Theorem 3.2) alongside the collapse time (C2 eq. 10) in one setting.

**Recommended narrowing.** Drop "intermediate noise levels cross first" as the headline, since its end-of-training version is known. Make H3 a test of the published scaling in the band where the two reference scores differ. See H3 in `HYPOTHESES.md`.

### Overall

Proceed, with narrowed hypotheses. The kill condition in spec section 2.3 ("the score-smoothing papers or newer work already give the time-resolved description") is partly met by B4, B5 and B6, though not by the score-smoothing papers themselves. What remains is narrower than the spec assumed and is concentrated in low dimension, which is also what a laptop can run.

Two honest cautions for the decision. First, this is a crowded area: at least five directly relevant papers appeared between February and September 2026, several from the same few groups. Second, four of the papers in spec section 2.1 have not been read to the end, and about fifteen cited papers have not been read at all (list in `RELATED_WORK.md` part F). The recommendation could change once they are.

---

## Addendum, 14 November 2026: after the second reading pass

The owner accepted Gate G0 on 14 November (decision D-005) and then asked for the unread papers to be finished. This addendum records what that reading changed. Details are in `RELATED_WORK.md`.

**Verdicts.** Unchanged: gap 1 partly open, gap 2 still open, gap 3 partly open. Every paper in spec section 2.1 has now been read to the end of its main text. Eleven follow-up papers were opened, most only at abstract depth.

**Item M1 is now also cited.** The claim that the blurred-training-set score is the copying score at a higher noise level is stated in Adaloglou et al. (arXiv 2411.10257, section 3) for the VE case: ε_err(x, σ) = (σ/σ̃) ε*(x, σ̃) with σ̃² = σ² + δ². The VP version in M1 remains derived here and not checked numerically.

**New spec problem N1: fresh noise or a fixed noise table.** Spec section 4.3 does not say whether each training step draws new noise or reuses stored noise for each training point. With a fixed table of m draws per point the behaviour changes in kind as m changes (cited, B8 main text: harmless overfitting at m = 1, harmful from m = 2, no peak as m grows without limit). Recommended: fresh noise every step as the default, written into the config, with fixed tables only as a named variant.

**New spec problem N2: R3's target.** The spec points R3 at the large-d transition time of Biroli et al. and Handke et al. At d ≤ 32 that transition is smeared (cited, C2 and C3). Li and Chen's noise-then-denoise experiment with its ln(distance) window (cited, C4 Theorem 11 and Example 1) holds at any dimension. Recommended: R3 reproduces the Li and Chen window on a small mixture first, and treats the "how it moves with dimension" part as a second, optional step.

**New caution for H1 at d = 32.** In high dimension the blurred training set at its KL-best width is already dominated by a few training points (cited, Biroli and Mézard arXiv 2408.05807, section 2). H1's prediction of a training-set-independent "floor" should be expected to weaken as d grows.

**A sharper H3, offered for the owner's decision.** Two published models appear to give opposite orders in training time across noise levels: lower noise memorises later (cited, B2 eq. 18) and, as I read the formula for the bump-fitting rate, lower noise overfits sooner (my inference from the cited δ_n in B4 section 3.2; not a statement read in that paper). H3 as accepted predicts the first direction. Proposed change: state H3 as a two-sided test, "the crossing time is a monotone power law in the noise level inside the informative band; its sign decides between the two published pictures", and keep the same stop conditions. Adopted by the owner on 14 November (decision D-008) and applied as `HYPOTHESES.md` version 0.3.

**A concrete definition for the "informative band", also offered.** Use the participation ratio of the copying score's weights, computed from the training set alone at each noise level: 1/Y is the effective number of training points contributing at a typical noisy point (cited, C5 eq. 44). The band is where 1/Y lies between about 1 and a fixed fraction of n. Not applied; it needs a build-track measurement and the owner's agreement.

**A measurement to add to the list.** Split the network's score error into bias and variance across independently drawn training sets (cited, B8 eq. 4). Inside the window, "the score does not depend on the training set" is the statement that variance is small; the onset of copying is variance rising. It needs several training sets per setting, which the five-seed rule already provides if each seed draws its own training set.

### Hardware (answer to questions 1 and 2, part)

The owner's laptop is a MacBook Air with an Apple M2 chip and 8 GB of memory (decision D-006). What follows is reasoning, not measurement; no timing has been run.
- The MacBook Air has no fan, so it slows itself down when it runs hot for a long time. Per-step speed measured over a minute will overstate the speed of a two-hour run. The Phase 0 timing step should time a run of at least 20 minutes.
- 8 GB is shared between the system and any computation. The networks here (10⁴ to 10⁶ parameters) and datasets (at most 4,096 points in at most 32 dimensions) are tiny by comparison, so memory should not bind. The parts that could use memory are storing many checkpoints at once and computing all-pairs distances for 10,000 samples; both should be done in pieces.
- PyTorch can use the M2's built-in graphics processor at no cost. For networks this small it is often no faster than the processor. Which is faster is a question for the timing step, not something to assume.
- The reproduction target used about 10 GPU-hours for its largest setting (cited, B1 appendix B). Problem K1 stands: R2 must be scaled down, and by how much is unknown until timings exist.

---

## Part 4. Questions the owner must answer before Phase 0 can finish

*Status, 14 November: question 1 answered (MacBook Air, Apple M2, 8 GB; D-006). Question 8 answered (Gate G0 accepted; D-005). Question 9 answered by the request to finish the reading. The rest are open, and two more were added by the addendum: whether to adopt the two-sided H3, and whether R3 should target the Li and Chen window first.*

Hardware and tools
1. What is the laptop's processor (for a Mac: which Apple chip, or Intel) and how much memory does it have?
2. Roughly how many hours can it be left running unattended, and can it run overnight?
3. Have you used a free GPU notebook (Google Colab or Kaggle) before? Do you have accounts?

Background, so the study units start at the right place
4. Calculus: are you comfortable with derivatives, the chain rule, integrals, and gradients of functions of several variables?
5. Linear algebra: vectors and matrices, matrix multiplication, eigenvalues, what a covariance matrix is?
6. Probability: densities, expectation, the Gaussian, conditional probability and Bayes' rule?
7. Python: what have you written so far, and have you used NumPy or PyTorch?

Decisions raised by this session
8. Gate G0: do you accept "partly open, still open, partly open" and the narrowed hypotheses in `HYPOTHESES.md`, or do you want the remaining reading done first?
9. Should the next research session finish the unread papers (the four from the spec, then the list in `RELATED_WORK.md` part F) before the build track starts the scaffold?
10. Starting dimension: given problems C1 and C2 above, do you agree to keep d = 2 for learning and pictures only and take measurements for the hypotheses from d = 8 up?
11. Which final-report format should sessions in this project use: the project's or your personal one (problem P2)?
12. Study-unit code: confirm the reading in problem P1, or say how you want it split.
13. Should this folder be given a remote repository now (private or public), or stay local until the first note is ready?
