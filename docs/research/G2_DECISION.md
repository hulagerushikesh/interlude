# Gate G2: decision

Research track, drafted 21 December 2026. **Decided 30 December 2026: passed on H2 (owner: "Pass G2, start writing"; D-040).** The owner first declined to decide on 21 December ("we cannot stop now") and widened H2 instead (D-038, D-039); section 8 brings the evidence up to date and is what was decided. Sections 1 to 7 are the 21 December draft, kept for the record; where they differ from section 8 (the decision id, "two cells", "no further training"), section 8 holds.

---

## 1. What the gate asks

*(cited, `PROJECT_SPEC.md` section 6, Phase 3)* "Gate G2, week 16: at least one hypothesis shows a clear signal across seeds. If none does, publish the reproductions as a series and choose a new question."

"Clear signal across seeds" is not defined further in the spec. This draft reads it as: a prediction, fixed before its runs, met in at least four of five fresh seeds in a confirmation, and passed by a fresh sceptic session. That is the bar H2's confirmation plan set itself (`H2_CONFIRM_PLAN.md` sections 3 to 6).

The spec places the gate at week 16. The first commit is dated 14 November 2026, so today is about week 6. Reaching it early is allowed; the spec gives a latest date, not an earliest.

## 2. Recommendation in one line

**Pass Gate G2 on H2, close H1 and H3 at the exploratory level, and move to Phase 4 (sceptic passes, writing, release) with no further training planned.**

## 3. Where each hypothesis stands

### H1: one-knob smoothing describes the network in the window. Not supported in this setting.

- F-003 (exploratory; D-029): at n = 512, 1,024 and 2,048 no smoothing family beats a plain mix of the true and copying scores, which meets H1's stop condition. At n = 256 the fitted mixture wins slightly, and that win depends on how the average is taken.
- No sceptic pass yet. Phase 4 needs one.
- This does not count towards the gate.

### H2: a quality dip before copying, whose recovery is copying. Confirmed in kind, in two cells of this harness.

- F-004 (cell A, d = 16, n = 192) and F-005 (cell B, d = 24, n = 160): confirmation runs on fresh seeds 20 to 24, rules frozen and pushed before the first seed. P2a (the dip) met in 5 of 5 seeds in each cell, P2b (it settles at the copying level) in 5 of 5 in each. Both are **sceptic-passed** (19 December, fresh session).
- F-006 (exploratory): the same stored networks, sampled again with the stochastic sampler, also give 5 of 5 and 5 of 5 in both cells.
- **This meets the gate as read in section 1.**

What it does not show, kept from the sceptic pass and to be carried into every write-up:
- No run generates well on the grid before the dip: the best quality before the rise is already near the copying floor. "Recovery" means back down from the peak, not back to good samples.
- The rise and the fall may be one copying process (samples drifting towards the training points, then locking on), not a separate failure that copying repairs. This is not ruled out.
- Both cells lie outside H2's own search grid (d = 8 and 32, two widths, SGD and Adam). The grid was not searched in full, so H2's stop condition was neither met nor needed. One width, one optimiser (SGD), one noise schedule, one data kind (two Gaussian blobs). Sample quality is measured one way only (sliced Wasserstein distance).

### H3: the time each noise level starts copying follows a power law. Not testable in this harness at the scale this laptop allows.

- F-007: inside the informative band (the five lowest noise levels) no level ever gets halfway to copying in any of the 50 stored runs, so no crossing time and no slope exist there.
- F-008 to F-011: at those levels the network stays near the true score, and about half its movement is towards none of the four named references (true, copying, best Gaussian fit, pure noise). It is partly shared between seeds and leans mildly outwards.
- F-012 and F-013: a quarter of the learning rate, carried to the same learning rate × steps as the stored runs, still does not cross. It stays ahead of the stored runs, but moves about 0.01 in 1.5 million steps. By the rule fixed before that run, no further continuation.
- Just above the band, lower noise turns later in 34 of 34 runs (F-007, exploratory, read after the main result). That is the "picture A" direction, but it is outside the band H3 is stated for.
- All H3 findings are exploratory and none is sceptic-checked.

`H3_PLAN.md` section 4 said the order above the band would go to a step 3 confirmation. This draft proposes **not** to run it (section 5, option A): it would need sets of five seeds at three n, tens of hours of laptop time, for an observation outside the band the hypothesis is about. It stays reported as an exploratory observation.

## 4. What passing means for the next weeks

Phase 4 *(cited, `PROJECT_SPEC.md` section 6)*: analysis plan, confirmation runs, sceptic pass on every finding, paper draft, preprint, site, code release. Concretely, with no new training:

1. **Sceptic passes**, one fresh session each, on the findings without one: F-001, F-003, F-006, and F-007 to F-013 taken together. Read-only, minutes of laptop time each.
2. **Hypothesis statuses** updated in `HYPOTHESES.md` (section 7).
3. **Writing**: a plain-English article on the site, then a short paper whose main result is H2 with its limits, and H1 and H3 as reported nulls.
4. **Release**: the code repository made public and the site updated. Each publishing step is asked for separately.

Not planned: more H2 cells, the H3 step 3 confirmation, d = 32 sets, and the optional small-image check (spec section 4; it needs free GPU time, which the $0 budget does not have).

## 5. The choices

- **A. Pass on H2, stop training, move to Phase 4.** *(recommended)* Laptop cost: almost none. Risk: H3's one positive pattern stays exploratory.
- **B. Pass on H2, but first confirm H3's above-band order.** Five fresh seeds at three n, likely tens of hours of laptop time (not costed; the planner would give the figure before any approval). Adds one confirmed but narrow observation.
- **C. Do not decide yet; search more of H2's grid** (d = 8 and 32, Adam, a second width). Tens of hours per cell. Would widen H2 beyond two cells.

## 6. Decision entry, to add to `DECISIONS.md` on approval (option A)

> **D-038  Gate G2 passed on H2; H1 and H3 closed at the exploratory level**
> Date: (the day the owner approves)
> Decided by: owner ("…"), on research's draft `G2_DECISION.md`.
> Decision: Gate G2 passes: H2 (a) and (b) were confirmed in kind in two cells on fresh seeds, 5 of 5 each, and passed a fresh sceptic session (F-004, F-005). H1 is closed as not supported in this setting (F-003). H3 is closed as not testable in this harness: no noise level in the band reaches halfway to copying at either learning rate tried (F-007, F-012, F-013); the low-noise-last order above the band is reported as exploratory, not confirmed. No further training is planned; the project moves to Phase 4.
> Alternatives: confirm H3's above-band order first (option B); search more of H2's grid before deciding (option C).
> Why: the gate's bar is met; further H3 runs cost tens of laptop hours for an observation outside the hypothesis's band; the value of the project now lies in checked findings written up and released.
> Revisit if: a sceptic pass fails F-004 or F-005 on re-reading, or a paper appears that already reports the H2 result in this form.

## 7. Edits to make on approval (option A)

- `HYPOTHESES.md`: H2 status to "Supported in kind, two cells (F-004, F-005; sceptic-passed); limits as in G2_DECISION.md section 3". H3 status to "Not testable in this harness (F-007, F-012, F-013; exploratory)". H1 unchanged.
- `PROGRESS.md`: tick H2, H3 and Gate G2 in Phase 3, with the date and D-038.
- `H3_PLAN.md`: a closing line saying step 3 is not run, by D-038.
- The progress page, only if the owner asks.

## 8. The decision as taken, 30 December 2026

**What changed since the draft.** H2 was widened one change at a time (D-038) and then tested on denser centres (D-039):
- Cell D (d = 32, n = 128): P2a 4 of 5, P2b 5 of 5; holds (F-015, sceptic-passed).
- Cell F (width 256): P2a 3 of 5 on the fixed grid, P2b 5 of 5; does not hold as read on that grid (F-017, sceptic-passed with changed wording).
- Denser test at width 256, new seeds 40 to 44: P2a 4 of 5; the prediction held, so F-017's failure is put down to the grid's timing (F-018, sceptic-passed with changed wording). The pass is narrow (two seeds within 0.004 of S) and depends on where the centres fall.
- Cell E (Adam) did not start: with Adam the copy share is still below 0.9 at 2.45 million steps (0.872, rising slowly; one seed, one learning rate), so the plan's rule never sets its length (F-014, exploratory).

**Decision.** Gate G2 passes on H2. H2 (a) and (b) are confirmed in kind on fresh seeds with rules fixed in advance in cells A and B (5 of 5 each), D (4 of 5 and 5 of 5) and, for the dip, at width 256 on denser centres (4 of 5); each passed a fresh sceptic session. H1 stays closed as not supported in this setting (F-003). H3 is closed as not testable as planned (on fresh points) in this harness (F-007, F-012, F-013); the above-band order stays exploratory. (Sceptic pass S4, after the decision: on noised training points the same runs do cross the band, lower noise later, in 41 of 50 runs; read after the fact, decides nothing.) Cell E is not run. The project moves to Phase 4: sceptic passes on the findings still without one, figures, a site article, the paper, and release, each publishing step asked for separately (`PHASE4_PLAN.md`, proposed). No further training is planned; any new run needs its own plan and approval.

**Limits carried into every write-up**, in addition to those in section 3: one optimiser (SGD; Adam, at one learning rate and one seed, had not reached the copying point by 2.45 million steps), one data kind, one sampler for the confirmations (the stochastic sampler checked on cells A and B only, F-006), one quality measure; at width 256 the dip is small, close to the seed spread, and found only on denser centres.
