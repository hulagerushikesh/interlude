# Phase 4 plan: checking, writing and release

Research track, 30 December 2026, after Gate G2 passed on H2 (owner: "Pass G2, start writing"; D-040). **Status: approved 30 December 2026, binding (owner: "Approve and start"; D-041).** Every publishing step (making the repository public, putting the site online, posting a preprint) is asked for separately, on its own day, whatever this plan says.

*(cited, `PROJECT_SPEC.md` section 6)* Phase 4: "Analysis plan committed; confirmation runs; sceptic pass on every finding. Paper draft, preprint, site updated, code released." The confirmations are done (Phase 3); this plan covers the rest. No training is planned.

---

## 1. Sceptic passes on every finding still without one *(decided: read-only, fresh session each)*

Only sceptic-passed findings may be published (`FINDINGS.md` header). Still without a pass:

| Pass | Findings | What it checks |
|---|---|---|
| S1 | F-001 (R1) | Exact copying score returns training points; the true score gives new points |
| S2 | F-003 (H1) | The null: no one-knob smoothing family beats the plain mix at n ≥ 512 |
| S3 | F-006 | The sampler check on cells A and B |
| S4 | F-007 to F-013 together (H3) | No band level crosses halfway; the diagnosis of what the network does there |
| S5 | F-014 and F-016 together | The two length pilots (Adam still below 0.9 at 2.45 million steps; width 256 copies about six times sooner) |

Each is a separate fresh session, minutes of laptop time, no training. A pass that fails or changes wording is applied before the finding is used anywhere.

## 2. Figures *(decided: one script per figure, from stored results only)*

Each figure is drawn by its own script `scripts/fig_*.py` from stored results, with every seed shown and the precomputed floors drawn, and its numbers recorded in `FINDINGS.md`. Planned:

1. **The H2 curve**: quality distance over training for cell A, all five seeds, with the copying floor and the perfect-sample floor; the dip, the peak and the settling marked.
2. **H2 across settings**: the same for cells B, D and the width-256 denser test, one panel each, with each seed's P2a and P2b outcome.
3. **Copy share against quality** for cell A: shows the fall coinciding with copying.
4. **The H1 null**: each smoothing family's score error against the plain mix, by n.
5. **The H3 band**: how far each noise level gets towards copying, showing no band level crosses halfway.

Plots use Matplotlib (in the spec's stack). Exact styling follows `DESIGN.md` for the site versions.

## 3. Site article *(decided: research writes the text; build lays it out)*

One plain-English article for the site: what the question is, what the dip is, what we found and what we did not, with figures 1 to 3, written for a reader with no machine-learning background. The site frame exists in `web/` and has never been published; the design review by the owner (`PROGRESS.md` Phase 1 item, `DESIGN.md` step 4) comes first. Any layout or component work is filed as a build request in `docs/REQUESTS.md`. The draft is shown to the owner on a local preview before anything goes online.

## 4. Paper *(decided: LaTeX in `paper/`, built locally with Tectonic, which is already installed)*

A short paper; main result H2 with its limits; H1 and H3 as reported nulls; R1 and R2 as the reproductions the harness was checked on. Outline:

1. Introduction: the window between good generation and copying, and the reported quality dip (sources from `RELATED_WORK.md`, each read, not quoted from memory).
2. Setting: Gaussian mixtures where the true, copying and smoothed scores are exact; the harness and its checks (F-001, F-002).
3. Method: predictions fixed before runs, fresh seeds, frozen readers, sceptic passes.
4. Result: H2 (a) and (b) in four settings, with every seed (F-004, F-005, F-015, F-017, F-018), and the sampler check (F-006).
5. What it does not show: no good-sample phase before the dip; the rise and fall may be one copying process; SGD only; one data kind; the width-256 dip is small and grid-dependent.
6. Nulls: H1 (F-003) and H3 (F-007 to F-013).
7. Related work and conclusion.

Before the introduction is final, a fresh literature watch checks whether anyone has reported this result in this form (D-040's revisit condition). Every number in the paper comes from `FINDINGS.md`; the paper gets its own sceptic pass when the draft is complete.

## 5. Release *(each step asked for separately)*

1. Code: the repository `hulagerushikesh/interlude` made public, after a secrets scan of the whole history and a README check.
2. Site: deployed to free static hosting.
3. Preprint: check first whether the preprint server needs an endorsement for a first-time author (spec section 8).

## 6. Order and time

| Step | What | Laptop load | Owner's part |
|---|---|---|---|
| 1 | Sceptic passes S1 to S5 | minutes each | start each card |
| 2 | Figure scripts and figures | light | look at the figures |
| 3 | Site article draft, local preview | none | design review, read the draft |
| 4 | Paper draft, then its sceptic pass | light | read the draft |
| 5 | Release steps | none | one yes per step |

Steps 1 and 2 can begin together. Rough length: about one to two weeks of sessions, depending on the owner's review time.

## 7. What would change this plan

- A sceptic pass fails a finding the paper relies on: the paper waits until the finding is fixed or withdrawn.
- The literature watch finds the H2 result already published in this form: the paper is reframed as a replication, and the owner decides.
- The owner asks for a new experiment: it gets its own plan and approval; it does not join this one.
