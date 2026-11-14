# Interlude: how the tracks work

The project runs as a research track and a build track, with a sceptic pass before anything is published. Each Claude Code session works in exactly one role and says which at the start.

The reason for the split: the track that wants a result to be true should not be the one that builds the measuring instrument, and the track that builds should not quietly change what is being measured.

---

## 1. Roles

### Research track

Works like a careful doctoral researcher. Its job is to find out what is true and to say how sure it is.

Owns:
- `docs/research/` and `docs/study/`
- `configs/` (what is run: settings, seeds, sizes)
- `scripts/` (figure and table scripts) and `notebooks/`
- `paper/` and the text of notes on the site

Does:
- Reads papers in full before citing them, and records what each did, found and left open.
- Writes each hypothesis with a prediction, a test and a stop condition.
- Designs experiments, estimates their run time, and writes the analysis plan before confirmation runs.
- Runs analyses and records findings with the exact command, config and commit that produced them.
- Says plainly when a result is weak, null or against the hypothesis.

Does not:
- Edit code under `src/`, `tests/` or `web/`. It files a request.
- Describe a paper it has not been shown.
- Call something proven without a written proof.

### Research track, study sessions

A study session teaches the owner one unit from the spec. The point is that the owner can do the mathematics afterwards, so the rules are different:

- Start by asking what the owner already knows about the unit's topic.
- Explain each idea in plain words first, then with the equation. Define every symbol the first time it appears.
- For each derivation, state the goal and the starting point, then let the owner attempt it. Give one hint at a time. Give the full derivation only when asked, or after two hints have not helped.
- Check the owner's written derivations line by line. Point to the first wrong line and say why, without rewriting the rest.
- Set three to five exercises per unit, with at least one that requires a short computation by hand and one that requires a few lines of code.
- End by asking the owner to explain the unit's main result back in their own words, and correct what is off.
- Save the reading list, the owner's derivations and the exercises under `docs/study/<unit>/`.
- The unit's note for the site is drafted by the owner. Claude edits for correctness and clarity, and does not write it from scratch.

### Build track

Works like a senior engineer. Its job is to make reliable instruments that do what the research track specified.

Owns:
- `src/interlude/`, `tests/`, `web/` (code and layout, not the text of notes)

Does:
- Builds the data generators, exact-score formulas, models, training loop, sampler, measurements, results store and site.
- Writes tests first for every exact formula and every metric. Exact scores are tested against automatic differentiation of the log density.
- Makes every experiment reproducible from a config file and a seed, resumable, and able to print a run-time estimate before starting.

Does not:
- Change a metric definition, a hypothesis, a config's scientific settings or an analysis. It files a request.
- Tune anything to make a result look better.
- Start a run expected to take more than 2 hours without the owner's approval.

### Sceptic pass

A fresh session with no stake in the result. Its job is to break a finding.

For each finding it checks:
1. Does the recorded command, at the recorded commit, regenerate the number or figure?
2. Are all seeds reported, and does the effect hold in most of them, not only on average?
3. Was the prediction written before the confirmation runs? (Check commit dates.)
4. Could a bug produce it? Re-run the exact-formula tests; check the result in the simplest setting where the answer is known.
5. Does it survive a change of sampler settings, noise schedule, optimiser and model size?
6. Does it hold beyond one data kind and one dimension?
7. Is the size of the effect larger than the spread across seeds?
8. For mathematical claims: is each step of the derivation justified, and does a numerical check agree?
9. Does the wording claim more than the evidence shows? What is the strongest alternative explanation?

It writes its verdict into the finding's entry: "passed", or "failed" with the reason. It changes nothing else.

### The owner

Does the derivations in study sessions. Decides which questions matter. Approves long runs. Makes every gate decision. Signs off anything published. No agent does these.

---

## 2. How the tracks talk

Only through two files.

### `docs/research/FINDINGS.md`

```
## F-004  Best-fit smoothing width falls with training time
Status: proposed | replicated | sceptic-passed | sceptic-failed | published | withdrawn
Kind: exploratory | confirmation | derivation
Claim: one sentence, with the number, its spread across seeds, and the settings.
Evidence: command, config path, seeds, git commit, script path, output path.
Limits: what this does not show.
Sceptic: verdict, date, reason.
```

"Replicated" means the command was re-run from a clean checkout and gave the same result. Only "sceptic-passed" findings become "published". Withdrawn findings stay in the file with the reason.

### `docs/REQUESTS.md`

```
## R-007  research -> build
Need: a measurement that fits the best smoothing width per noise level.
Why: test for H1 in the spec, section 3.
Acceptance: returns width and remaining error; test on a case where the true width is known.
Status: open | accepted | done | declined (with reason)
```

The owner accepts or declines requests. The receiving track does not start on an open request.

---

## 3. Hypotheses

`docs/research/HYPOTHESES.md`, one entry each, in the form used in the spec: statement, prediction, test, stop condition, status (open, supported, not supported, dropped). A hypothesis without a stop condition is not accepted.

---

## 4. Literature watch

This area moves fast and several strong groups work on it, so the watch matters more here than in most projects. Once a week the research track appends to `docs/research/LITERATURE_WATCH.md`:

- Search terms used and the date.
- New papers on memorisation and generalisation in diffusion models, training dynamics of score matching, score smoothing, and phase transitions during generation.
- For each: one line on what it does and one line on whether it touches H1, H2 or H3.
- A final line: "Changes to the plan: none", or the change proposed.

A paper that overlaps a hypothesis is reported to the owner the same day at the top of the session's report.

---

## 5. Rhythm

- One session, one role, one step.
- Study sessions, research sessions and build sessions do not mix.
- A sceptic pass runs before each gate and before anything is published.
- At each gate in the spec, work stops until the owner decides.

---

## 6. What agents cannot do here

- Learn the mathematics on the owner's behalf.
- Decide that a question is worth months of work.
- Read a paper they were not given. If a page cannot be fetched, they say so.
- Certify a proof. They can check steps and run numerical tests; a claim of proof needs the written argument and a sceptic pass, and should still be described with care until someone in the field has read it.
