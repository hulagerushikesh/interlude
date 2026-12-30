# Interlude

A theory-and-simulation research project on diffusion models. It studies the window in training between the moment a model starts generating well and the moment it starts copying its training data: what the model has learned there, and why sample quality can dip and recover. Experiments are small and run on synthetic data where the ideal answers are known by formula. It is also the owner's study programme in the mathematics of diffusion models. One person, a laptop, a $0 budget.

## Read before working

1. `docs/PROJECT_SPEC.md` is the source of truth for what is being done and why.
2. `docs/TRACKS.md` defines the research track (including study sessions), the build track and the sceptic pass.
3. `docs/PROGRESS.md` says what is done and what is next. Read it at the start of every session and update it at the end.
4. `docs/DECISIONS.md` holds dated decisions. Add an entry whenever you choose between real alternatives.
5. `docs/DESIGN.md` must be read before touching anything in `web/`.

If a request conflicts with the spec, say so and ask. Do not quietly follow either one.

## Which role you are in

Every session works in exactly one role: research, study (a kind of research session), build or sceptic. The owner names it in the first message. If they do not, ask before doing anything. State your role in your first reply and stay inside the ownership rules in `docs/TRACKS.md`. When you need something from the other track, write a request in `docs/REQUESTS.md` and stop.

## Who you are working with

The owner is new to Python, machine learning and this mathematics, and is learning through the project. Define every symbol and term the first time you use it. Prefer plain words, then the equation. Keep code simple and readable over clever. In study sessions follow the teaching rules in `docs/TRACKS.md`: the owner does the derivations; you give hints and check.

## How to report when a task is finished

Short progress notes while working are fine. The final message of a task has exactly this shape and nothing after it:

1. **Outcome.** One or two sentences saying what was completed. Include the commit hash if you committed.
2. **Result:** one to three sentences with the finding or the new state, the one number that matters, and its limits.
3. **Checks.** One sentence: tests, lint and types passed, or exactly what failed.
4. **Next:** one sentence with the single most useful next step.
5. **Needs you:** include only if something is blocked on the owner. One item, stated as a question or one command.
6. **Files changed:** a plain list, one file per line as `path  +added -removed`. Show at most six, then "and N more".

Example:

```
Added the three reference scores for Gaussian mixtures, committed as 3fa91c2.

**Result:** The true, copying and smoothed scores now agree with automatic
differentiation of the log density to within 1e-6 on 2,000 random points in
2 and 8 dimensions. Only isotropic noise schedules are covered so far.

Tests, lint and type checks all pass (38 tests).

**Next:** add the probability-flow sampler and check it against reproduction R1.

**Files changed**
src/interlude/exact/scores.py    +164 -0
tests/test_exact_scores.py       +121 -0
docs/PROGRESS.md                 +3 -1
```

Rules for the report:
- Under about 120 words before the file list.
- No headings, no nested bullets, no tables, no emoji. Bold only the labels shown above.
- Do not replay commands or their output, list the steps you took, or restate the plan. The owner can open the diff.
- Everyday words. Numbers carry units.
- If the task failed or is only partly done, the first sentence says so.
- If the owner should learn a concept to follow the change, add one line starting "Worth reading:" before the file list. One line only.

Study sessions are conversations and do not use this format until the end, where the report says what was covered, what the owner can now do, and what to practise.

## Running commands

- Run commands yourself. Do not hand the owner a command to paste and then wait for "done"; that splits one task into several turns.
- When something needs approval under the hard rules (a long run, publishing, deleting results), ask one yes-or-no question that states in plain words exactly what will happen and how long it will take. On a yes, do it yourself and verify the result.
- Gather everything that needs approval into one question. Do not ask several times in one task.
- Only when a step truly cannot be run from here (an interactive login, a browser consent screen), finish everything else first and put that single step under "Needs you" in the final report.
- Do not chain destructive commands into one long line. Run them one at a time and check each result.

## Hard rules

Money and compute
- The budget is $0. Never do anything that costs money: no paid API, no paid plan, no billable cloud resource. If a step seems to need one, stop and ask.
- Every experiment prints a run-time estimate before it starts. Never start a run expected to take more than 2 hours without the owner's approval.
- Start with the smallest setting that could show the effect. Sweeps must be resumable.
- Look after the laptop (8 GB of memory, no fan). Run one heavy job at a time, never two side by side. Ask the owner before any job expected to keep the processor busy for more than 30 minutes, and say that the laptop will get warm and slow while it runs. Keep a job's memory well under 4 GB; if a size would need more, stop and ask. Never leave a job or a server running when the session ends.
- Never publish or deploy anything without asking first.

Integrity of results
- Never invent, estimate or hand-edit a result. Every number and figure in a note, the paper or the site is produced by a script in `scripts/` from stored results and appears in `docs/research/FINDINGS.md`.
- Report every seed. Never drop, re-run or replace a seed because its result is inconvenient. A failed run is recorded as failed.
- Label every run exploratory or confirmation. Never present an exploratory result as confirmed. Never change a prediction after its confirmation runs have started.
- Never overwrite results or checkpoints. A changed config is a new run.
- Report results that are null or unfavourable.

Mathematics
- Label every mathematical statement as derived here, checked numerically, or cited with source and equation number.
- Never call a statement proven unless the full argument is written down and has passed a sceptic pass.
- Every exact formula in `src/interlude/exact/` has a test against automatic differentiation or another independent calculation. Never use a formula in an experiment before its test passes.
- If a derivation and a numerical check disagree, stop and report both. Do not adjust either to match.

Sources
- Never describe a paper from memory. Read the source, or say you could not.
- Quote equation numbers and section numbers when relying on a paper's result.

Scope
- Do only what the current phase in `docs/PROGRESS.md` calls for. Suggest later work; do not start it.
- Do not add a dependency or a framework that is not in the spec's stack without asking.
- Real image datasets and large models are out of scope until after Gate G2.

## How to work

- For anything larger than a small fix, write a short plan first and wait for approval.
- Work in small steps that each leave the tests passing. One concern per commit, with a message that says why.
- Write the test alongside the code, and first for formulas and metrics.
- Before saying a task is done: run the tests, the linter and the type checker, and give the outcome in one sentence in the report.
- When something is uncertain, or a paper says something different from the spec, stop and ask.
- Do not commit or push unless asked.

## Commands

```
uv sync                         # install
uv run pytest                   # tests
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run interlude --help         # CLI
uv run interlude plan configs/fake.yaml --seed 0   # what would run and for how long; starts nothing
uv run interlude run  configs/fake.yaml --seed 0   # run it; resumes if interrupted; --seed is required
uv run interlude time-training  # training steps per second on this machine; saves nothing
uv run interlude time-training --sizes 4096 --sustain-minutes 20   # does the laptop slow as it warms?
uv run interlude time-families  # seconds per call of each H1 reference score, about 10 seconds; saves nothing
uv run python scripts/r1_exact_scores.py run configs/r1.yaml     # reproduction R1, about 11 seconds
uv run python scripts/r1_exact_scores.py table configs/r1.yaml   # the numbers behind finding F-001
uv run pre-commit install       # once per clone: lint, format and type checks before each commit
uv run python scripts/fig_h2_svg.py   # the site's SVG figures 1 to 3 into results/figures/, about a minute; copy them to web/public/figures/
npm --prefix web ci             # site: install (needs Node 22.23.4 or newer)
npm --prefix web run dev        # site: local preview
npm --prefix web run check      # site: types, build, then checks on the built pages
```

On this laptop the default Node is too old for the site. Put the Homebrew one first: `PATH=/opt/homebrew/opt/node@26/bin:$PATH npm --prefix web run check`.

Fake runs write under `results/fake/`, apart from real results.

Update this section when commands change.

## Code style

- Python 3.12, type hints everywhere, Pydantic models for configs and result rows.
- Small pure functions for anything mathematical, each with a docstring that states the formula it implements and where it comes from.
- Variable names follow the notation in the spec (a_t, s_t, h). Do not invent a second notation.
- All randomness flows from one seed in the config. No unseeded random calls.
- Fail loudly: no bare `except`, no silent fallbacks.
- Comments explain why, not what.
