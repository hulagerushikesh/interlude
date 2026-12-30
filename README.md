# Interlude

A diffusion model, trained for a while, makes good new samples. Trained for much longer, it starts handing back its own training data. Interlude studies the stretch of training in between: what the model has learned there, and why sample quality can get worse and then better again inside it.

The work is theory tested by small experiments on synthetic data, where the ideal answer, the copying answer and smoothed versions in between are all given by formulas. It runs on one laptop.

## Status

Experiments done; writing up (Phase 4). Every result below has passed an independent re-check; all numbers are in [docs/research/FINDINGS.md](docs/research/FINDINGS.md).

- **Main result (H2).** On two Gaussian blobs in 16 to 32 dimensions, with predictions fixed before the runs and five fresh seeds per setting, sample quality gets worse and then recovers in 5 of 5 seeds at d = 16 and d = 24 and 4 of 5 at d = 32, and ends within each run's own tolerance of the level of the training set itself, well above the level of perfect samples, as copying takes over. At twice the network width the dip was caught in 3 of 5 seeds on the original checkpoints (a failed test, reported) and 4 of 5 on denser ones, at the threshold.
- **Two nulls.** A smoothed copy of the training set does not describe the network in the window (H1), and the order in which noise levels start copying could not be read on fresh points (H3).
- **Reproductions.** The exact copying score returns training points (R1), and copying starts later in proportion to the training-set size while good samples barely wait for it (the two timescales of Bonnaire et al., arXiv 2505.17638).
- **Limits.** One data family, one quality measure, small networks, one optimiser (SGD). No good-sample phase is seen before the dip on the checkpoint grid, and the rise and the fall may be one copying process.

The paper draft is in [paper/](paper/) (build with `tectonic main.tex`); a plain-English note is in `web/src/content/notes/`. Neither is published yet.

The plan and its reasoning are in [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md). Where things stand is in [docs/PROGRESS.md](docs/PROGRESS.md). The reading behind the project is in [docs/research/RELATED_WORK.md](docs/research/RELATED_WORK.md).

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs the right Python and the project's packages.

```bash
uv sync
```

## Run the tests

```bash
uv run pytest
```

The other checks:

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

## Try the pipeline

`plan` prints what would run and how long it should take, and starts nothing. `run` runs it. Every run needs a seed: one config file plus one seed fully determines a run.

```bash
uv run interlude plan configs/fake.yaml --seed 0
uv run interlude run configs/fake.yaml --seed 0
```

This is a fake run. Nothing is trained, and its output goes to `results/fake/`, apart from where real results will go. Running the same command again does nothing, because a finished run is never repeated or overwritten. A run that was interrupted picks up where it stopped.

## Measure training speed

This trains a throwaway network for a few seconds at several training-set sizes and prints steps per second. It saves nothing. Use it to size an experiment before starting it.

```bash
uv run interlude time-training
```

## The website

The site needs Node 22.23.4 or newer (`web/.nvmrc` names the version used).

```bash
npm --prefix web ci
npm --prefix web run dev
npm --prefix web run check
```

`check` runs the type check, builds the site, and then tests the built pages: text contrast in both themes, no JavaScript, the font budget, internal links, wording and heading order.

## Layout

```
configs/            one YAML file per experiment
docs/               the spec, progress, decisions, and research notes
src/interlude/
  data/             Gaussian mixtures and training-set draws
  process/          the noise schedule
  exact/            the true, copying and smoothed scores, by formula
  sample/           the sampler: follows a score from noise back to data
  measure/          the copy test
  models/           the small network
  train/            the training step and the speed measurement
  store/            results tables, written as Parquet files
  config.py         config format
  fake.py           the fake experiment
  cli.py            the command line
tests/
web/                the website (Astro; pages in src/pages, notes in src/content/notes)
```

## Notation

A noised point is written x_t = a_t x_0 + s_t ε: x_0 is a clean data point, ε is standard Gaussian noise, a_t is how much of the data is left at time t and s_t is how much noise has been added. The smoothing width is h. The code uses the same names.

## Licence

The code is under the MIT licence (`LICENSE`). The writing and figures (`docs/`, `paper/`, the site's notes and figures) are under CC BY 4.0 (`LICENSE-TEXT.md`): reuse them freely, with credit.
