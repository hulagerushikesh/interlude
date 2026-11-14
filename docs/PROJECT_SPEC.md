# Interlude: project specification

Working name, for the interval between a diffusion model learning to generate and starting to copy. Not checked for trademark or domain availability; rename freely.

Version 0.1, 13 November 2026. This replaces the Proofmark and Pennyweight specs, which were dropped. This file is the source of truth. When it and any other instruction disagree, this file wins until it is edited.

---

## 1. One-paragraph summary

Diffusion models learn to generate well early in training and only later start copying their training data. Interlude studies the window in between: what has the model learned there, and why can sample quality dip and recover inside it? The work is theory tested by small experiments on synthetic data where the ideal answer, the copying answer and every smoothed version in between can be computed by formula. It is also a study programme: the owner learns the mathematics of diffusion models by re-deriving and reproducing known results, publishes each as a note, and then attacks the open question. Outputs are a public research site of notes, an open code repository and one paper.

Constraints: one person, about 4 hours a day, a laptop, optional free GPU notebooks, a budget of $0.

---

## 2. Background

### 2.1 What the reading showed (13 Nov 2026)

"Read" means the page was fetched and summarised; several pages were cut off before their final sections. Everything here is re-read in full in Phase 0.

| Paper | What it says | Status |
|---|---|---|
| Marion and Wu, "Understanding diffusion models requires rethinking (again) generalization" (arXiv 2605.06077, May 2026) | Position paper. Treats "why do large models not memorise" as largely resolved by early stopping and a memorisation time that grows linearly with dataset size. Names the pre-memorisation phase, and how novelty and fidelity emerge together, as the main open direction. Reports that sample-quality measures (sliced Wasserstein, FID) over training time on CIFAR-10 improve, worsen and improve again, against both train and test references; the mechanism is unexplained, one hypothesis (noise levels learned at different speeds) showed no pattern, and the effect was not seen on ImageNet. Calls for measures that separate novelty from fidelity and for a theory of intermediate training iterates. | Read, main sections |
| Bonnaire et al., "Why Diffusion Models Don't Memorize" (arXiv 2505.17638) | Two training timescales: a generalisation time that does not depend on dataset size n, and a memorisation time that grows linearly with n. Theory in a random-features model at a fixed diffusion time. Synthetic experiments: two-component Gaussian mixture in 8 dimensions, residual MLPs of about 10^5 parameters, one RTX 2080 Ti, up to about 10 hours for n = 4096. Open: other optimisers, conditioning, richer data, flow matching. | Read, most of paper |
| Kaiser and Kollmann, "Diffusion Models Memorize in Training and Generalize in Inference" (arXiv 2603.13419) | The denoiser fits training points better than held-out points, more so with training, peaking at intermediate noise levels; sampling paths mostly avoid the regions where that matters. Includes a 2D toy model on a circle. | Read, first part |
| Kamb and Ganguli, "An analytic theory of creativity in convolutional diffusion models" (arXiv 2412.20292) | For convolutional networks, locality and translation equivariance turn the copying solution into one that assembles new images from local patches; predicts trained outputs closely for small convolutional models, less well with attention. | Read, first part |
| Handke et al., "The Entropic Signature of Class Speciation in Diffusion Models" (arXiv 2602.09651) | The time during generation when a sample commits to a class shows up as a peak in entropy production; for the variance-preserving process on Gaussian mixtures it sits near half the log of the dimension, matching earlier theory by Biroli et al. | Read, most of paper |
| Urfin, Bonnaire, Biroli and Mezard, "Double Descent and Malign Overfitting in Diffusion Models" (arXiv 2609.26392, Sept 2026) | Explains a double descent in test loss as model size grows, in a random-features model. It is about model size, not training time. | Abstract page only |
| Score-smoothing papers (arXiv 2502.19499, 2505.22841; a CVPR 2026 paper) and Favero et al. (arXiv 2505.16959) | By title, study smoothed versions of the copying solution and early stopping. | **Not read** |
| Biroli et al., "Dynamical regimes of diffusion models"; Li and Chen, "Critical windows" (arXiv 2403.01633); Ambrogioni, statistical thermodynamics of diffusion (arXiv 2310.17467) | Phase transitions during generation. | **Not read** in this scan |

### 2.2 The gap

A hypothesis until Gate G0 confirms it:

1. Nobody in the scan describes what the learned score *is* at each moment inside the window, in a form that can be checked against exact formulas, and how that description moves with training time and dataset size.
2. The dip and recovery of sample quality over training time is reported as unexplained.
3. Which noise levels cross from "population-like" to "sample-specific" first, and how that order relates to the known transition times during generation, has not been laid out in one solvable setting.

This is a small-scale theory and simulation contribution. It will not change how industrial models are built. A good outcome is a clear, checkable result that the people working on this question read and cite, and an owner who understands these models from first principles.

### 2.3 What would kill or narrow it

- The score-smoothing papers or newer work already give the time-resolved description in item 1. Then narrow to items 2 and 3.
- The dip cannot be produced in any small setting after four weeks of trying. Drop hypothesis H2 and say so.
- No hypothesis shows a clear signal by Gate G2. Publish the reproductions as a tutorial series and choose a new question from what was learned.

---

## 3. Research question and hypotheses

> Note, 14 November 2026: at Gate G0 the owner accepted narrowed wordings of H1, H2 and H3 (decision D-005 in `docs/DECISIONS.md`). The versions in force are in `docs/research/HYPOTHESES.md`. The text below is the original and is kept for the record.

**Question.** Between the moment a diffusion model starts generating well and the moment it starts copying, what has it learned, and why can quality dip and recover in that window?

**H1. Training time acts as a smoothing knob.**
In the window, the learned score is close to the score of the training set blurred by a Gaussian of some width h. That width shrinks as training goes on, and curves for different dataset sizes n fall onto one curve when plotted against training time divided by n.
- Test: at each checkpoint and noise level, fit the width h that best matches the network's score; measure how much of the network's deviation from the true score that one number explains.
- Stop condition: if the best-fit smoothed score explains less of the network's behaviour than simply interpolating between the true and the copying score, in most settings, H1 is not supported.

**H2. The quality dip exists in a solvable setting and has an identifiable cause.**
- Test: track distance between generated samples and the true distribution over training time, across at least 5 seeds, for several n and model sizes. If a dip appears, remove candidate causes one at a time (noise-level weighting, optimiser, model size, sampler).
- Stop condition: four weeks of search without a dip that survives across seeds. Report the null with the settings tried.

**H3. Noise levels do not start copying at the same time.**
Intermediate noise levels cross first, and the order is predictable from quantities computable for the data.
- Test: per noise level, the training time at which the network's score becomes closer to the copying score than to the true score. Compare with the analytically known transition times during generation.
- Stop condition: if crossing times show no consistent order across seeds and n, report no detected structure.

Each hypothesis lives in `docs/research/HYPOTHESES.md` with its status.

---

## 4. Method

### 4.1 Data

Synthetic, so that everything can be computed exactly.

- **Gaussian mixtures** in dimension d in {2, 8, 32}, with 2 to 8 components.
- **Low-dimensional shapes in higher-dimensional space**: a circle, a sphere, a curled sheet, embedded in d dimensions.
- Training sets of size n in {64, 128, 256, 512, 1024, 2048, 4096}, drawn once per seed and stored.
- Optional, only if free GPU time allows and after Gate G2: a small image subset, to check that a finding is not special to synthetic data.

### 4.2 Three reference scores, all by formula

Write the noising process as x_t = a_t x_0 + s_t ε, with ε standard Gaussian.

- **True score.** For a Gaussian mixture with components N(μ_k, Σ_k), the noised distribution is a mixture of N(a_t μ_k, a_t² Σ_k + s_t² I), and its score is known in closed form.
- **Copying score.** The training set treated as the whole distribution: a mixture of N(a_t x_i, s_t² I) over training points x_i. A model that learns this exactly reproduces training points.
- **Smoothed score with width h.** The training set blurred by N(0, h² I) before noising: a mixture of N(a_t x_i, (a_t² h² + s_t²) I). Width 0 is the copying score; large width loses the data's structure.

Every formula is implemented once in `src/interlude/exact/` and tested against automatic differentiation of the log density.

### 4.3 Models and training

- Small residual MLPs that take the noisy point and the noise level, from about 10^4 to 10^6 parameters.
- Trained by denoising score matching. Both SGD with momentum and Adam.
- Checkpoints saved at logarithmically spaced training steps, from early training to well past the onset of copying.
- At least 5 seeds for every setting that supports a claim.

### 4.4 Measurements at every checkpoint

Per noise level:
- Error of the network's score against the true score, and against the copying score, averaged over points drawn from the noised true distribution.
- Best-fit smoothing width h, and the error that remains after the fit.

On generated samples (probability-flow ODE sampler, fixed settings):
- Share of samples that are copies, by the nearest-neighbour ratio criterion used in the timescales paper (confirm the exact definition in Phase 0).
- Distance to the true distribution: sliced Wasserstein distance against fresh draws, and for mixtures an estimate of the KL divergence.
- Novelty and fidelity reported separately: how far samples are from the training set, and how far from the true distribution.

Derived: the generalisation time and the memorisation time for each setting.

### 4.5 Exploration and confirmation

- Settings used while looking for an effect are **exploratory** and labelled so.
- Before a finding is claimed, write its prediction and analysis in `docs/research/ANALYSIS_PLAN.md`, then run **confirmation** settings that were not used in exploration: new seeds and at least one new value of n and d.
- All seeds are reported. No seed is dropped for giving an inconvenient result.

### 4.6 Rules that protect the result

- No number or figure appears in a note, the paper or the site unless a script regenerates it from stored results.
- A mathematical statement is labelled as one of: derived here (with the derivation written out), checked numerically (with the script), or cited (with the source and equation number). Nothing is called proven without a written proof that has passed a sceptic pass.
- Null and unfavourable results are reported.
- Every reproduction states what was matched and what was not.

---

## 5. The study programme

The owner is learning the mathematics as the project goes. Each unit has four parts: read, derive by hand, code, write a note. The owner does the derivations; Claude gives hints and checks, as set out in `docs/TRACKS.md`.

### Phase 1 units (foundations)

| Unit | Topic | Code | Note |
|---|---|---|---|
| U1 | Probability refresher: densities, expectation, Gaussians in d dimensions, mixtures, conditional distributions | Sample and plot mixtures | What a Gaussian mixture is and why it is a useful test bed |
| U2 | The noising process: adding noise step by step, the continuous-time limit, the distribution at time t | Noise a 2D dataset and watch it dissolve | How data turns into noise |
| U3 | The score, Tweedie's formula, and why training a denoiser learns the score | Fit a denoiser to a 1D mixture | What a diffusion model is trained to do |
| U4 | Exact scores for a mixture and for a finite training set | The three reference scores, with tests | The copying solution, and why it is the exact minimiser |
| U5 | Running the process backwards: the reverse process, the probability-flow ODE, simple samplers | A complete 2D diffusion model from scratch | Generating samples, start to finish |

### Phase 2 reproductions

| Id | Result to reproduce | Source |
|---|---|---|
| R1 | Sampling with the exact copying score returns training points; with the true score it returns new points | Standard; see Kamb and Ganguli's ideal score machine |
| R2 | Two training timescales on a Gaussian mixture: generalisation time independent of n, memorisation time growing roughly linearly with n | Bonnaire et al. |
| R3 | The time during generation when a sample commits to one of two classes, and how it moves with dimension | Biroli et al.; Handke et al. |

---

## 6. Roadmap and gates

Weeks are effort at about 4 hours a day, not calendar promises.

### Phase 0, week 1: reading and scaffold
- Research: read every paper in section 2.1 in full, the unread ones first. Search again. Write `docs/research/RELATED_WORK.md`.
- Build: repository scaffold, the exact-score module with tests, a results store, a fake experiment that runs end to end in seconds.
- **Gate G0:** is each of the three gaps in section 2.2 still open, partly open or closed? Narrow the hypotheses accordingly.

### Phase 1, weeks 1 to 5: foundations
- Units U1 to U5. One note published per unit.

### Phase 2, weeks 6 to 11: reproductions
- R1, R2, R3. One note per reproduction.
- **Gate G1:** R2 reproduces in kind: the memorisation time clearly grows with n while the generalisation time does not. If it does not within three weeks, the harness is wrong somewhere; fix it before anything else.

### Phase 3, weeks 12 to 20: the question
- H1, H2 and H3 on the settings in section 4.
- **Gate G2, week 16:** at least one hypothesis shows a clear signal across seeds. If none does, publish the reproductions as a series and choose a new question.

### Phase 4, weeks 21 to 24: confirmation and writing
- Analysis plan committed; confirmation runs; sceptic pass on every finding.
- Paper draft, preprint, site updated, code released.

---

## 7. Compute and budget

- Budget: $0. Nothing is bought.
- Default hardware: the owner's laptop CPU. Optional: free GPU notebooks, within their limits.
- Every experiment prints an estimate of its run time before it starts. Any single run expected to take more than 2 hours needs the owner's approval. Sweeps are resumable.
- Start small: d = 2 and n up to 512 before anything larger.
- Phase 0 measures how long one training run takes on the laptop and sets the sizes in `configs/` to fit.

---

## 8. Outputs

1. **Research site.** Notes for each unit and reproduction, the findings, a reading log, and the three earlier analyses as dated notes (cost routing, provenance, product fidelity: why each was set aside).
2. **Code.** The exact-score library, the training and measurement harness, and a script for every figure.
3. **One paper.** A preprint first; check whether the preprint server requires an endorsement for first-time authors. Venue chosen after the results are known.

---

## 9. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12, managed with uv | Standard for this work |
| Numerics | NumPy, SciPy, PyTorch on CPU | Small models; automatic differentiation for checks |
| Configs | YAML files, one per experiment, with Pydantic validation | Every run is reproducible from its config and seed |
| Results | Parquet files queried with DuckDB; checkpoints on disk | No server; easy to re-analyse |
| Plots | Matplotlib, one script per figure | Figures regenerate from data |
| Tests | pytest, hypothesis | Exact formulas and metrics must be right |
| Quality | ruff, pyright, pre-commit, GitHub Actions | Keeps agent output consistent |
| Notebooks | Allowed in `notebooks/` for looking around only | Numbers in notes come from scripts, never notebooks |
| Site | Astro with MDX, KaTeX for mathematics, hand-written CSS, free static hosting | Static; see DESIGN.md |
| Paper | LaTeX in `paper/` | |

---

## 10. Repository layout

```
interlude/
  CLAUDE.md
  README.md
  pyproject.toml
  configs/                  # one YAML per experiment
  docs/
    PROJECT_SPEC.md
    TRACKS.md
    DESIGN.md
    DECISIONS.md
    PROGRESS.md
    REQUESTS.md
    research/
      RELATED_WORK.md
      HYPOTHESES.md
      ANALYSIS_PLAN.md
      FINDINGS.md
      LITERATURE_WATCH.md
    study/                  # one folder per unit: reading, derivations, exercises
  src/interlude/
    data/                   # mixtures, shapes, training-set draws
    process/                # noising schedules, marginals
    exact/                  # true, copying and smoothed scores
    models/                 # small MLPs
    train/                  # training loop, checkpointing
    sample/                 # ODE sampler
    measure/                # score errors, width fit, copy share, distances
    store/                  # results tables
    cli.py
  scripts/                  # one script per figure and table
  notebooks/                # exploration only
  tests/
  web/                      # Astro site
  paper/
  results/                  # git-ignored; manifests committed
```

---

## 11. Results tables

- `runs`: run_id, config_hash, seed, data_kind, d, n, model_params, optimiser, kind (exploratory or confirmation), started_at, git_commit
- `checkpoints`: run_id, step, path
- `score_errors`: run_id, step, noise_level, err_true, err_copy, best_width, err_after_fit
- `sample_metrics`: run_id, step, copy_share, sliced_wasserstein, kl_estimate, dist_to_train, dist_to_true
- `timescales`: run_id, generalisation_step, memorisation_step, method

---

## 12. Risks

| Risk | Response |
|---|---|
| The question is answered by someone else first | Weekly literature watch; publish notes as they are finished; be ready to narrow |
| The gap is already closed | Gate G0 |
| Results are special to tiny synthetic settings | Say so; vary d, n and data kind; optional small-image check after G2 |
| Laptop runs are too slow | Start at d = 2; measure first; resumable sweeps; free GPU notebooks |
| A bug in an exact formula silently corrupts everything | Tests against automatic differentiation; R1 as an end-to-end check |
| Seeing patterns in noise | At least 5 seeds; exploration separated from confirmation; all seeds reported |
| The mathematics takes longer than planned | The units are the plan; publishing notes is progress even if Phase 3 slips |
| Claude does the thinking and the owner does not learn | Study-session rules in TRACKS.md |

---

## 13. Sources

- https://arxiv.org/abs/2605.06077
- https://arxiv.org/abs/2505.17638
- https://arxiv.org/abs/2603.13419
- https://arxiv.org/abs/2412.20292
- https://arxiv.org/abs/2602.09651
- https://arxiv.org/abs/2609.26392
- https://arxiv.org/abs/2502.19499 (not read)
- https://arxiv.org/abs/2505.22841 (not read)
- https://arxiv.org/abs/2505.16959 (not read)
- https://arxiv.org/abs/2403.01633 (not read)
- https://arxiv.org/abs/2310.17467 (not read)
