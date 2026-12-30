# Related work

Written 13 November 2026 by the research track, session 1 (Phase 0 reading). Updated 14 November 2026 after a second reading pass: the four unfinished spec papers were read to the end of their main text, the theorems of the lazy-regime paper were read, and eleven follow-up papers were opened (part D2 and the additions marked "14 Nov").

Every entry below was written from the paper's own text, fetched from arXiv as a PDF on 13 or 14 November 2026. Nothing here is from memory. Each entry says how much of the paper was read. "Main text" means everything before the reference list; appendices are named when they were read. Where only the abstract and introduction were read, the entry says so and should not be relied on beyond that.

All pages requested were fetched successfully. Two things could not be confirmed from a primary page: see "Not confirmed" at the end.

## Words used in this file

- **Score.** For a probability density p(x), the score is the gradient of log p(x): an arrow at each point x that points towards higher probability. A diffusion model is a network trained to output this arrow for noisy data.
- **Noise level.** How much Gaussian noise has been added to a data point. Papers write it as a time t or as a standard deviation σ (sigma). Small means nearly clean data; large means nearly pure noise.
- **True score** (also "population score"). The score of the noised true data distribution. Unknown for real images, known by formula for our synthetic data.
- **Copying score** (papers say "empirical score"). The score of the noised training set, treating the n training points as the whole distribution. It is the exact minimiser of the training loss. A model that learns it exactly reproduces training points.
- **n** is the number of training points, **d** the dimension of one data point, **p** the number of network parameters, **τ** (tau) the number of training steps.
- **τ_gen** is the training time at which samples first become good. **τ_mem** is the training time at which copying starts. The window Interlude studies is between them.
- **VP** and **VE** are two standard ways of adding noise. VP ("variance preserving") shrinks the data while adding noise: x_t = a_t x_0 + s_t ε with a_t² + s_t² = 1. VE ("variance exploding") adds noise without shrinking: a_t = 1. Here ε (epsilon) is a standard Gaussian vector.
- **FID** and **sliced Wasserstein distance** are two measures of how far a set of generated samples is from a reference set. Lower is better.

## Reading status at a glance

| Paper | arXiv | Read depth |
|---|---|---|
| Chen, score smoothing | 2502.19499 | Main text and appendix A |
| Gabriel et al., kernel-smoothed scores | 2505.22841 | Main text |
| Zhou, Zhang, Wright, smoothing the score (CVPR 2026) | 2601.19285 | Sections 1 to 3, appendix B.2.3 |
| Favero, Sclocchi, Wyart, early stopping | 2505.16959 | Main text and appendix E |
| Marion and Wu, position paper | 2605.06077 | Main text |
| Bonnaire et al., two timescales | 2505.17638 | Main text and appendix B; part of appendix A |
| Kaiser and Kollmann | 2603.13419 | Main text |
| Kamb and Ganguli | 2412.20292 | Main text |
| Biroli et al., dynamical regimes | 2402.18491 | Main text |
| Handke et al., entropic signature | 2602.09651 | Main text |
| Urfin et al., double descent | 2609.26392 | Main text; parts of appendices A and B |
| Li and Chen, critical windows | 2403.01633 | Main text |
| Ambrogioni, statistical thermodynamics | 2310.17467 | Main text |
| Latourelle-Vigeant et al., lazy regime (new) | 2608.23938 | Abstract, sections 1.2, 1.3, 3.2 to 3.4 (theorem statements and the authors' commentary) |
| Garnier-Brun et al., biased generalization (new) | 2603.03469 | Main text |
| Wang and Vastola, Gaussian score (new) | 2412.09726 | Abstract, contributions list, section 5 |
| Dodson et al., wild middle (new) | 2602.17846 | Sections 1 to 4.1 |
| Zhang et al., probability flow distance (new) | 2505.20123 | Abstract, section 4.2 |
| Bardone, Merger, Goldt (new) | 2603.12901 | Abstract and introduction only |
| Merger and Goldt (new) | 2505.24769 | Abstract only |
| Biroli and Mézard, kernel density estimators (new) | 2408.05807 | Abstract, sections 1 and 2 |
| Adaloglou et al., sliding windows (new) | 2411.10257 | The toy-model passages only |
| Scarvelis et al., closed-form diffusion (new) | 2310.12395 | Abstract, sections 1 to 3 |
| Farghly et al., log-domain smoothing (new) | 2510.02305 | Abstract only |
| Shen, Hsieh, He, manifold generalization (new) | 2603.23792 | Abstract and informal Theorem 1 |
| Wang and Pehlevan, spectral bias (new) | 2503.03206 | Abstract only |
| George, Veiga, Macris, random features (new) | 2502.00336 | Abstract only |
| Buchanan et al., edge of memorization (new) | 2508.17689 | Abstract only |
| Farghly et al., implicit regularisation (new) | 2507.03756 | Abstract only |
| Yamaguchi and Fukuda (new) | 2311.13090 | Abstract and introduction |
| Moment-matched score smoothing (new) | 2605.14276 | Abstract only |

"New" means the paper is not in spec section 2.1; it was found by following citations in the papers that are.

As of 14 November every paper in spec section 2.1 has been read to the end of its main text. "In full" is still not literally true: appendices holding proofs were not read for any paper, and are named in an entry only where they were.

---

## A. Score smoothing (decides H1)

### A1. Chen, "On the interpolation effect of score smoothing in diffusion models" (arXiv 2502.19499, v4 of 17 July 2026)

**Setting.** VE noise. The training set is n evenly spaced points on a line (n = 2 in the main text), possibly sitting inside a higher-dimensional space. No true distribution is assumed (stated in appendix A.1).

**Main result.** Chen defines a "smoothed" version of the copying score that is piecewise linear, with one parameter δ (delta) between 0 and 1 (eq. 9). It is the copying score averaged over a small window (appendix I.1). It is not a Gaussian blur of the training set.
- Proposition 1: with δ proportional to the square root of the noise variance, this smoothed score nearly minimises a roughness penalty (the integral of the absolute second derivative, eq. 10) among all functions that fit the copying score to a set accuracy. That penalty is what weight decay imposes on a two-layer ReLU network.
- Proposition 3 (eqs. 14, 15) gives the sampling path in closed form. Eqs. 17 and 18 give the final distribution: some mass on the training points and the rest spread between them. That is interpolation.
- Section 5, Propositions 4 and 5: in higher dimension the smoothing acts along the line through the data (the "tangent" direction) and leaves the perpendicular ("normal") directions alone, so samples still land on the line.
- A remark in section 5, "Contrast with inference-time early stopping", says that stopping the copying-score sampler early only gives training points plus Gaussian noise in all d directions, which is not real generalisation.

**Scale.** Two-layer ReLU networks. d = 1 with n = 2; d = 2 with n = 4; a circle in 2D; a 2D curved surface in up to 20 dimensions.

**Leaves open.** Section 7: randomly placed data, other architectures, and the link to the implicit bias of training are "only explored to a limited extent". There is no training-time axis anywhere. Smoothing strength is tied to the strength of weight decay, not to the number of steps.

**Bearing.**
- H1: does not close it. But it warns against the spec's choice of family. The spec's "smoothed score with width h" is exactly the object Chen's remark dismisses: it thickens the data in every direction. On the circle, sphere and sheet datasets in spec section 4.1, a trained network is shown here to smooth along the shape and not across it (section 6.2). An isotropic blur cannot do that.
- H2, H3: nothing direct.

### A2. Gabriel, Ged, Han Veiga, Schertzer, "Kernel-smoothed scores for denoising diffusion: a bias-variance study" (arXiv 2505.22841, v1 of 28 May 2025)

**Setting.** VE noise. Data on a k-dimensional surface inside d dimensions (theorems assume a flat subspace, Assumption 1).

**Main result.** They smooth the copying score itself by averaging it over nearby positions with a Gaussian of width h (section 3). This is again different from blurring the training set. Their smoothed score is the score of a density they call LED-KDE (Definition 1), which averages log-densities. On a flat subspace it smooths along the data and does not leak outside it (Proposition 1, eq. 7).
- Theorem 2: the copying denoiser is a noisy estimate of the true one, with noise that grows as the noise level falls.
- Theorem 3: bias and variance of the smoothed estimate. The width that minimises the error is of order (t/N)^(2/(k+4)), where t is the noise variance and N the number of training points.
- Theorem 4 (eqs. 12, 13): bounds on the KL divergence between true and generated distributions, with and without smoothing. Smoothing acts like a larger training set: effective size about N (h/t)^(k/2).

**Scale.** A two-point toy, Swiss roll, a 4-dimensional Gaussian with N = 100, and MNIST in an appendix that was not read.

**Leaves open.** Their own limitations: no neural network is analysed. That a network's output looks like a smoothed copying score is shown by one picture (Fig. 1) with no number attached. Best kernel, smoothing in time, and other noise processes are listed as open. No training-time axis.

**Bearing.**
- H1: does not close it. Gives a second candidate family (smooth the score, not the data) and a formula for the best width as a function of n, which a trained network's fitted width can be compared against.
- H2, H3: nothing direct.

### A3. Zhou, Zhang, Wright, "Smoothing the score function to enhance generalization in diffusion models" (arXiv 2601.19285, v3 of 10 September 2026; CVPR 2026 per the conference listing found by search)

This is very likely the unnamed "CVPR 2026 paper" in spec section 2.1. Earlier arXiv versions carried the title "Smoothing the score function for generalization in diffusion models: an optimization-based explanation framework".

**Setting.** VE noise, images, high dimension.

**Main result (sections 1 to 3).** The copying score is a weighted average of arrows pointing at each training point, with weights given by a softmax. In high dimension the weights are extremely sharp, so one training point dominates (Proposition 2, eq. 6). They argue a network learns softer weights, and propose two changes to training. One of them, "temperature smoothing", divides the softmax exponents by a temperature T. That is a third one-parameter smoothed family: tempered weights.

**Evidence that networks smooth.** Appendix B.2.3: cosine similarity between a trained network's score and the copying score near training images. On CIFAR-10 it is 0.74, 0.90 and 0.93 at noise levels 0.01, 0.05 and 0.10. On a small dataset that memorises it is 0.994. Measured at the end of training, one random seed (appendix B).

**Leaves open.** No training-time axis. The temperature is never fitted to a trained network. Images only.

**Bearing.** H1: does not close it. Adds a third candidate family. H2, H3: nothing.

---

## B. Training timescales and what happens in the window

### B1. Bonnaire, Urfin, Biroli, Mézard, "Why diffusion models don't memorize: the role of implicit dynamical regularization in training" (arXiv 2505.17638, v2 of 28 October 2025; NeurIPS 2025)

**Setting.** VP noise in continuous time (eq. 1), with Δ_t = 1 − e^(−2t) the noise variance at time t. Networks trained by denoising score matching (eqs. 3, 4).

**Main result.** Two training timescales. τ_gen does not depend on n. τ_mem grows in proportion to n. On CelebA faces the copy fraction rises at about τ/n ≈ 300 for every n (Fig. 2). Wider networks are faster at both: τ_gen ∝ 1/W and τ_mem ∝ n/W, with W the width (Fig. 3). The training and test losses separate at a time proportional to n, a little before copying shows up in samples.

**Copy criterion (the definition the spec asked to confirm).** Eq. 6: a generated sample is a copy if its distance to the nearest training point, divided by its distance to the second nearest, is below k = 1/3. Distances are ordinary Euclidean distances. They report that k = 1/2 and k = 1/4 give the same scaling.

**Theory.** A "random features" network (a two-layer network whose first layer is frozen, eq. 7) at one fixed noise level, with d, p and n all large. Training is then a linear problem and its speeds are the eigenvalues of one matrix. Theorem 3.1 gives the eigenvalue density (derived by the replica method, which the authors call heuristic). Theorem 3.2 (stated informally) shows two separated groups of eigenvalues: one gives τ_gen of order 1/Δ_t, the other gives τ_mem of order (n/d)/Δ_t. So in this model τ_mem depends on the noise level.

**The synthetic experiment that Interlude's reproduction R2 targets (appendix B).** Two equal Gaussian blobs in d = 8 centred at ±μ with μ = (1, …, 1) and unit variance (eq. 23). True score in closed form (eq. 24). Network: a residual MLP with three blocks, width 128, 102,024 parameters. Full-batch gradient descent with momentum 0.95 and learning rate 0.006, n from 128 to 4096, up to 4 million steps. One RTX 2080 Ti GPU, about 10 hours for n = 4096. Samples drawn with a stochastic sampler (1,000 Euler–Maruyama steps), not the probability-flow ODE. Quality measured by a KL divergence estimated from 10,000 samples; the estimator "assumes that the model learns an accurate representation of the score" (text after eq. 28). Result (Fig. 9): KL falls to near zero at a time independent of n, then KL and the copy fraction rise at a time proportional to n. The number of seeds is not stated in the parts read.

**Added 15 Nov, from appendices A.1 and B.1 (read for request R-003).** How training times are drawn is not stated anywhere read: not in eqs. 3 and 4, not in B.1. Appendix A.1 says the face models use 1,000 discrete steps with the noise rate rising evenly from 10⁻⁴ to 2×10⁻², converted to the paper's time by t = −½ log ᾱ (eq. 21); it does not say whether the mixture experiment used the same. The mixture network (B.1, Fig. 8): each residual block is two fully connected layers, a skip connection and a layer normalisation; the time code (sinusoidal) is added to the first feature of each block; parameter count W(2d + 13) + d + 6W² (102,024 for d = 8, W = 128). The copy threshold is not restated in B.1; section 2 gives k = 1/3. No seed count for the mixture runs and no code link were found in the HTML version.

**Added 15 Nov, how the two times are read (sections 2, B.2; Figs. 2, 3, 9).** By eye: τ_gen where the FID reaches its minimum or the mixture KL falls "to near zero", τ_mem where f_mem (or KL) begins to rise, and the scalings from curves collapsing under rescaled time. No numeric threshold on FID, KL or f_mem was found. f_mem is given with 95% bootstrap intervals. Interlude's mechanical version is proposed in `TIMESCALES.md`.

**Added 15 Nov, appendix A read in full (A.1 to A.3).** Faces: SGD at learning rate 0.01, momentum 0.95, batch min(n, 512), no moving average or warm-up, at least 2 million steps; DDIM sampler with 200 steps; 10,000 samples at each of 40 milestones (spacing not stated); FID averaged over 5 runs with disjoint test sets; copy share with bootstrap standard errors; losses over 5 repeated evaluations on n training and 2,048 test points; U-Nets of 1 to 16 million parameters. A.2: full batch for n from 128 to 512, so at step τ each point has been seen τ times. A.3: Adam at learning rate 10⁻⁴, otherwise the same. The time draw is not stated in appendix A either. Fig. 9 (mixture) shows n = 256 to 4096 at W = 128, and W = 64, 128, 256 at n = 2048; no number for either time is given in the text, only in the figure image, which was not examined.

**Added 15 Nov, Fig. 8 and the authors' code (checking the three choices left open in D-015).** Correction: the HTML version does link a code repository, github.com/tbonnair/Why-Diffusion-Models-Don-t-Memorize (MIT licence; read at commit de6d4c3 of 27 November 2025, in `Experiments/src`); the earlier note said no link was found. Fig. 8 (the SVG, viewed) shows the diffusion-time line entering the first linear layer of each block, and the dashed skip line leaving from before that point and ending at the layer norm. It shows no activation. The code (`Training/run_GMM.py` builds `TinyModels.SimpleTimeModel`) fixes all three choices, and they differ from D-015 (cited from the code, not the paper text):
- Activation: GELU between the two linear layers (`SimpleResidualBlock`). D-015 uses SiLU.
- Skip and time code: out = linear2(GELU(linear1(x + code(t)))), then LayerNorm(x + out). The skip carries x without the time code. D-015 adds the code to x first, so the code also flows through the skip into the norm.
- Time code: a fixed table indexed by the integer DDPM step k, not by t. Column j holds cos (even j) or sin (odd j) of k × 10⁻⁴^(2⌊j/2⌋/W) (`PositionalEncoding`, min_freq 10⁻⁴). D-015 uses sin and cos of (frequency × log t), with frequencies from 1/8 to 16.
- Two smaller differences, also from the code. Training steps are drawn by `torch.randint(low=1, high=1000)`, so steps 1 to 999 and never step 0 (`Utils/Diffusion.py`, `train_one_batch`); D-013 includes step 0. The training set has exactly n/2 points in each blob (`Utils/GMM_data_scores.py`, `generate_GMM`); Interlude draws each point's blob at random. The schedule (β evenly from 10⁻⁴ to 2×10⁻², 1,000 steps), the noise-prediction loss, full-batch SGD at 6×10⁻³ with momentum 0.95 and the 4 million steps match. This also answers the time-draw question of R-003 (b): the mixture runs do use the DDPM steps, as inferred.
- **Added 17 Nov, line-by-line comparison after the n = 1024 check (same commit).** (1) Loss scale differs: theirs is `nn.MSELoss()`, the mean over points and coordinates; ours sums over the d coordinates, so it is d = 8 times theirs, which acts as an 8 times larger learning rate (derived; request R-007). (2) Matches: starting weights (PyTorch's default linear-layer range, ±1/√fan-in for weights and biases, which ours redraws from the seed), single precision, the step table, steps 1 to 999, n/2 per blob, layer norm defaults, one optimiser step per batch. (3) Unresolved: the README's example command for the mixture uses Adam at learning rate 6×10⁻⁴ with batch 512 at n = 4096 (`-O Adam -B 512`), while appendix B, as recorded above, says full-batch SGD. The code allows both; which one produced Fig. 9 cannot be told from the code. (4) Their copy share uses the same gap ratio, threshold 1/3, with bootstrap intervals (`Evaluation/compute_fmem.py`). Their KL code for the mixture was not found in the repository.
- Their sampler (`sample_diffusion_from_noise`) is DDPM ancestral sampling over the integer steps; Interlude's ODE needs the network at times between steps. Proposed, an inference: feed the same table formula with a fractional step k(t), found by inverting ᾱ_k = e^(−2t) between steps.

**Leaves open.** Their list: other optimisers (Adam gives the same picture with fewer steps), conditioning, a wider range of p, and theory for richer data such as Gaussian mixtures. What the score looks like inside the window is described only in words (a smooth interpolation that "closely approximates the population score") and one cartoon (Fig. 1).

**Bearing.**
- H1: leaves it open; supplies the picture H1 tries to make quantitative.
- H2: they describe the FID as flat after τ_gen and the mixture KL as falling then rising. No dip is reported. Marion and Wu (B3) say a dip is visible in this paper's Fig. 2 for n = 1024.
- H3: Theorem 3.2 implies noise-level dependence of τ_mem but the paper does not tabulate an order.
- Compute: R2 at the paper's settings is far beyond a laptop. See `G0_RECOMMENDATION.md`.

### B2. Favero, Sclocchi, Wyart, "Bigger isn't always memorizing: early stopping overparameterized diffusion models" (arXiv 2505.16959, v2 of 1 September 2025)

**Setting.** Large image and text diffusion models, and a synthetic grammar where the true score is computable.

**Main result.** τ_mem ∝ P, with P the training-set size (eq. 2), on CIFAR-10 (0.5 billion parameters), text, and the grammar. Two networks trained on disjoint halves of the data produce nearly the same images from the same noise until τ_mem, then diverge (Fig. 2, Fig. 6b). So before τ_mem the learned score does not depend on which training set was drawn. They state that FID "decreases monotonically until the memorization onset time" (appendix C).

**Theory (appendix E).** For a kernel method at one fixed, low noise level σ, with training points far apart compared with σ, a scaling argument gives τ_mem ∼ P/σ^ν (eq. 18). The exponent ν is 1 for the kernel of a wide ReLU network and 2 for a random-features kernel. This is an argument built on an assumed form of solution, not a theorem. It was checked on a one-hidden-layer network.

**Leaves open.** No description of the score in the window beyond "same for both networks". The grammar results show learning in stages.

**Bearing.**
- H1: the two-network result is a constraint. A blurred training set depends on the training set; a learned score that does not depend on it can only be matched if the blur is at least as wide as the gaps between training points.
- H2: no dip seen.
- H3: eq. 18 is a concrete prediction to test: at low noise, lower noise levels memorise later.

### B3. Marion and Wu, "Understanding diffusion models requires rethinking (again) generalization" (arXiv 2605.06077, v1 of 7 May 2026). Position paper.

**Setting.** CIFAR-10, U-Nets from 3 million to 201 million parameters, n from 2,048 to 16,384, rectified-flow training, 250 sampling steps (section 3.1).

**Main result.** Section 1: the question "why don't large models memorise" is "largely resolved" by early stopping plus τ_mem ∝ n; the pressing question is what is learned before memorisation and how novelty and fidelity arise together.
Section 3.2: sliced Wasserstein distance and FID over training time go down, up, then down again. This happens against both the training set and the test set (Fig. 1b; n = 2,048, 92 million parameters). They say it is not classical double descent and "appears driven purely by optimization dynamics". They tested one explanation (different noise levels learned at different speeds) by splitting the loss by noise level and "did not observe any meaningful pattern". They did not see the effect on ImageNet. They note it is also visible, without comment, in Bonnaire et al. Fig. 2. The figure is described as "a representative run"; the number of seeds is not given in the main text.
Sections 3.3, 3.4: larger models memorise sooner and reach better peak quality; smaller batches and larger learning rates improve peak quality.

**Leaves open (section 4.2).** Measures that separate novelty from fidelity; a theory of the intermediate training steps; the role of data geometry.

**Bearing.** H2: this is its source, and the paper says the mechanism is unknown. H1: its open question 2 is H1's motivation. H3: the one noise-level test they ran was on the loss, not on the score's distance to the true and copying scores.

### B4. Latourelle-Vigeant, Chewi, Pooladian, Sous, Misiakiewicz, "Generalization, memorization, and overfitting for diffusion models trained in the lazy high-dimensional regime" (arXiv 2608.23938, v1 of 25 August 2026). Not in the spec. The most important new paper for Gate G0.

Read: abstract, section 1.2 (summary of results), section 1.3, and sections 3.2 to 3.4 (the statements of Theorems 1 to 3 with the authors' commentary). Proofs and appendices were not read.

**Added 14 Nov, from section 3.2.** Theorem 1 gives two families of training speeds at each noise level. Directions of the data's covariance are learned on a timescale of order d / (ρ² λ + σ² + d δ_n), where ρ and σ are the signal and noise scales at that noise level (the paper's names for a_t and s_t) and λ is the variance of the data in that direction: largest directions first, and "at high noise all directions relax together". The bumps around training points are fitted on a timescale of order 1/δ_n, which is about n, where δ_n = (h(ρ² τ) − ρ² τ)/n measures how curved the kernel function h is. The authors call this separation "the mechanism behind the two-stage training curves" of Bonnaire et al. Remark (c) describes the overshoot: in each direction the fit passes through the best linear denoiser and carries on to the score of pure noise. Theorem 2: in the second phase training error falls like d/t while test error sits on a flat plateau; this overfitting is harmless at high noise and harmful at low noise. Theorem 3: the copying denoiser has exactly twice the plateau's test error.

An inference of mine from the cited formula for δ_n, not a statement read in the paper: h(x) − x grows with x = ρ² τ, and ρ is largest at low noise, so in this model the bumps are fitted fastest at low noise. That is the opposite direction to the scaling in B2 (appendix E), which has lower noise memorising later. The two results are for different kernels and different data regimes.

**Added 15 Nov: the "low noise first" inference checked against section 3 and appendix E.** Read: sections 1.2, 1.4, 2.1 to 2.3, the statements and remarks of Theorems 1 to 3 (section 3), Assumptions 4 and 5, and the headings and remarks of appendix E (its proofs not read).
- Cited. The kernel is K(x, x′) = h(⟨x, x′⟩/d) (eq. 18), with h(x) = Σ_k α_k x^k, all α_k ≥ 0, α_0 = α_2 = 0, α_1 = 1 (Assumption 4). δ_n = (h(ρ²τ_Σ) − ρ²τ_Σ)/n (eq. 36), where τ_Σ = Tr(Σ)/d is the data's average variance, not a training time (training time is written 𝗍; section 1.4), and ρ = e^(−t) (eq. 2). Remark (b) to Theorem 1: "the localized bumps are fitted at timescale" of about 1/δ_n ≈ n. Theorems 1 and 2 are stated at one fixed noise level, and their timescales are given only as powers of d or as ≈ n. No sentence in the parts read compares the bump-fitting time across noise levels. The noise-level statements that do exist are about other things: at high noise all covariance directions are learned together (remark (a)); overfitting is harmful at low noise and harmless at high noise (Phase II); a more curved kernel overfits earlier (remark (c)).
- Derived here. With all α_k ≥ 0, h(x) − x = Σ_{k≥3} α_k x^k increases with x ≥ 0. ρ² falls as the noise rises, so δ_n is largest at low noise and the bump-fitting time 1/δ_n is shortest there. Near zero noise level ρ → 0, δ_n vanishes at least as fast as ρ⁶.
- Checked numerically, for the paper's example kernel h(x) = x + x⁴/12 (Fig. 2) with τ_Σ = 1: the bump-fitting time is about 13n at t = 0.01, 27n at t = 0.1, 655n at t = 0.5 and 36,000n at t = 1. So in this model the order is steep, not a small effect.
- Verdict. The direction stands, as a consequence of the paper's own formula and assumptions, but it is not a claim the paper makes, and it should only ever be quoted as "derived from eq. 36 and Assumption 4". It also concerns a different event from the one H3 measures. In this model the bumps fit the training loss in phase 2, but away from training points the score moves towards the score of pure noise, not towards the copying score; typical noised points feel the copying score only in phase 3, whose noise-level dependence the paper does not state. So picture B is a prediction about when the training loss overfits at each noise level. Whether it carries over to H3's crossing of ρ = ½ on fresh points is open.

**Setting.** A "lazy" network: one so wide that it behaves like a fixed kernel method. A separate model at each noise level. VP noise. Gradient flow with fresh noise. n proportional to d, both large. Data with a covariance matrix Σ and a regularity condition that excludes data concentrated on low-dimensional shapes (their section 5).

**Main result.** An exact description of the learned score at every training time (Theorems 1 to 3). The learned denoiser is a global linear map plus small sharp bumps around each training point. Three phases:
1. Training time of order d: the linear part learns the data's covariance, largest directions first. Test error is lowest at a time of order d. After that "the fit overshoots" and "the model progressively forgets the covariance it had learned".
2. Training time a higher power of d: the training loss goes to zero because of the bumps. Away from training points the model behaves like the score of pure noise. In the authors' words the model "generates neither the data distribution nor the training set".
3. Training time beyond any power of d: the copying score; samples collapse onto training points.

Generation (Theorems 4, 5): through phase 1 and the start of phase 2 the sampler never comes close enough to a training point to feel the bumps, so the generated distribution is a Gaussian with a covariance they compute. Overfitting the loss therefore does not by itself mean copying.
They also note (Fig. 3) that a schedule with worse test error can give slightly better KL, and that theory "should study the generated distribution directly".

**Leaves open.** Networks that learn features, structured or low-dimensional data, any non-Gaussian generation. The dip of Marion and Wu is not mentioned (checked by text search).

**Bearing.**
- H1: for this regime the question "what is the learned score in the window" is answered, and the answer is not a blurred training set. It is "a linear shrinkage plus bumps you cannot see away from the training points". The regime is the opposite corner from Interlude's: high d with n about d, against low d with n much larger than d, and a frozen-feature model against small networks that do learn features.
- H2: it supplies an unclaimed candidate cause for the dip. Phase 2 is a stretch where quality gets worse; phase 3 brings samples back onto real data points, which any distance to a reference set rewards.
- H3: noise-level dependence is in the theorems, which were not read.

### B5. Garnier-Brun, Biggio, Beltrame, Mézard, Saglietti, "Biased generalization in diffusion models" (arXiv 2603.03469, v1 of 3 March 2026). Not in the spec.

**Setting.** CelebA faces (n = 1,024, 15 trained models), and a synthetic tree-structured discrete dataset where the exact denoiser is computable by belief propagation, including a ladder of deliberately coarser exact denoisers that ignore long-range structure.

**Main result.** A new phase inside the window: the test loss is still falling but samples are already unusually close to training data. On CelebA two models trained on disjoint data agree best early in training and start to drift apart before the test loss reaches its minimum (Fig. 1a). In the synthetic setting, at each checkpoint they measure the distance from the network to each exact denoiser on the ladder and between two networks trained on disjoint data, at a chosen noise level (Fig. 1b, Fig. 6). The network matches coarser exact denoisers first, then finer ones, and bias towards the training set starts once the data run out for the next level. Eq. 4 splits the loss into a part that pulls towards the exact denoiser and a part that rewards fitting the particular training set.
Section 5.2: a one-parameter "sharpness" family concentrated on the training data, with no network at all, already shows this bias at the sharpness that minimises test loss.
Section 4.2: networks and exact denoisers differ only at intermediate noise levels.

**Leaves open.** Their limits: one training recipe, discrete tree data, moderate scale. Not done: continuous data such as Gaussian mixtures, a law for how a smoothing parameter moves with training time and n, the quality dip.

**Bearing.**
- H1: this is the closest existing work to H1's method. Comparing the trained score at each checkpoint with a family of exact reference scores, across seeds, has been done. The data, the family and the conclusion differ from H1's.
- H2: the U-shaped agreement between two models over training time is a non-monotone curve in the window, a possible relative of the dip.
- H3: supports "intermediate noise levels are where it happens".

### B6. Wang and Vastola, "The unreasonable effectiveness of Gaussian score approximation for diffusion models and its applications" (arXiv 2412.09726, TMLR December 2024). Not in the spec.

Read: abstract, list of contributions, section 5.

**Main result relevant here (section 5, Fig. 12).** During training of image models they compare the network's score, at each noise level, with three reference scores computed from the training set: a single Gaussian with the data's mean and covariance, Gaussian mixtures with a chosen number of components fitted to the data, and the copying score. They plot the unexplained variance against training epoch. At low noise the network first approaches the Gaussian score and then moves away from it; it approaches the copying score steadily. On MNIST it approaches mixtures "in order of increasing complexity".

**Leaves open.** Images only, so no true score to compare with. No dependence on n, no collapse of curves, no statement about which noise level moves first, not carried to the onset of copying.

**Bearing.** H1: the experiment "fit a family of formula scores to the network at each checkpoint and noise level" was published in 2024, with a different family (a mixture with K components, where K = 1 is one Gaussian and K = n is the copying score). H3: has per-noise-level curves over training but draws no ordering from them.

### B7. Kaiser and Kollmann (arXiv 2603.13419, v3 of 8 October 2026)

The title on arXiv is now "Beyond sample copying: structural memorization in diffusion models". The spec lists an earlier title.

**Setting.** Large pretrained and retrained image models (EDM, EDM2), and a 2D toy with points on a circle.

**Main result.** The gap between reconstruction error on held-out and on training images, G(σ) (eq. 1), grows with training and model size and is concentrated at intermediate noise levels. Fig. 2 marks, for each noise level, the training time at which held-out error starts to rise.
Section 3, eq. 8: the toy "error-prone" denoiser is the exact denoiser of the training set blurred by a Gaussian of width δ. In VE form it is y_δ(x, σ) = (δ² x + σ² y*(x, σ̃)) / σ̃² with σ̃² = σ² + δ², where y* is the copying denoiser. This is the spec's "smoothed score with width h", with δ in place of h. They credit the construction to Adaloglou et al. (arXiv 2411.10257, not read). They write that δ "plays a role similar to training time".
Section 4: predictions made part-way through sampling drift towards the training set as training goes on, while their similarity to held-out data does not fall.

**Leaves open.** The blur model reproduces the shape of G(σ) only qualitatively. The width is never fitted to a trained network, and no law for width against training time or n is given. Images and one toy.

**Bearing.**
- H1: the family in H1 and the idea that its width tracks training time are already in print as an analogy. Measuring whether it is true is not.
- H3: Fig. 2 is a per-noise-level onset time over training in real models. Intermediate levels are worst.

### B8. Urfin, Bonnaire, Biroli, Mézard, "Double descent and malign overfitting in diffusion models" (arXiv 2609.26392, v2 of 29 September 2026)

Read: the main text, and parts of appendices A and B. Theorem 2.1 was read as a statement; its explicit formulas are in an appendix that was not read.

**Main result.** About model size, with a fixed number m of noise draws per training point. Test loss against the number of parameters falls, rises to a peak near p ∼ n·m, then falls to a plateau above its first minimum. The rise begins near p ∼ n. They call the overfitting "malign" because training pushes towards the copying score.

**Added 14 Nov.** The peak sits where the number of adjustable numbers in the model equals the number of conditions the fixed noise table imposes. With m = 1 overfitting is harmless; from m = 2 it is harmful; as m grows without limit the peak disappears and one minimum remains. Real training draws fresh noise each step, which is the large-m case. They split the score's error into bias (how far the average over training sets is from the true score) and variance (how much it changes from one training set to another), eq. 4 and Fig. 4: at large model size the bias grows and saturates because the objective itself pulls towards the copying score. Models stopped at their best test loss improve steadily with size, but their FID still goes down, up and down with size; the authors "conjecture this reflects the test loss being an imperfect proxy for sample quality". Appendix B.6 (not read) is said to repeat the results with Gaussian-mixture data and plain feedforward networks.

Two things this adds for Interlude. The spec does not say whether training draws fresh noise every step or reuses a fixed table; the choice changes the behaviour and must be stated. And the bias and variance split is a ready-made measurement for the window.

**On the training-time dip.** Appendix A discusses Marion and Wu directly: their effect has "a peak located at the onset of memorization", and "the two double descents are distinct phenomena occurring on different axes and with different mechanisms". This paper does not explain it. Appendix B.3 reports a separate training-time double descent in the test loss for large networks at fixed m, and says the analysis "does not provide any insight on the nature of the origin of these two peaks". Appendix B (Fig. 13) shows a case where FID keeps improving while test loss has a minimum, because FID "is insensitive to memorization".

**Bearing.** H2: confirms, as of late September 2026 and from the group that found the two timescales, that the training-time dip is unexplained. The spec's description of this paper is accurate.

### B9. Zhang et al., "Understanding generalization in diffusion distillation via probability flow distance" (arXiv 2505.20123, v3 of 12 February 2026). Not in the spec.

Read: abstract and section 4.2 only.

**Main result relevant here.** With their own distance between a model and the truth, measured while distilling a model on CIFAR-10 with 65,536 samples, the error "initially decreases, then increases during intermediate distilling epochs, and finally decreases again", while training and test losses fall steadily. With fewer samples the error falls then rises.

**Bearing.** H2: a second, independent report of a down-up-down curve over training time, in a different training setup and with a different measure. No cause given in the part read.

### B10. Bardone, Merger, Goldt, "A theory of learning data statistics in diffusion models, from easy to hard" (arXiv 2603.12901, v2 of 10 June 2026). Not in the spec. Abstract and introduction only.

For about the first 1,000 training steps a CIFAR-10 denoiser does as well on real images as on Gaussian noise with the same mean and covariance, so it is using only pairwise statistics; it uses higher-order structure later. Bearing: a description of the earliest part of training (the learned score is the score of one Gaussian), consistent with B4 and B6.

### B11. Merger and Goldt, "Generalization dynamics of linear diffusion models" (arXiv 2505.24769). Not in the spec. Abstract only.

Linear networks on Gaussian data; two regimes according to whether n is below or above d. Not read further. Listed because Marion and Wu cite it as the place where data structure and training dynamics interact.

### B12. Urfin, Bonnaire, Biroli, Mézard, "First learn, then memorize: the spectral bias of diffusion models" (arXiv 2609.35377, v1 of 28 September 2026). Not in the spec. Found by the literature watch.

Read 15 Nov: main text (sections 1 to 4) and the parts of appendices B to D in the first two thirds of the HTML version. Proofs and the fixed-point equations of appendix D.9 not read.

**Setting.** Denoising score matching at one fixed diffusion time t, with each of the n training points noised m times and the m noise draws frozen for the whole of training (N = nm points). A network in the lazy, infinite-width regime, so training is kernel regression with the tangent kernel and training time acts as a cut-off on the kernel matrix's eigenvalues (eq. 5): a group of eigenvalues λ is fitted on a timescale of order nm/(dλ). Theory in the limit d, n → ∞ with n/d fixed (Theorems 2.1, 2.2) and for n of order d^k (Theorem 2.3), with round Gaussian data. Experiments: CelebA 32×32 greyscale with a convolutional tangent kernel, and one finite-width U-Net (n = 256, m = 8).

**Main result.** The kernel matrix has two groups of eigenvalues (Theorem 2.1). A large group, λ_gen of order nm/d, whose directions are the training points projected onto the data's main directions; these are fitted first and carry "the component of the score carried by the population covariance". A small group, λ_mem ≃ μ_I + μ_B(m − 1)Δ_t/λ_t of order m, whose directions are the noise differences between copies of the same point; these are fitted much later and carry "the irregularity of the empirical score close to each data point". Here λ_t = e^(−2t)λ + Δ_t, Δ_t = 1 − e^(−2t), and μ_I, μ_B are coefficients of the kernel. The small group exists only because m > 1: the repeated noising creates it. Bias and variance (Theorem 2.2, Result 2.1): the first group removes the approximation error; the second drives the memorisation error. In experiments, cutting the kernel at rank r moves the transition, with the generalisation threshold "essentially independent of n" and the memorisation threshold growing with n (Fig. 4); an L₂ penalty aimed at the second group keeps the copy fraction at exactly zero for 10,000 steps in the U-Net.

**What it does not cover.** The authors' list: the lazy regime, one fixed t, and a finite m frozen through training; the feature-learning regime is open; image data gives n generalisation eigenvalues where the theory predicts d. In addition: fresh noise at every step (m effectively infinite), which is how Bonnaire et al. and Interlude's training loop work, is not analysed; appendix C.3 points to Latourelle-Vigeant et al. (B4) for that case. No sweep over t was found, although footnote 1 says section 3 has one. No Gaussian mixture, no quality curve over training time, and no statement about the score's shape between the two times beyond the two quotations above.

**An inference of mine, not in the paper.** For round data with variance 1, λ_t = 1 and Δ_t/λ_t = Δ_t, which grows with t. If μ_I and μ_B do not themselves change with t (not checked), λ_mem is larger at higher noise, so memorisation would come sooner at higher noise and later at lower noise. That is the direction of B2 eq. 18, not of the inference from B4 noted under B4.

**Bearing.**
- H1: gives the mechanism of the window, not its shape. Its picture of the generalising part (the population-covariance score) is family 4 of H1 with K = 1, and the true score for a single Gaussian; H1's comparison already covers both. Not a reason to change H1.
- H2: nothing on a dip.
- H3: a formula with a noise-level dependence (λ_mem above), for frozen noise only. One more published picture to set beside the results; not a test.
- R2: our training draws fresh noise every step, outside this paper's theory.

### B13. Verma, Dileep, Singh, Sastry, Hebbalaguppe, Ranu, Krishnan, "Early signatures of memorization in diffusion models via basin geometry and cyclic denoising" (arXiv 2610.11670, v1 of 8 October 2026). Not in the spec. Found by the literature watch.

Read 15 Nov: main text and the appendices on the Gaussian mixture (G.1, H) in the HTML version. Proof of Theorem 1 not read.

**Setting.** Three data sets: the same two-blob Gaussian mixture in d = 8 as Bonnaire et al. appendix B, CelebA 32×32, and CIFAR-10. For the mixture (appendix H): a residual MLP with three blocks and sinusoidal time codes, 102,024 parameters, full-batch SGD with momentum 0.95 and learning rate 6×10⁻³, up to 4×10⁶ steps, a linear noise schedule from 10⁻⁴ to 2×10⁻² over 1,000 steps, n from 128 to 4096, samples by DDIM with 200 steps, copies by Bonnaire et al. eq. 6 with k = 1/3. No seed count was found.

**Main result.** Before any generated sample is a copy, the learned landscape already has small basins around training points. Measured by the divergence of the learned score near training points against held-out points (section 2.1, estimated by the flux through a small sphere) and by a basin volume from a recovery radius. On CelebA with n = 1024 (Fig. 2): held-out loss is lowest at step 45,000, the divergence separates at 65,000, the first copy appears at 90,000; onsets for n = 512, 1024, 2048 line up against τ/n. On the mixture (Fig. 6): both onsets come later for larger n and line up against τ/n (inset, by eye, n = 1024, 2048, 4096; no slope or spread given), and "the lag between this separation and the rise in f_mem is smaller than on CelebA". The signal is at low noise: basins are reachable only for small noising amplitudes, and the divergence returns towards zero at higher noise (Fig. 7, 11 amplitudes from 0.001 to 0.35). Repeated partial noising and denoising (cyclic denoising) pulls training images out of checkpoints whose ordinary samples have no copies. Theorem 1: under the exact copying score, cycling that starts close to an isolated training point returns to it with probability close to 1 for small noising, with an explicit bound.

**What it does not cover.** The learned score is never compared with the true or the copying score at any noise level, although the mixture's true score is known. No dip is discussed; the mixture's quality is shown as a KL curve (Fig. 6A) with no comment on its shape. Authors' list (appendix C): small images and models trained from scratch; a basin's presence does not show where it came from; the divergence estimate is noisy and fades at larger noise; the theory is for the exact copying score only.

**Bearing.**
- H2 P2c (the score leaves the true score before samples land on training points): related but not the same. They see a change in the landscape near training points before copies, at low noise, measured without the true or copying score; on the mixture the lead is small. P2c measures position between the exact true and copying scores in the informative band. The novelty claim for P2c must cite this paper and say the difference.
- H1 (c) (the smoothing parameter leaves its floor at a time proportional to n): their onset is also proportional to n, by eye. Consistent, not a test.
- R2 and D-013: an independent group used exactly the Bonnaire et al. mixture settings, including the linear schedule of 1,000 steps from 10⁻⁴ to 2×10⁻², which supports the inference behind the time draw of D-013.
- Possible extra measurement, not proposed yet: score divergence at training versus held-out points, as a second early sign of memorisation.

---

### B14. Noor, Bonnaire, Decelle, Aghanim, "From generalization to memorization: training regimes of diffusion models for scientific datasets" (arXiv 2612.30415, v1 of 18 December 2026). Not in the spec. Found by the literature watch of 30 December.

Read: abstract, introduction, section II.2, section V (regimes and V.2 power deficit) in part, conclusion; appendices not read.

**Setting.** U-Nets of several sizes, about 2 million iterations, checkpoints every 10,000; dark-matter density fields, turbulence (MHD) density fields, Gaussian random fields and CIFAR-10. Copying by the distance-ratio test with 1/3 (as B1) and a second detector (PRIVET).

**Main result.** Four regimes over training: distribution learning, generalization, overfitting (test loss rises), memorization. In overfitting, before the copy share grows, the one-point density narrows and the power spectrum falls below the true one, deepest at intermediate scales. Once a large share is memorized, the statistics move back towards the training set's, "so that statistical fidelity alone does not indicate generalization". Larger models overfit sooner; more data or symmetry augmentation delays it.

**Model (section V.2).** The last reverse steps pull each sample part of the way, a fraction c, towards a training point. With the 1/3 ratio test a sample counts as copied only for c below about 0.30, so the power minimum (at c = 1/2) is reached by samples counted as new.

**Bearing.** H2: the closest published report. Same shape (fidelity worse before copying, recovery towards the training set as copying grows) in different data, a different measure and without fixed predictions or an exact floor. Their partial-pull model is a concrete version of the "one copying process" reading of the rise and fall that Interlude cannot rule out. H1, H3: none.

## C. Which noise levels matter (bears on H3)

### C1. Dodson, Gao, Wang, Wang, Wan, "Two calm ends and the wild middle: a geometric picture of memorization in diffusion models" (arXiv 2602.17846, v1 of 19 February 2026). Not in the spec.

Read: sections 1 to 4.1.

**Setting.** CIFAR-10. Three denoisers: a network trained on 50,000 images, one trained on 1,000 (which memorises), and the exact copying denoiser for the same 1,000.

**Main result.** A per-noise-level copy measure: denoise a noisy held-out image in one step and apply the nearest-neighbour ratio test. The exact copying denoiser copies at all low noise levels. The trained network copies mainly at intermediate levels (about 26% at its peak) and almost never at the lowest levels (Fig. 2). Swapping the two networks' denoisers only in the middle band of noise levels flips sampling from 92.2% copies to 0% and back; swapping the high or low band does almost nothing (Table 1). They explain three regimes by two quantities computable from the dataset and say the middle band's position can be predicted "directly from the dataset".

**Leaves open.** End-of-training comparison only. Images, high dimension.

**Bearing.** H3: the claim "intermediate noise levels are where copying is formed, and where is predictable from the data" is largely established for trained image models at the end of training. What is not here is the order in training time, in a setting with a known true score.

### C2. Biroli, Bonnaire, de Bortoli, Mézard, "Dynamical regimes of diffusion models" (arXiv 2402.18491, v1 of 28 February 2024; Nature Communications 2024)

The spec gave no arXiv number; this is the paper.

**Setting.** Assumes the network has learned the copying score exactly. n and d large. VP noise.

**Main result.** Sampling passes through three regimes: noise; committed to a class but not to a training point; collapsed onto one training point.
- Speciation time t_S (commitment to a class), eq. 4: Λ e^(−2 t_S) = 1, where Λ (capital lambda) is the largest eigenvalue of the data covariance. For two Gaussian blobs whose centres are a distance of order √d apart, t_S = ½ log d.
- Collapse time t_C, eq. 5: the time at which the entropy of the noised true distribution equals that of n separate Gaussian blobs. For the two-blob mixture with variance σ², eq. 10: t_C = ½ log(1 + σ² / (n^(2/d) − 1)).
- Avoiding collapse needs n exponentially large in d.
Checked on Gaussian mixtures with d from 256 to 16,384 and on image datasets.

**Leaves open.** Everything beyond the exact copying score, including the effect of imperfect learning.

**Bearing.**
- H3: t_C is the "analytically known transition time" H3 should compare against. Below t_C the copying score and the true score differ; above it they agree.
- R3: this is its source. A caution derived here from eq. 10 with σ = 1 (arithmetic only, not checked numerically): for d = 2 and n = 512, n^(2/d) = 512 and t_C ≈ 0.001; for d = 32 and n = 512, n^(2/d) ≈ 1.48 and t_C ≈ 0.56. The sharp-transition picture is a large-d statement. At d = 2 the collapse sits at almost zero noise.

### C3. Handke, Stančević, Koulischer, Demeester, Ambrogioni, "The entropic signature of class speciation in diffusion models" (arXiv 2602.09651, v2 of 1 June 2026; ICML 2026)

Read: main text (completed 14 Nov; sections 5.3 to 7 added nothing that bears on training).

**Main result.** They track the uncertainty about which class a noisy point came from, H(Z | X_t) (eq. 7), and its rate of change (eq. 8). For a mixture of equal round Gaussians the whole thing is governed by one number per pair of classes, λ_ik(t) = (squared distance between the two noised centres) / (noised variance) (eq. 15). The rate of change is noticeable only when λ is of order 1. For VP noise that gives t_s = ½ log d + O(1) (eq. 20), agreeing with Biroli et al., and the transition gets sharper as d grows. For VE noise the scale is t_s of order √d (eq. 21) and it does not get sharper.

**Leaves open.** All at sampling time with exact or pretrained scores. Nothing on training time.

**Bearing.** R3: gives the quantity to measure, in closed form for mixtures. H3: λ_ik(t) of order 1 is a noise scale "computable from the data". Warning: whether the transition is sharp depends on the noise process and on d being large.

### C4. Li and Chen, "Critical windows: non-asymptotic theory for feature emergence in diffusion models" (arXiv 2403.01633, v2 of 24 May 2024)

Read: main text (completed 14 Nov). Proofs in the appendices were not read.

**Setting.** Data is a mixture of components. A perfect score is assumed throughout (stated in the introduction). VP noise.

**The experiment they analyse.** Take a sample from a chosen group of components, add noise for a time T, then remove the noise using the score of the whole mixture. Ask which group the result belongs to.

**Main result.** Two times are defined from the data alone. T_lower (eq. 4) is the first time at which the noised starting group and the noised target group are nearly indistinguishable. T_upper (eq. 5) is the last time at which every component of the target group is still nearly disjoint from every component outside it. Theorem 7: for any T between the two, the result of the experiment is close to a draw from the target group. For Gaussians with identity covariance (Example 1, from Theorem 11), T_lower ≈ ln(largest distance between centres inside the group) + ln(1/ε) and T_upper ≈ ln(smallest distance from the group's centres to any other centre) − ln 4 − a small correction. Theorem 12 chains these into a sequence of windows for mixtures arranged as a tree. Fig. 2 checks the formulas on a four-component synthetic mixture.

**Scale.** One synthetic mixture; Stable Diffusion 2.1 image features; a privacy attack that underperforms existing ones (section 8.2).

**Leaves open.** A logarithmic dependence on d in T_upper; features that vary continuously.

**Bearing.** R3: these bounds hold at any dimension, with no large-d limit. That makes this paper a better laptop target for R3 than C2, whose sharp thresholds need d in the hundreds. Nothing on training.

### C5. Ambrogioni, "The statistical thermodynamics of generative diffusion models" (arXiv 2310.17467, v4 of 20 June 2024)

Read: main text (completed 14 Nov).

**Setting.** VE noise with variance tσ². Exact scores throughout.

**Main result.** The probability of each clean point given a noisy point is written as a Boltzmann distribution (eq. 6, 7), so the score is β(t) × (average clean point − x) with β = 1/(tσ²) (eq. 9). For two target points at ±1 the fixed points of sampling obey m = tanh(m / (tσ²)) (eq. 27), the same equation as a textbook magnet: one solution above the critical time tσ² = 1, two below, and the split grows like the square root of the time remaining (eq. 28). For a finite training set the same construction is a "random energy model", and copying begins at a "condensation" time. The participation ratio Y = Z(2β)/Z(β)² (eq. 44) equals the sum of squared posterior weights; 1/Y counts how many training points effectively contribute to the score at a given noisy point. For points uniform on a sphere the condensation time is eq. 47, credited to Lucibello and Mézard 2024 (not read).

**Leaves open.** Nothing on training; evidence in section 11 is quoted from other papers.

**Bearing.** R3 and study unit U5: the two-point model is solvable by hand and shows the transition. H1 and H3: 1/Y is a quantity computable from the training set at each noise level that says whether the copying score is being driven by one point or by many. It is a candidate definition of the "informative band".

---

## D. Architecture

### D1. Kamb and Ganguli, "An analytic theory of creativity in convolutional diffusion models" (arXiv 2412.20292, v2 of 5 June 2025; ICML 2025)

**Main result.** Section 2 (eqs. 1 to 4): the "ideal score machine", sampling with the exact copying score, returns training points. This is the copying half of reproduction R1. Section 3: the best possible score under the constraints of a convolutional network (each output pixel sees only a patch; the same rule at every position) has a closed form (eqs. 5 to 10). Section 5: after fitting one number per noise level (the patch size, Fig. 4b), this formula predicts individual outputs of trained convolutional networks with median r² of 0.90 to 0.96 on four image datasets, against 0.48 for the copying score on a model with attention.

**Leaves open.** Attention; nothing on training time (networks are compared after training).

**Bearing.** H1: a model for how to test H1 (a formula score with one fitted number per noise level, judged per sample against a baseline). It also shows that the right family depends on the architecture. For a plain MLP on low-dimensional data no such result exists.

---

## D2. Follow-up papers opened on 14 November

None of these is in spec section 2.1. Read depth is given for each and is shallow for most. Do not rely on an "abstract only" entry for more than the sentence it gives.

**Biroli and Mézard, "Kernel density estimators in large dimensions" (arXiv 2408.05807, v3 of 18 October 2024).** Read: abstract, sections 1 and 2. This is the paper B5 cites as "Biroli and Mézard 2026". A kernel density estimate is exactly the blurred training set of spec section 4.2. With n and d both large and (log n)/d fixed, there are three regimes as the blur width h shrinks: an ordinary one; one where the usual bias-and-variance reasoning fails; and, below a width h_G, one where "only a few points in the database matter". For the cases they study, the width that minimises the KL divergence to the truth lies in that last regime. Bearing on H1: in high dimension the blurred training set at its best width is already dominated by a few training points. A width that is both accurate and independent of the particular training set may not exist once d is large. This supports testing H1 at moderate d and reading its "floor" prediction with care at d = 32.

**Adaloglou, Kaiser, Iagudin, Kollmann, "Guiding a diffusion model using sliding windows" (arXiv 2411.10257).** Read: the toy-model passages in section 3 and the appendix "Toy example details". They build an "error-prone" predictor by replacing the data distribution with one blurred by a Gaussian of width δ, and state that for it ε_err(x, σ) = (σ/σ̃) ε*(x, σ̃) with σ̃² = σ² + δ², where ε* is the exact noise predictor for the training set. Bearing: this is a published statement of item M1 in `G0_RECOMMENDATION.md` for the VE case: the blurred-training-set score is the copying score at a higher noise level. Used there for a different purpose (guidance), with no link to training time.

**Scarvelis, Borde, Solomon, "Closed-form diffusion models" (arXiv 2310.12395; TMLR May 2025).** Read: abstract, sections 1 to 3. They take the copying score in closed form and smooth it by averaging its weights over small random shifts of the input (eq. 3), with one parameter σ, to get a sampler that needs no training. The stated motivation is that networks learn smooth functions first. Bearing on H1: same family as A2 (smooth the score, not the data), proposed as a model of what networks do, never fitted to a trained network.

**Farghly, Potaptchik, Howard, Deligiannidis, Pidstrigach, "Diffusion models and the manifold hypothesis: log-domain smoothing is geometry adaptive" (arXiv 2510.02305).** Abstract only. States that smoothing the score, which is smoothing the log-density, "produces smoothing tangential to the data manifold". Bearing: agrees with A1 and A2 on problem M2 (blurring the data is the wrong kind of smoothing for shape datasets; smoothing the score is the right kind).

**Shen, Hsieh, He, "Manifold generalization provably precedes memorization in diffusion models" (arXiv 2603.23792).** Read: abstract and informal Theorem 1. For data on a smooth k-dimensional surface, a model trained only to a coarse score accuracy samples from a distribution that covers the surface much more finely than the training points do, at a statistical rate faster than that needed to learn the full density. Bearing on H1: a theory of the window for shape data that says the coarse score gets the shape right and the density on it wrong. No training-time law.

**Wang and Pehlevan, "An analytical theory of spectral bias in the learning dynamics of diffusion models" (arXiv 2503.03206, v3 of 5 April 2026).** Abstract only. For linear and some convolutional denoisers they solve training and sampling together and get the generated distribution at each training time; the time for a direction of the data to reach its right variance scales as one over that variance. Bearing: the linear-network counterpart of B4's first phase, and a second source for "largest directions first". A text search found mentions of non-monotone dynamics of weights, which were not read.

**George, Veiga, Macris, "Denoising score matching with random features" (arXiv 2502.00336; AISTATS 2026).** Exact train and test errors for a random-features model as functions of n/d, p/d and the number m of noise draws per sample. It is the base that B1 and B8 extend.
Read 15 Nov: main text and appendices up to E (v3, first 100,000 characters of the HTML); appendix G (comparison with Bonnaire et al.) not reached. Setting: round Gaussian data N(0, I_d) (a Gaussian on a subspace in the appendices), a random-features score s_A(x) = (A/√p)ϱ(Wx/√d) with only A learned, a separate model for each t, ridge penalty λ > 0, d, n, p → ∞ with n/d and p/d fixed. Only the minimiser of the regularised loss is analysed, not gradient descent or training time. Results: closed-form errors for m = ∞ (Theorem 3.2; "infinite noise draws", that is the expected loss over noise) and m = 1 (Theorem 3.6); for small t the switch from generalising to memorising is at p = n ("ψ_p = ψ_n acts as a crossover point", section 3.1); more noise draws help when p < n and make memorisation worse when p > n (section 1.1); with m = 1 "the model does not display memorization behavior" at small t (section 3.2). Their section 5 notes that in practice m grows with training epochs.
Bearing: R2 runs all have p ≈ 10⁵ above n ≤ 4096, the memorising side of the crossover, as in the source. Fresh noise at every step is the m = ∞ case here, which memorises most for p > n; that fills the case B12 leaves out (B12 analyses finite m only). No training time, so nothing on the window itself.

**Buchanan, Pai, Ma, De Bortoli, "On the edge of memorization in diffusion models" (arXiv 2508.17689).** Abstract only. Proposes that whether an under-sized model memorises is decided by which of a memorising and a generalising model has lower training loss, and predicts the model size at which that flips. About model size, not training time.

**Farghly, Rebeschini, Deligiannidis, Doucet, "Implicit regularisation in diffusion models: an algorithm-dependent generalisation analysis" (arXiv 2507.03756).** Abstract only. Generalisation bounds from how sensitive the learned score is to changing one training point; early stopping, coarse sampling steps and SGD each act as regularisers.

**Yamaguchi and Fukuda, "On the limitation of diffusion models for synthesizing training datasets" (arXiv 2311.13090).** Abstract and introduction. Samples from trained image models concentrate on the modes of the data and under-cover its edges. Not about training time. Marion and Wu cite it as a related observation to the dip; from what was read the connection is loose.

**"Training-free generative sampling via moment-matched score smoothing" (arXiv 2605.14276, v2 of 6 November 2026).** Abstract only. A sampler built on a smoothed copying score with an added constraint that the samples' mean and covariance match the data's. Bearing: shows the score-smoothing family is in active use this month; no training-time content in the abstract.

---

## D3. The never-opened papers of part F, opened on 15 November

Depth is stated for each. "Abstract" means the arXiv abstract page only.

**Wu, Marion, Biau, Boyer, "Taking a big step: large learning rates in denoising score matching prevent memorization" (arXiv 2502.03435, v2 of 6 May 2025; COLT 2025).** Read: the main text through section 8, in the first half of the HTML version; appendices not read. Setting: one-dimensional data, a two-layer ReLU network with frozen inner weights, SGD on the denoising loss at one small noise level σ (μ = e^(−t), σ = √(1 − e^(−2t))). Result: a minimum that SGD can settle in stably cannot be close to the copying score once the learning rate is large compared with the noise variance; informally, for small σ and η ≳ σ² (Theorem 1, intro). Precisely, Theorem 8 requires η > 2¹²σ²/(μn²Δ), with Δ the smallest gap between training points, and then the excess training risk is bounded below by a quantity growing like σ⁻⁴. Experiments: 20 points in 1 and 10 dimensions (30 runs), 10 points in 2 dimensions, 10 against 400 dimensions; a larger learning rate gives samples further from the training points. Not covered: any training time (only where training ends), sample quality over training ("do not guarantee that a larger learning rate improves the quality"), more than one dimension in theory, the effect of n and d (section 8).
Bearing: H3 and the R2 grid. The threshold scales with σ², so at a fixed learning rate the lowest noise levels are the ones protected from copying; that is a "low noise last" force from the optimiser, separate from both pictures of H3. It also means the learning rate is a variable that can change H3's slope, so it must be held fixed across n when H3 is measured, and reported.

**Farghly, Dupuis, Durmus, Simsekli, "Benign overfitting does not occur in diffusion models" (arXiv 2607.02671, v1 of 2 July 2026).** Read: main text sections 1 to 5 in the first two thirds of the HTML version; proofs not read. Result: if the score-matching training loss is driven close to zero, the learned distribution sits close to the training points, unless n is exponentially large in the data's intrinsic dimension (Theorem 3.1, Remark 3.1; Lemma 3.1 links small train and test losses to the empirical and true densities being close). In a linear random-features model at d, n, p large (section 4), the test loss is U-shaped in width with no second descent, unlike regression, and its excess part grows like a_t⁴/s_t⁴ as the noise goes to zero (eqs. 7, 8). Two things hold overfitting back: training over a range of noise levels acts like a ridge penalty at small t (Lemma 5.1, Proposition 5.1), and under gradient flow the test loss stays bounded up to a training time of order s_t⁻² (Proposition 5.2), so "overfitting and memorization appear later in training". Experiments: CIFAR-10 subsets with a DDPM U-Net, and the linear model.
Bearing: H3. Proposition 5.2 is a fourth published picture: the time before test loss can grow scales like 1/s_t², which is longest at low noise. That is picture A's direction ("low noise last"), as a bound, for a linear model. H1: the ridge-like effect of training across noise levels is a mechanism for smoothing; no family is named.

**Song, Kim, Chen, Du, Kakade, Sitzmann, "Selective underfitting in diffusion models" (arXiv 2510.01378, v1 of 1 October 2025).** Read: main text sections 1 to 5; appendix C.6 (a Gaussian example) not reached. The noisy points seen in training lie in thin shells of radius s_t√d around the scaled training points (the "supervision region", section 3.1, Proposition 3.2); inside them the copying score points to the nearest training point. At sampling time the trajectories leave those shells after the earliest steps (Fig. 1, measured on a large ImageNet model). Larger models fit the copying score better inside the shells and differ from it more outside (Fig. 3); a model whose shells cover far more points than its score targets memorises (Fig. 5). Not covered: training time (model size is varied, not steps); "the mechanism enabling extrapolation remains unclear".
Bearing: H1 and H3 measurement design. Our score errors are averaged over noised fresh points (spec 4.4), which at low noise lie mostly outside the shells, so they measure the extrapolated score, where the window's behaviour is. Errors at noised training points (inside the shells) would measure a different thing and should be reported separately if at all. In d = 8 with n in the thousands the shells overlap far more than for images, so the split may be weak here; not checked.

**Achilli, Ventura, Silvestri, Pham, Raya, Krotov, Lucibello, Ambrogioni, "Losing dimensions: geometric memorization in generative diffusion" (arXiv 2410.08727, October 2024).** Abstract. As data get scarce, memorisation sets in gradually: the number of directions in which samples can vary shrinks, measured from the learned score, with "salient features" collapsing first and finer details later, a phase between generalisation and exact copying. Bearing: H2 (a gradual loss of directions could show as a quality change before copies) and H1 (a smoothing family should be able to express a partial collapse). About data size, not training time, in the abstract.

**Achilli, Benedetti, Biroli, Mézard, "Theory of speciation transitions in diffusion models with general class structure" (arXiv 2602.04404, February 2026).** Abstract. Speciation times for any distribution with well-defined classes, from free-entropy differences between classes; recovers the Gaussian-mixture results and predicts successive speciation times for finer classes. Bearing: R3 (class commitment during generation) and the upper edge of H3's band; no training time.

**Lucibello and Mézard, "The exponential capacity of dense associative memories" (arXiv 2304.14964; Phys. Rev. Lett. 132, 2024).** Abstract. Exact retrieval thresholds for associative memories storing exp(αN) random patterns, Gaussian and spherical. Probably the paper C5 credits for the condensation time of points on a sphere (C5 eq. 47), but that match was not checked against C5's reference list. Bearing: C2 and C5's collapse time, which sets the upper edge of H3's band.

**Raya and Ambrogioni, "Spontaneous symmetry breaking in generative diffusion models" (arXiv 2305.19693, v2 of 26 October 2023).** Abstract. Sampling has a linear phase around a central fixed point and then an attractor phase towards the data, separated by a loss of stability of that point; early sampling steps matter little. Bearing: R3 and the sampler; no training time.

**Sclocchi, Favero, Wyart: "A phase transition in diffusion models reveals the hierarchical nature of data" (arXiv 2402.16991, February 2024)** and **Favero, Sclocchi, Cagnetta, Frossard, Wyart, "How compositional generalization and creativity improve as diffusion models are trained" (arXiv 2502.12089; ICML 2025).** Abstracts. The first: for hierarchical data, high-level features are lost at a sharp threshold noise level while low-level ones fade smoothly. The second: rules of a hierarchical grammar are learned level by level, higher levels needing more data, so samples are coherent up to a length that grows with training time or data size. Bearing: H3 in spirit (different scales learned at different training times), for hierarchical data, which Interlude does not use before Gate G2.

**Not found or not opened.** Achilli et al. "2026" is ambiguous: 2602.04404 is listed above; 2602.00716 (guided diffusion) and 2502.09578 (manifold hypothesis, 2025) exist and were not opened. Sclocchi et al. 2025 may mean 2505.16959 (B2, already read) or 2502.12089 (above).

**Effect on the plan.** None to the hypotheses. For H3, the picture count becomes three sources for "low noise last" (B2, B12 by inference, and Farghly et al. Proposition 5.2 as a bound) against one for "low noise first" (B4 by inference), plus an optimiser effect (Wu et al.) that favours "low noise last" at a fixed learning rate. When H3 is designed, the learning rate must be fixed across n and reported, and the exploration should include at least two learning rates so the optimiser effect can be told apart from the noise-level effect.

## E. Synthesis for the hypotheses

**Update, 14 November.** The second reading pass did not change any Gate G0 verdict. It added four things. (1) Item M1 is now backed by a published formula (Adaloglou et al.). (2) For H3 there are now two published models whose training-time order across noise levels appears to run in opposite directions (B2 appendix E; B4 Theorem 1 as I read its formula), which makes the measurement more worth doing. (3) For R3, Li and Chen's bounds apply at any dimension and suit a laptop better than the large-d thresholds. (4) Two design gaps in the spec: fresh noise versus a fixed noise table (B8), and the caution that the blurred training set may have no training-set-independent regime in high dimension (Biroli and Mézard).

**H1.** Four separate papers now cover parts of it: the family itself and the analogy "width ~ training time" (B7); checkpoint-by-checkpoint fitting of formula scores to a trained network (B6, B5); an exact time-resolved description in one theoretical regime, where the answer is not a blur (B4). No paper read gives, for continuous data with a known true score, a measured law for a smoothing parameter against training time, n and noise level, or tests whether curves for different n collapse. There are now at least four candidate one-parameter families: Gaussian blur of the data (B7 and the spec), smoothing of the score itself (A2), tempered weights (A3), a mixture with K components (B6), plus Chen's direction-aware smoothing (A1).

**H2.** Reported twice independently (B3, B9) and stated to be unexplained by the two groups closest to it (B3 section 3.2, B8 appendix A). Not reported in the one synthetic setting that matches Interlude's (B1 appendix B). One unclaimed candidate cause exists (B4).

**H3.** That intermediate noise levels carry memorisation, and that the band is predictable from the data, is established for trained image models at the end of training (C1, B7). Two formulas make predictions about order in training time at fixed noise level (B2 eq. 18; B1 Theorem 3.2). Nobody in the papers read has measured that order in a setting with exact true and copying scores, or set it beside t_C (C2 eq. 10).

## E2. Read for H1, 27 November

Four readings that part F asked for before H1 was designed. Each was read from the arXiv HTML page; the parts not read are named.

**B4, Latourelle-Vigeant et al., sections 4 and 5 and appendix A (sections 1.2, 2, 3.1 to 3.2 and most proofs not read).** VP noise (footnote 1). Each noise level has its own kernel denoiser trained by gradient flow, with n about equal to d (Assumption 1). Over training time the learned score passes through three phases (section 5): a covariance-smoothing estimate at time of order d; then, from d^(1+c), close to the pure-noise score with small bumps that fit the training points (Theorem 2); then, much later, the copying score (Theorem 3, Proposition 4). One knob describes it: an effective ridge strength κ = d / (training time), which shrinks steadily as training goes on (appendix A). No per-noise-level order of these times is stated. Bearing on H1: a rival to H1(b), whose knob sits still in the window; and a stage that is neither a blur nor a mix of true and copying scores. Its n ≈ d setting is far from ours.

**B6, Wang and Vastola, sections 4.4 and 5 and appendix A.5 in full (appendix D.4.4 onward not read).** The K-component reference is built by mini-batch k-means with a fixed seed, each cluster's own mean and full covariance, weights in proportion to cluster size (A.5); its score is eqs. 7 and 8. The comparison measure is the squared distance between network and reference over the squared size of the network's score (eq. 28); the evaluation points and their number are not stated. Results (section 5, Fig. 12): at high noise every reference ends up close; at low noise the network first approaches the one-Gaussian score, then few-component mixtures, then moves away from them, while approaching the copying score steadily. At small noise more components help up to a point, then the fit worsens (section 4.4). Bearing on H1: fixes how family 4 is built; the network's order "one Gaussian, then a few components, then copying" is a prediction we can test with a known true score.

**Biroli and Mézard, section 3 onward (sections 6.2.1 to 7 only summarised by the reading tool, not used).** For a blurred training set (a kernel density estimate) with n and d both large and (log n)/d fixed, there are three regimes of width, with boundaries h_CLT and h_G (eqs. 26 to 29). The width that minimises KL to the truth lies below h_G, where a few nearest training points dominate (Proposition 13, eq. 47). Worked only for single Gaussian data; mixtures are mentioned as an extension without results (section 3.2). The text has two internal slips about whether h_G rises or falls with (log n)/d (Lemma 5 against section 2.2.1). Bearing on H1: a reference value for the blur width, to be worked out here for d = 8 and checked numerically before use; at d = 8 it is an extrapolation.

**Shen, Hsieh, He, main text (appendices F to H not read).** Data on a compact k-dimensional surface strictly inside the space, with bounded density on it (section 2); VE noise (section 3.1). Under assumed score accuracy, the sampler covers the surface more finely than the training points do (Theorems 2, 3 and 7). The learned small-noise score is a distance-potential class, not a smoothing with one knob (eqs. 19, 20). No training-time result. Bearing on H1: none for full-dimensional blobs; relevant only if shape datasets return.

## F. Still not read

Eleven papers from the first version of this list were opened on 14 November and moved to part D2. What remains:

Not fetched at all: none left. The seven listed here on 14 November were opened on 15 November (part D3). Two related papers turned up then and were not opened: Achilli et al. 2602.00716 and 2502.09578.

Opened but shallow, and worth a proper read before the work they bear on starts.
- Before H1 is designed in detail: done 27 Nov (part E2).
- Before H2: Wang and Pehlevan (what the generated distribution does over training for linear denoisers); Urfin et al. appendices B.3 and B.6; Zhang et al. (probability flow distance) in full.
- Before R2: Bonnaire et al. appendix A; George, Veiga, Macris. (Both read 15 Nov; B1 and D2. Still open: the numbers in the image of Bonnaire et al. Fig. 9.)
- Added 15 Nov from the literature watch. Before any confirmation run: Majhi and Bagchi (arXiv 2610.00251) on null distributions for copy tests. (The other two added that day, 2609.35377 and 2610.11670, were read the same day: B12 and B13.)

Proof appendices have not been read for any paper.

## G. Not confirmed

- That A3 is the "CVPR 2026 paper" meant by the spec. The CVPR listing was seen in search results; the conference page itself was not opened. The spec gives no title to match against.
- The venue and number of seeds for several figures (noted in each entry).

## Sources

- https://arxiv.org/abs/2502.19499
- https://arxiv.org/abs/2505.22841
- https://arxiv.org/abs/2601.19285
- https://arxiv.org/abs/2505.16959
- https://arxiv.org/abs/2605.06077
- https://arxiv.org/abs/2505.17638
- https://arxiv.org/abs/2603.13419
- https://arxiv.org/abs/2412.20292
- https://arxiv.org/abs/2402.18491
- https://arxiv.org/abs/2602.09651
- https://arxiv.org/abs/2609.26392
- https://arxiv.org/abs/2403.01633
- https://arxiv.org/abs/2310.17467
- https://arxiv.org/abs/2608.23938
- https://arxiv.org/abs/2603.03469
- https://arxiv.org/abs/2412.09726
- https://arxiv.org/abs/2602.17846
- https://arxiv.org/abs/2505.20123
- https://arxiv.org/abs/2603.12901
- https://arxiv.org/abs/2505.24769
- https://arxiv.org/abs/2408.05807
- https://arxiv.org/abs/2411.10257
- https://arxiv.org/abs/2310.12395
- https://arxiv.org/abs/2510.02305
- https://arxiv.org/abs/2603.23792
- https://arxiv.org/abs/2503.03206
- https://arxiv.org/abs/2502.00336
- https://arxiv.org/abs/2508.17689
- https://arxiv.org/abs/2507.03756
- https://arxiv.org/abs/2311.13090
- https://arxiv.org/abs/2605.14276
