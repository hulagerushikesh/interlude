# Literature watch

Once a week the research track adds an entry (`docs/TRACKS.md` section 4). Every paper here was read at least to its abstract on arXiv; the depth is stated. A line on bearing is the research track's reading of the abstract, not the paper's own claim, unless it is quoted.

H1 is the smoothing description of the learned score inside the window; H2 is the quality dip before copying; H3 is the order in which noise levels turn sample-specific (`HYPOTHESES.md`).

## Week of 15 November 2026 (first entry; covers 15 September to 14 November 2026)

**Searched 15 Nov**, arXiv full-text search on abstracts, newest first: "diffusion memorization" (50 results), "diffusion models generalization training dynamics" (50), "diffusion speciation phase transition" (5, none new), "smoothed score diffusion generalization" (50). The arXiv API refused requests (rate limit), so the web search page was used. Only the first 100,000 characters of each results page were scanned, about the first 38 results, so some papers will have been missed. Papers already in `RELATED_WORK.md` were left out. Depth for every paper below: abstract only.

**Report to the owner: two papers overlap a hypothesis.**

- **Urfin, Bonnaire, Biroli, Mézard, "First learn, then memorize: the spectral bias of diffusion models" (arXiv 2609.35377, 28 Sep 2026).** The authors of the two-timescales paper. They say the training dynamics of the score are governed by the spectrum of the network's tangent-kernel matrix on the noisy training points, which splits into two groups: large eigenvalues that carry the global shape of the data, and small ones, created by noising each point several times, that set a memorisation time "parametrically larger" in n. Shown in a high-dimensional limit and in trained U-Nets; cutting the matrix at a rank tunes the transition.
  Bearing: the mechanism behind the window, which H1 tries to describe from the outside. It does not, from the abstract, give the score's shape inside the window or say anything about noise-level order (H3) or a dip (H2). Must be read before H1 is designed in detail.
- **Verma et al., "Early signatures of memorization in diffusion models via basin geometry and cyclic denoising" (arXiv 2610.11670, 8 Oct 2026).** Small basins form around training points in the learned landscape before any generated sample is a copy, with an onset that scales like n, the same as the memorisation time. Shown on a Gaussian mixture as well as CelebA and CIFAR-10. Repeated partial noising and denoising pulls training points out of checkpoints whose ordinary samples contain no copies.
  Bearing: H2 prediction P2c (the score leaves the true score before samples land on training points) and H1 (c) (the smoothing parameter leaves its floor at a time proportional to n) both look partly anticipated. Their onset is a different measurement from ours (basin volume and score divergence, not distance to the true or copying score), so the hypotheses are not answered, but the novelty claim must cite this. Must be read before H1 and H2 are designed in detail.

**Other new papers.**

- Wang, Wang, Cai, "Controlling polar exposure to delay memorization in diffusion models" (arXiv 2610.02780, 2 Oct). Fast optimisers shorten the window between good samples and copying; a random-features analysis separates several "memorization clocks"; a controller that switches optimiser part-way widens the useful interval 8× on CIFAR-10 subsets.
  Bearing: H2's grid includes the optimiser; this says the optimiser changes the window's length, which supports keeping both optimisers in the grid.
- Majhi and Bagchi, "The null is the hard part: exact tests for memorization in generative models" (arXiv 2610.00251, 23 Sep). Memorisation audits read scores against thresholds with no null distribution. The paper reports that a standard data-copying test, read against its own null, flags 10 of 24 generators that copy nothing, and proposes permutation tests.
  Bearing: methods, not a hypothesis. Supports measuring the chance baseline (D-013) instead of using a fixed threshold. Worth a check of whether its permutation test should replace the Wilson-interval comparison in D-014 before any confirmation run.
- López Amado, Fumero, Locatello, "From modes to memories: characterizing the scale-space dynamics of diffusion models" (arXiv 2609.39648, 30 Sep). Runs the denoiser at a fixed noise level as a repeated map; a training example's "critical scale" is the largest noise level at which it is still a fixed point. This tracks memorisation from duplication, overfitting and outliers.
  Bearing: H3 in spirit (which noise levels keep examples distinct), but per example and at the end of training, not over training time.
- Sule et al., "Loss curvature as a sampling-free proxy for memorization in diffusion models" (arXiv 2610.19042, 13 Oct). Curvature of the training loss with respect to the input, tracked over training, signals when copying will start.
  Bearing: a possible extra column for the onset of memorisation; no hypothesis.
- Jaziri, Mundt, Humayun, Ramesh, "Spectral signatures of memorization basins in diffusion trajectories" (arXiv 2611.01775, 1 Nov). Entering a memorisation basin shows as one dominant singular direction of the denoiser, both along a sampling path and over training.
  Bearing: weak, for H3 and the onset of memorisation; image models.
- Pai, Stančević, Ma, Ambrogioni, "Information-theoretic scaling laws for generative diffusion training" (arXiv 2610.33337, 23 Oct). A measure of how much samples depend on the particular training set, and two scaling regimes in model and data size.
  Bearing: none directly; about end-of-training size scaling, not training time.
- Brandon, Loureiro, Cayco-Gajic, Pellegrino, "The balance between feature learning and collapse in dynamical systems-based generative models" (arXiv 2611.12156, 9 Nov). Gradient flow written as linear operators; in flow matching, smaller modes take longer to learn, which looks like collapse at a fixed training budget.
  Bearing: weak, for H2: a mixture with unequal weights could show a quality change over training for this reason, which would be a rival cause to rule out.
- Kim and Lee, "Memorization and malign generalization in conditional diffusion models with random features" (arXiv 2610.11288, v2 9 Nov). Losses in a random-features conditional model; wider models predict the conditional mean better but lose within-condition spread.
  Bearing: none; conditional models are out of scope.
- Jing et al., "Valid early detection of memorization in diffusion models" (arXiv 2610.34617, 25 Oct). False-alarm control when testing for copying along the sampling path.
  Bearing: none.

**Follow-up, same day.** Both overlapping papers were then read (main text and the relevant appendices; `RELATED_WORK.md` B12 and B13). Neither answers a hypothesis. Urfin et al. explain the window for frozen noise copies in the lazy regime, and say nothing about the score's shape inside it, a dip, or a measured noise-level order. Verma et al. never compare the learned score with the true or copying score, and on the mixture their early sign leads the first copy by only a little. Verdict unchanged: cite both, change nothing.

**Changes to the plan:** none to the hypotheses, gates or reproductions. Two reading tasks added to `RELATED_WORK.md` part F: the two overlapping papers above, before H1 and H2 are designed in detail. One open methods question noted for before confirmation runs: whether the permutation test of 2610.00251 should replace the interval comparison in D-014.

## Week of 30 December 2026 (covers 15 November to 30 December 2026; the Phase 4 check before the paper's introduction, `PHASE4_PLAN.md` section 4 and D-040's revisit condition)

**Searched 30 Dec**, arXiv search on abstracts, newest first: "diffusion memorization" (50 results, back to 27 Sep), "diffusion training dynamics non-monotonic", "diffusion generalization window training time", "score matching memorization Gaussian mixture", "diffusion overfitting regime sample quality" (25 each, filtered to November and December 2026); two general web searches for a quality dip before copying. Abstracts read for every title that could bear on H1 to H3.

**Report to the owner: one paper overlaps H2. It does not report the H2 result in this form, in the research track's reading; the owner decides (`PHASE4_PLAN.md` section 6).**

- **Noor, Bonnaire, Decelle, Aghanim, "From generalization to memorization: training regimes of diffusion models for scientific datasets" (arXiv 2612.30415, v1 of 18 December 2026).** Read: abstract, introduction, section II.2, the parts of section V on the regimes and the power deficit, and the conclusion (HTML version). U-Nets on dark-matter fields, turbulence fields, Gaussian random fields and CIFAR-10. Four regimes over training: distribution learning, generalization, overfitting, memorization. In the overfitting regime the one-point density narrows and the power spectrum loses power (over 30% at intermediate scales) before any sample counts as memorized; once a large share is memorized, the statistics "return toward those of the training set". A model of a "partial pull" of each sample towards a training sample reproduces the power deficit (section V.2).
  Bearing: H2. This is the same shape as H2 (a) and (b): fidelity worsens before copying shows, then recovers towards the training set as copying grows. It differs in form: summary statistics, not a distance to the true distribution (their Gaussian random fields do have a known spectrum, corrected 30 Dec by the paper's sceptic pass); no copying level in the same distance; no predictions fixed before the runs, one run per dataset; image-sized U-Nets, not a small network on a mixture. Their partial-pull model is the same picture as the limit Interlude already carries ("the rise and the fall may be one copying process", `G2_DECISION.md` section 8), now with a published model behind it. It must be cited in the paper's introduction and limits as independent agreement, and the paper should say H2 adds an exact-floor, pre-registered test in a setting where the true distribution is known, not the first report of the shape.

**Other new papers.**

- 2612.02062, "Yang-Lee zeros in machine learning: speciation and collapse in generative diffusion models" (1 Dec). Collapse onto a training point is a first-order transition along the sampling path, with the exact empirical score. Bearing: none on training time.
- 2611.26797, "Memorization and generalization in generative models: a perspective from energy-based modeling and associative memory" (thesis, 19 Nov). Basins around training points shrink as data grows. Bearing: weak, for the onset of copying (with B13).
- 2612.25919, "Semantic geometries of data via speciation transitions in diffusion models" (16 Dec). Bearing: none.
- 2611.28234, "Learning the projection onto the data support" (20 Nov). A non-diffusion objective that cannot memorize. Bearing: none.
- Merger and Goldt 2505.24769 (B11) has a new version dated 16 December 2026; not re-read.

**Changes to the plan:** none to the findings or hypotheses. The paper cites 2612.30415 in the introduction, the limits and related work. Owner to confirm the framing (independent agreement, not a replication).
