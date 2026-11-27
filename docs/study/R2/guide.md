# R2 guide: the two training clocks, in order

Reading to help you follow the R2 runs. It takes about 40 minutes and goes in order: each part uses only what came before it. Parts 1 to 3 need no maths. Parts 4 to 7 use the ideas from units U1 to U5, and each part says which unit to look back at. The self-check answers are at the bottom.

Labels:
- *(cited)*: from the source paper, Bonnaire et al., arXiv 2505.17638 v2, with the section given.
- *(measured)*: read by a script in `scripts/` from our stored runs. The full record is in `docs/research/R2_DESIGN.md`.
- *(decided)*: a rule agreed in `docs/DECISIONS.md` before the data it reads.

Last checked against `R2_DESIGN.md`: 24 November 2026, with all five seeds done.

---

## Part 1. The question, in plain words

A diffusion model learns from examples and then makes new ones. It can go wrong in two ways:
- **Too little training:** what it makes is blurry and wrong.
- **Too much training:** it hands back its training examples, copied.

In between there is a stretch where it makes good examples that are genuinely new.

The source paper claims two things about the edges of that stretch *(cited, section 2 and Fig. 9)*:

1. **The "good" clock, τ_gen.** The step at which the model starts making good, new examples does **not** depend on how many training examples n there are.
2. **The "copy" clock, τ_mem.** The step at which it starts copying grows **in proportion** to n. Double the data and copying starts about twice as late.

So more data means a longer safe stretch. That is the paper's explanation of why large models trained on large data mostly don't copy. R2 checks whether this holds on our own code and laptop. Gate G1 is passed if it holds "in kind", meaning the same shape, not the same exact numbers.

## Part 2. What one run does

1. Make n training points from a known pattern (Part 4).
2. Train a small network on them for many steps.
3. Every so often, save a snapshot of the network, called a checkpoint.
4. For each checkpoint, make 10,000 new points and score them twice:
   - **Quality:** how close are they to the true pattern?
   - **Copying:** what share of them sit right on top of a training point?
5. Read off τ_gen (where quality settles) and τ_mem (where copying starts).

## Part 3. Why there are 40 runs

- **Four values of n:** 256, 512, 1,024 and 2,048. You need several n to see whether a time grows with n. Four values spanning a factor of 8 is about the least that shows a slope.
- **Two runs for each n:**
  - The **early run** saves a checkpoint every 200 steps up to step 6,000. It exists because τ_gen turned out to come very early.
  - The **grouped run** goes on until well past copying. That is about a million steps at n = 2,048.
- **Five seeds.** A seed fixes everything random in a run: the starting weights, which training points are drawn and the noise used in training. Five seeds show how much the answer varies by luck.

That gives 4 × 2 × 5 = 40 runs, about 8 hours per seed on the laptop.

## Part 4. The data *(look back at U1: Gaussians in d dimensions, mixtures)*

The data are two round blobs in d = 8 dimensions, equally likely, each with spread 1 in every direction *(cited, eq. 23)*:

  p(x) = ½ · N(+𝟙, I) + ½ · N(−𝟙, I)

Here 𝟙 = (1, 1, …, 1). We know this pattern exactly, so we can check the model against the truth, which you cannot do with photographs.

## Part 5. How the model learns *(look back at U2: noising; U3: the score)*

**Blurring, which is fixed and not learned.** A training point x₀ is shrunk and mixed with noise ε ~ N(0, I):

  xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε,  t = 1, …, 1,000

Here ᾱₜ falls from about 1 to about 0, so by t = 1,000 the point is almost pure noise.

**Learning.** The network ε_θ(xₜ, t) sees the blurred point and guesses the noise that was added. Training reduces the average squared miss:

  L = mean over points, steps and the 8 coordinates of (ε − ε_θ(xₜ, t))²

The word "mean" mattered. Our first version summed over the 8 coordinates instead of averaging. That acts like a learning rate 8 times too big, and the model copied about 6 times too early *(measured; fixed in D-021)*.

**Why this is useful.** A good noise-guesser gives the **score**, the direction that points towards more likely data (U3, Tweedie):

  s(x, t) = −ε_θ(x, t) / √(1 − ᾱₜ)

**The network and optimiser.** These copy the source *(cited, appendix B)*:
- 3 residual blocks, width 128, 102,024 weights.
- Plain gradient descent on all n points at every step, with learning rate 0.006 and momentum 0.95.

## Part 6. Why copying happens at all *(look back at U4: exact scores)*

The model sees only the n training points, never the smooth blobs. The loss is smallest for the score of the **training set itself**: n tiny bumps, one sitting on each training point. Following that score backwards leads straight onto a training point, so a perfect learner of the loss is a perfect copier. Our check R1 showed exactly this with the exact formula.

Early in training, the network can only represent smooth shapes. The nearest smooth shape to n points drawn from two blobs is the two blobs, so it learns those first and makes good new points: that is τ_gen. Fitting n separate bumps takes many more steps, and more steps the more bumps there are. The source's argument gives τ_mem ∝ n / W, where W is the network's width *(cited, appendix B.2)*. So τ_mem grows with n and τ_gen does not.

## Part 7. Making samples and scoring them *(look back at U5: the probability-flow ODE)*

**Sampling.** Start from noise and follow the probability-flow ODE backwards from t = 1,000 to 0:

  dx/dt = f(t) · x − ½ · g(t)² · s(x, t)

This is a smooth path with no extra randomness. The source adds randomness at each step instead *(cited, appendix B)*. That is a known difference, and it is written down.

**Quality: sliced Wasserstein distance W.** Project the 10,000 samples and a fresh set of true points onto many random lines. On each line, compare the two sorted lists of positions. Then average over the lines. Small W means the samples look like the blobs.

**Copying: copy share.** A sample counts as a copy if its nearest training point is less than ⅓ as far away as its second-nearest *(cited, eq. 6)*. The copy share is the fraction of the 10,000 samples that are copies.

## Part 8. Turning curves into two numbers *(decided)*

These rules were written before the data they read, so they cannot be tuned to give the answer we hope for.

**τ_mem (D-014).** The first checkpoint at which the copy share is clearly above chance, and still above it at the next two checkpoints. "Clearly" means that even the low end of its 95% interval is above the high end of chance's interval.

**τ_gen (D-023, D-024).**
- A single checkpoint's W jumps around: neighbouring checkpoints differ by several times the noise of drawing samples *(measured)*. So we average **groups of 5** nearby checkpoints.
- The settled level P is the average quality of the later groups, before copying starts.
- τ_gen is the first group whose average is within a fixed tolerance of P, and stays within it for two more groups.

**Brackets.** Each time is reported as a bracket between two checkpoints, for example (300,000, 405,038], because it happened somewhere in that gap. For fitting, we use the geometric middle of the bracket, √(low × high).

## Part 9. The verdict *(decided)*

If τ = c · n^b, then taking logs gives a straight line:

  log τ = log c + b · log n

The **slope b is the power of n**:
- b ≈ 1 means τ grows in proportion to n. This is the claim for τ_mem.
- b ≈ 0 means τ ignores n. This is the claim for τ_gen.

To get a 95% range for b, we **resample whole seeds** 1,000 times, refit, and keep the middle 95% of the slopes. This is a bootstrap.

**G1 passes "in kind"** if both of these hold:
- the τ_mem range lies above 0.5, and
- the τ_gen range lies below 0.5 **and** includes 0.

## Part 10. Where we are *(measured, all five seeds)*

| Seed | τ_gen slope | τ_mem slope |
|---|---|---|
| 0 | 0.39 | 1.13 |
| 1 | 0.58 | 0.95 |
| 2 | 0.15 | 1.04 |
| 3 | −0.09 | 1.13 |
| 4 | 0.15 | 1.17 |
| **0 to 4 together** | **0.24 (range 0.05 to 0.46)** | **1.08 (range 1.00 to 1.14)** |

What this says:
- **Copying behaves as the paper says.** τ_mem grows in proportion to n, at about 120 to 205 × n steps. The paper's figure, read by eye, shows about 200 × n.
- **Good generation comes very early,** at about 1,000 to 6,000 steps. That is 19 to 270 times earlier than copying, so the safe stretch is wide, and it gets wider as n grows, as the paper says.
- **τ_gen grows much more slowly than n, but it is not flat.** Its range lies below 0.5 but stops short of 0, at 0.05. In our runs τ_gen creeps up roughly like n^0.24.
- **So by the rule written in advance, G1 does not pass "in kind".** It misses on one condition out of three, narrowly. The paper's picture holds for copying and for the wide safe stretch; the claim that τ_gen ignores n is not reproduced exactly.

**What R2 cannot show.** The reading rules for τ_gen were set after seed 0 had been seen, so the whole of R2 is exploratory. A confirmation needs new seeds and a new n or d, with the plan written first (spec section 4.5). R2 is also one small, made-up dataset in 8 dimensions. It says nothing directly about images.

## Part 11. Words used in the runs

| Word | Meaning |
|---|---|
| step | one update of the network's weights |
| checkpoint | a saved copy of the network at one step |
| seed | the number that fixes everything random in a run |
| early run / grouped run | the two runs per n: fine spacing to 6,000 steps, and long runs to past copying |
| τ_gen, τ_mem | the "good" clock and the "copy" clock, in steps |
| bracket | the two checkpoints a time falls between |
| tolerance | how close to the settled level P counts as "settled" |
| slope | the power of n in τ = c · n^b |
| bootstrap | resampling whole seeds to see how much a slope could vary |
| pause guard | a laptop safety check that pauses training while another program is busy |

---

## Self-check

1. Copying starts at about 35,000 steps at n = 256. If τ_mem ∝ n, roughly when should it start at n = 2,048?
2. Why does a model that gets the training loss as low as possible end up a copier?
3. Seed 3's τ_gen slope is −0.09. In words, what does that mean?
4. Why average groups of 5 checkpoints instead of reading single ones?
5. Why is R2 called "exploratory" even if G1 passes?

## Answers

1. 2,048 / 256 = 8, so about 8 × 35,000 ≈ 280,000 steps. The stored runs put it between 300,000 and 405,038 at every seed *(measured)*, which is close.
2. The lowest possible loss is reached by the score of the n training points themselves (Part 6). Following that score leads back onto a training point.
3. For seed 3, τ_gen barely changes as n grows, and even falls a little. That is what the paper predicts.
4. A single checkpoint's quality swings by several times the sampling noise, so one lucky or unlucky checkpoint could set the time. Averaging steadies it.
5. The τ_gen reading rule was chosen after seed 0 had been looked at. A real confirmation needs fresh seeds and a new n or d, with the plan written before the runs.
