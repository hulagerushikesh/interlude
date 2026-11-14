# Preview of U2: how data turns into noise

Reading for later, before the first U2 session. About 20 minutes. This is a preview, not the unit: in the U2 sessions you will derive these results yourself, so read for the ideas and don't worry about doing every step. Answers to the self-check are at the bottom.

Labels: *(derived)* means it follows from rules you have already derived; *(cited)* gives the source and equation number; *(checked numerically)* means confirmed by simulation on 14 November 2026.

---

## 1. The idea in plain words

A diffusion model learns to *undo* a blurring process. The blurring is simple and fixed, with nothing learned: take a data point and, little by little, shrink it toward zero while adding random Gaussian noise. After long enough, every trace of the original point is gone and what is left is pure noise, a round cloud N(0, I).

Generating new data means running this film backwards: start from pure noise and remove the noise step by step. To run it backwards, the model needs the **score** at every stage of the blur. That is unit U3. U2 is only about the forward film: what the data looks like at each moment of the blur.

## 2. One step of blurring

One step takes the current point x and makes a new point:

x_new = √α · x + √(1 − α) · ε

- α (alpha) is a fixed number a little below 1, for example 0.9. It says how much of the old point is kept.
- ε (epsilon) is fresh round Gaussian noise, N(0, I), drawn new for every step.
- √α shrinks the point a little; √(1 − α) sets how much noise is added.

**Why those two square roots?** Suppose x has variance 1 in each coordinate. Using your session 1 rule, Var(aX) = a²·Var(X), and the fact that the variances of independent pieces add:

Var(x_new) = α · 1 + (1 − α) · 1 = 1

The variance stays at 1 at every step, which is why this is called **variance-preserving**. *(derived; "variances of independent pieces add" is cited from Mathematics for Machine Learning, section 6.4.4, and Luo, text after eq. 70)* *(checked numerically: 0.998 from a million draws with α = 0.9.)*

This is the step in Luo, eq. (31). *(cited)*

## 3. Many steps at once

Doing many steps one after another gives the same result as a single, bigger step straight from the start:

x_t = a_t · x₀ + s_t · ε

- x₀ is the original data point and x_t is the point after blurring for a time t.
- a_t is how much of the original survives; s_t is how much noise there is.
- ε is again round Gaussian noise.

Luo derives this from the one-step rule in eqs. (61) to (70). *(cited)* In this project time runs continuously, and the two numbers are

a_t = e^(−t),  s_t = √(1 − e^(−2t))

This is the schedule the project's code uses (decision D-009). Some values: *(checked numerically)*

| time t | a_t (data left) | s_t (noise) |
|---|---|---|
| 0 | 1.000 | 0.000 |
| 0.1 | 0.905 | 0.426 |
| 0.5 | 0.607 | 0.795 |
| 1 | 0.368 | 0.930 |
| 3 | 0.050 | 0.999 |

Notice that a_t² + s_t² = 1 at every time, which is the same variance-preserving property. *(derived: e^(−2t) + 1 − e^(−2t) = 1)*

## 4. One data point, blurred

Fix one data point x₀. Then x_t = a_t x₀ + s_t ε is a fixed number plus a scaled round Gaussian. By your two session 1 rules (linearity of the mean, and Var(aX + b) = a² Var(X)):

given x₀, x_t is Gaussian with mean a_t x₀ and covariance s_t² I *(derived)*

In words: a round cloud whose centre slides from x₀ toward 0 while its width grows from 0 toward 1.

## 5. A whole mixture, blurred

Now let x₀ come from your two-bump mixture: weights ½ and ½, centres −2 and +2, variance 1. Each bump is blurred on its own, so the blurred data is again a two-bump mixture, with *(derived)*

- each centre moved to a_t · μ_k (the bumps slide toward 0), and
- each bump's variance changed to a_t² · 1 + s_t² (shrunk, then widened by the noise).

At t = 1 the centres are at ±0.736 and each bump has variance 1. The two bumps have slid most of the way into each other, and the whole mixture's variance has fallen from 5 to about 1.54. *(checked numerically: centres ±0.736 and ±0.737, bump variances 0.997, whole variance 1.540 against 1.541 predicted.)* By t = 3 the bumps sit at ±0.10 and are hard to tell apart from one round cloud.

## 6. Why this matters for the project

Treat the **training set** itself as a mixture: one bump of zero width on each training point. Blur it, and every training point becomes a small round cloud N(a_t xᵢ, s_t² I). At large t these clouds overlap into one smooth shape; at small t they are separate spikes on the training points.

A model that learns this blurred training set *exactly* has learned the **copying** solution, the one that snaps samples onto training points. Your responsibilities from session 2 decide which spike a point is pulled toward. The project asks what a trained network has learned in between the smooth shape and the spikes. Units U3 and U4 build that up.

## 7. Self-check

1. With α = 0.81, how much is the point shrunk in one step (√α), and how much noise is added (√(1 − α))?
2. At t = 0.5, a data point sits at x₀ = 4 (one dimension). What are the mean and the variance of x_t?
3. Why does x_t lose all memory of x₀ when t is large? Use the table.
4. In section 5, why did the whole mixture's variance fall from 5 to about 1.5, while each bump's variance stayed at 1?

---

### Answers

1. √0.81 = 0.9 kept; √0.19 ≈ 0.436 of noise.
2. Mean a_t · 4 = 0.607 × 4 ≈ 2.43. Variance s_t² = 0.795² ≈ 0.632, which equals 1 − e^(−1).
3. a_t goes to 0, so the a_t x₀ term vanishes, and s_t goes to 1, so what is left is pure N(0, 1) noise whatever x₀ was.
4. Each bump's variance is a_t² · 1 + s_t² = 1, since a_t² + s_t² = 1. But the bumps' centres slid from ±2 to ±0.736, so the spread *between* bumps fell from 2² = 4 to 0.736² ≈ 0.54. Total ≈ 1 + 0.54.
