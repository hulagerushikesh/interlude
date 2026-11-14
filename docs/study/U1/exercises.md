# U1 exercises, set 1

Do these before the next session. Write your working, not only the answers. Answers are checked in the session, not written here.

1. **By hand.** A fair six-sided die. Compute E[X²], then the variance using Var(X) = E[X²] − μ². Give the answer as a fraction.

2. **By hand.** X is Gaussian with mean 2 and variance 9. What are the mean and the variance of Y = 3X − 1? Which two results from session 1 did you use?

3. **By hand.** Using your formula for log p(x) of a Gaussian with mean 0 and variance 1, how much smaller is log p(1) than log p(0)? What about log p(2)? The constant C cancels, so no calculator is needed.

4. **Code.** Open a terminal in the `interlude` folder and run:

   ```
   uv run python -c "import numpy as np; x = np.random.default_rng(0).uniform(0, 2, 100_000); print(x.mean(), x.var())"
   ```

   It draws 100,000 numbers spread evenly between 0 and 2 and prints their average and variance. Does the average match the E[X] you found in session 1? The variance printed should be close to 1/3. Change 100_000 to 100 and run it again: what happens, and why?

5. **Explain back.** In three or four sentences of your own: what a density is, why it can be taller than 1, and what the expectation and the variance each tell you.
