# U1 derivations

The owner's own work, as written in the session. Notes in square brackets say where hints were given.

## Session 1, 14 November 2026

### 1. Warm-up answers (all correct)

- A flat density on 0 to 2 has height 0.5; P(0.5 ≤ X ≤ 1) = 0.25; a flat density on 0 to 0.5 has height 2. A density can exceed 1, a probability cannot.
- For X flat on 0 to 2, E[X] = 1, found as the area of the triangle under x · 0.5.
- Y = 0 with probability 0.9, 10 with probability 0.1: E[Y] = 1, a value Y never takes. Var(Y) = 9 and standard deviation 3, from the definition.

### 2. Var(X) = E[X²] − μ²

[One hint: expand the square first, before taking the expectation.]

    Var(X) = E[(X − μ)²]
    (X − μ)² = X² − 2μX + μ²
    Var(X) = E[X²] − 2μ·μ + μ² = E[X²] − μ²

Check on Y: E[Y²] = 10, so Var(Y) = 10 − 1 = 9, matching the definition.

### 3. The log of a one-dimensional Gaussian

[The owner asked for the full answer after one hint. Not the owner's own work.]

    log p(x) = log[1/√(2πσ²)] − (x − μ)²/(2σ²)

A downward parabola in x with its peak at x = μ; larger σ² gives a flatter parabola.

### 4. Var(aX + b) = a²·Var(X)

[Two hints: the first line was given; then the squaring and pulling out a² were prompted.]

    Var(aX + b) = E[((aX + b) − (aμ + b))²]
    (aX + b) − (aμ + b) = a(X − μ)
    Var(aX + b) = a²·E[(X − μ)²] = a²·Var(X)
