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

## Session 2, 14 November 2026

### 1. Conditional probability and Bayes' rule (all correct, no hints)

Bag of 10 balls: 3 red (2 heavy), 7 blue (1 heavy).

    P(heavy | red) = 2/3,  P(heavy | blue) = 1/7
    P(red and heavy) = 0.2,  P(blue and heavy) = 0.1
    P(heavy) = 0.2 + 0.1 = 0.3
    P(red | heavy) = 0.2 / 0.3 = 2/3

### 2. Variance of a two-bump mixture

Weights 1/2 and 1/2, centres −2 and +2, each variance 1.
[Two hints: E[X² | component] = Var + mean² was set up for the +2 bump, then the blanks were laid out.]

    E[X² | each component] = 1 + 4 = 5
    E[X²] = 0.5 × 5 + 0.5 × 5 = 5
    μ = 0, so Var(X) = 5

Spread inside each bump (1) plus spread between bumps (4).
Peaks, mean and the responsibilities at x = 0 were not answered by the owner; given in the session.

### 3. Distance of a typical point from the centre in d dimensions

Each coordinate Gaussian with mean 0, variance 1. [One hint.]

    E[X₁²] = 1
    E[‖X‖²] = d          (linearity)
    typical distance ≈ √d:  √2 in 2 dimensions, 10 in 100 dimensions

Why points avoid the centre in high dimensions (density per unit volume) was given in the session.

### 4. Responsibilities in the two-bump mixture at x = 1

[Two hints, then the owner asked for the full working. Not the owner's own work.]

    claim of +2 bump ∝ exp(−1²/2) = exp(−0.5)
    claim of −2 bump ∝ exp(−3²/2) = exp(−4.5)
    ratio = exp(4) ≈ 54.6
    responsibility of +2 bump = 54.6 / 55.6 ≈ 0.98

### Explain-back

Owner: "the nearer bump has bigger density so it wins."
Correct as far as it goes. Missing: (a) the share is that bump's weight × density divided by the total over all bumps, so it is a fraction, not a winner-takes-all; (b) "by so much" comes from the squared distance inside the exp: distances 1 and 3 become 1 and 9, so the gap grows very fast.

## Session 3, 14 November 2026 (stopped early by the owner)

### 1. Covariance of three small cases (all correct, no hints)

Each outcome equally likely, both means 0.

    Case A: (1, 1), (−1, −1)                    Cov = 1
    Case B: (1, −1), (−1, 1)                    Cov = −1
    Case C: (1, 1), (1, −1), (−1, 1), (−1, −1)  Cov = 0

The picture of each case (line up, line down, square) was given in the session.

### 2. Covariance matrices

[Two hints, then the owner asked for the full answers. Not the owner's own work.]

    case A: [[1, 1], [1, 1]]   case B: [[1, −1], [−1, 1]]   case C: [[1, 0], [0, 1]] = I
    σ²I in 2 dimensions: [[σ², 0], [0, σ²]], a round cloud with equal spread in every direction
    the session 2 script gives each bump Σ = 1·I

### Open when the session stopped

Check question, unanswered (one hint given): Var(X) = 4, Var(Y) = 1, Cov = 0. Write Σ; is the cloud round, stretched or tilted?
No explain-back this session.

### Note for the next session

The owner needed full answers for most matrix questions. Matrix notation may be new; the owner has not yet answered the background question. Start the next session by asking about it, and re-introduce a matrix as "a table of numbers" with more small worked cases before going on.
