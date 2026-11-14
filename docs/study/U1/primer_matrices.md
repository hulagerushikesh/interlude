# Primer: covariance matrices, slowly

Reading for you to go through on your own before U1 session 4. About 15 minutes. Nothing here needs a calculator. Answers to the self-check are at the bottom; try first, then look.

Labels: statements marked *(derived)* follow from the rules you derived in sessions 1 to 3. Statements marked *(checked numerically)* were also confirmed by drawing 200,000 random points on 14 November 2026.

---

## 1. A matrix is a table

For now, a matrix is only a table of numbers with rows and columns. Nothing is being multiplied yet.

A **covariance matrix**, written Σ (capital sigma), is a table with a fixed layout. Each row and each column belongs to one quantity:

|        | X        | Y        |
|--------|----------|----------|
| **X**  | Var(X)   | Cov(X,Y) |
| **Y**  | Cov(X,Y) | Var(Y)   |

To read a slot, go along its row and down its column:

- Row X, column X is "X with itself", which is Var(X). You showed in session 3 that Cov(X, X) = Var(X).
- Row X, column Y is "X with Y", which is Cov(X, Y).
- Row Y, column X is the same number, because multiplying in the other order gives the same product. So the table is **symmetric**: it is a mirror image across the diagonal.

Written without the labels, the same table is

    | Var(X)    Cov(X,Y) |
    | Cov(X,Y)  Var(Y)   |

## 2. What each slot does to the cloud of points

Picture many points drawn from a Gaussian with this Σ.

- **Diagonal slots: the spread along each axis.** Var(X) is how wide the cloud is left to right, and Var(Y) how tall it is up and down. The width you see is the standard deviation, the square root of the variance.
- **Off-diagonal slots: the tilt.** Zero means no tilt. A positive number tilts the cloud up to the right, like your case A. A negative number tilts it down to the right, like case B.

## 3. Four worked examples

**a. Round, size 1.**

    | 1  0 |
    | 0  1 |

Equal spread of 1 in both directions, no tilt: a round cloud. This table is the **identity**, I.

**b. Round, bigger.**

    | 9  0 |
    | 0  9 |

Equal spread, no tilt: still round, but 3 times wider than (a), because √9 = 3. This is 9·I: every slot of I multiplied by 9.

**c. Stretched.** (The open question from session 3.)

    | 4  0 |
    | 0  1 |

Left to right the spread is √4 = 2; up and down it is √1 = 1. No tilt. So the cloud is an ellipse **twice as long left to right as it is tall**. *(checked numerically: standard deviations came out 2.00 and 1.00.)*

**d. Tilted.**

    | 1    0.8 |
    | 0.8  1   |

The same spread on both axes, but a positive covariance: a cigar-shaped cloud leaning up to the right. When X is above its mean, Y usually is too. *(checked numerically: covariance came out 0.80.)*

## 4. Why this project mostly uses the round kind

The noise a diffusion model adds is N(0, σ²I): mean zero, covariance σ²I.

    σ²I = | σ²  0  |
          | 0   σ² |

So the noise is round, the same in every direction, and its coordinates are independent. It has no favourite direction. In d dimensions the table is d by d, with σ² down the diagonal and 0 everywhere else.

This is why, in session 2, the density of a round Gaussian depended only on the distance from the centre, ‖x − μ‖. *(derived)*

The bumps in your mixture script also have covariance 1·I (the line `variance = 1.0`), so each bump is a round cloud. Later units use bumps with other covariances, which is where the off-diagonal slots will matter.

## 5. Self-check

1. Write Σ for Var(X) = 1, Var(Y) = 25, Cov = 0. Describe the cloud.
2. Write 4·I in 3 dimensions.
3. Someone writes the table | 2  1 | / | 3  2 | (top row 2 and 1, bottom row 3 and 2). Why can it not be a covariance matrix?
4. In words, without numbers: what Σ would you expect for adults' height (X) and weight (Y)? Which slots are positive?

---

### Answers

1. | 1 0 | / | 0 25 |. Spread 1 left to right and √25 = 5 up and down, no tilt: a tall ellipse, 5 times taller than it is wide.
2. A 3-by-3 table with 4 in each diagonal slot and 0 in the other six.
3. It is not symmetric: the two off-diagonal slots must both be Cov(X, Y), so they must be equal, but here they are 1 and 3.
4. Both diagonal slots are positive (they are variances, which always are). The off-diagonal slots are positive too, because taller people tend to weigh more. The cloud leans up to the right.
