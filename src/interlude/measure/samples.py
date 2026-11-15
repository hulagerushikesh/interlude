"""Distances between a set of samples and reference sets (decision D-018).

Sliced Wasserstein distance. Project both sets of points onto a unit
direction u; that gives two lists of numbers. With equal sizes m, the squared
Wasserstein distance between the two lists (power 2) is the mean squared
difference after sorting each list:

    W2^2(u.X, u.Y) = (1/m) sum_j (sorted(u.X)_j - sorted(u.Y)_j)^2.

(Derived here for equal sizes: in one dimension the cheapest way to move one
list onto the other pairs them in sorted order.) The sliced distance averages
this over L directions and takes the square root:

    SW(X, Y) = sqrt( (1/L) sum_l W2^2(u_l.X, u_l.Y) ).

Nearest-neighbour distances. `mean_nearest_distance(X, R)` is the average,
over the points of X, of the Euclidean distance to the nearest point of R.
D-018 uses it for novelty (R = the training set) and fidelity (R = n fresh
draws from the true distribution).
"""

import torch

# Distances are worked out this many samples at a time, so that 10,000
# samples against 4,096 reference points never hold the whole 10,000 x 4,096
# table in memory at once.
CHUNK = 1024


def random_directions(count: int, d: int, generator: torch.Generator) -> torch.Tensor:
    """`count` unit vectors in d dimensions, spread evenly over all directions, (count, d).

    A standard Gaussian vector divided by its length points in an evenly
    random direction, because the Gaussian looks the same from every angle.
    """
    if count < 1 or d < 1:
        raise ValueError("need count >= 1 and d >= 1")
    raw = torch.randn(count, d, generator=generator, dtype=torch.float64)
    return raw / raw.norm(dim=1, keepdim=True)


def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, directions: torch.Tensor) -> float:
    """SW(X, Y) with power 2 over the given unit directions; X and Y have the same size."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("x and y must both be (m, d) with the same m and d")
    if directions.ndim != 2 or directions.shape[1] != x.shape[1]:
        raise ValueError("directions must be (L, d)")
    projected_x = torch.sort(x.to(torch.float64) @ directions.T, dim=0).values
    projected_y = torch.sort(y.to(torch.float64) @ directions.T, dim=0).values
    per_direction = (projected_x - projected_y).pow(2).mean(dim=0)
    return per_direction.mean().sqrt().item()


def mean_nearest_distance(x: torch.Tensor, reference: torch.Tensor) -> float:
    """Average over the rows of x of the Euclidean distance to the nearest row of `reference`."""
    if x.ndim != 2 or reference.ndim != 2 or x.shape[1] != reference.shape[1]:
        raise ValueError("x and reference must be (m, d) and (n, d) with the same d")
    if x.shape[0] == 0 or reference.shape[0] == 0:
        raise ValueError("x and reference must not be empty")
    total = 0.0
    reference = reference.to(torch.float64)
    for chunk in torch.split(x.to(torch.float64), CHUNK):
        total += torch.cdist(chunk, reference).min(dim=1).values.sum().item()
    return total / x.shape[0]
