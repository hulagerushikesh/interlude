"""Gaussian mixtures.

A Gaussian mixture with K components is a recipe for drawing a point: pick
component k with probability w_k, then draw from the Gaussian N(mu_k, Sigma_k).
Here w_k are the weights (non-negative, summing to 1), mu_k the centre of
component k and Sigma_k its covariance matrix (its spread and tilt).
"""

from dataclasses import dataclass

import torch

from interlude.config import MixtureConfig


@dataclass(frozen=True)
class GaussianMixture:
    """Weights w (K,), means mu (K, d) and covariances Sigma (K, d, d), in double precision."""

    weights: torch.Tensor
    means: torch.Tensor
    covariances: torch.Tensor

    def __post_init__(self) -> None:
        for name in ("weights", "means", "covariances"):
            if getattr(self, name).dtype != torch.float64:
                raise TypeError(f"{name} must be float64")
        k = self.weights.shape[0]
        if self.weights.ndim != 1 or k == 0:
            raise ValueError("weights must be a non-empty vector")
        if self.means.ndim != 2 or self.means.shape[0] != k:
            raise ValueError("means must have shape (K, d)")
        d = self.means.shape[1]
        if self.covariances.shape != (k, d, d):
            raise ValueError("covariances must have shape (K, d, d)")
        if (self.weights <= 0).any() or abs(self.weights.sum().item() - 1.0) > 1e-9:
            raise ValueError("weights must be positive and sum to 1")
        if not torch.allclose(self.covariances, self.covariances.transpose(-1, -2)):
            raise ValueError("covariances must be symmetric")
        # Cholesky fails unless every covariance is positive definite, which is
        # exactly the condition for it to be a valid covariance of full rank.
        torch.linalg.cholesky(self.covariances)

    @property
    def components(self) -> int:
        return self.weights.shape[0]

    @property
    def dimension(self) -> int:
        return self.means.shape[1]

    def sample(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw n points. Returns the points (n, d) and the component each came from (n,).

        Uses x = mu_k + L_k eps, where L_k L_k^T = Sigma_k (Cholesky factor) and
        eps is a standard Gaussian vector; then x has covariance Sigma_k.
        """
        if n <= 0:
            raise ValueError("n must be positive")
        labels = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        return self.sample_from(labels, generator), labels

    def sample_equal(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw exactly n / K points from each of the K components, in random order."""
        k = self.components
        if n <= 0 or n % k:
            raise ValueError("n must be a positive multiple of the number of components")
        labels = torch.arange(k).repeat_interleave(n // k)
        labels = labels[torch.randperm(n, generator=generator)]
        return self.sample_from(labels, generator), labels

    def sample_from(self, labels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """One point from component labels[i] for each i: x = mu_k + L_k eps."""
        eps = torch.randn(labels.shape[0], self.dimension, generator=generator, dtype=torch.float64)
        factors = torch.linalg.cholesky(self.covariances)[labels]
        return self.means[labels] + (factors @ eps.unsqueeze(-1)).squeeze(-1)


def mixture_from_config(config: MixtureConfig) -> GaussianMixture:
    """Build a mixture of round Gaussians: Sigma_k = std_k^2 I."""
    means = torch.tensor(config.means, dtype=torch.float64)
    d = means.shape[1]
    stds = torch.tensor(config.stds, dtype=torch.float64)
    covariances = stds.pow(2)[:, None, None] * torch.eye(d, dtype=torch.float64)
    return GaussianMixture(
        weights=torch.tensor(config.weights, dtype=torch.float64),
        means=means,
        covariances=covariances,
    )
