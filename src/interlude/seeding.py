"""All randomness in the project starts here.

A run has one integer seed. Each use of randomness (drawing the training set,
drawing evaluation points, ...) gets its own random stream derived from that
seed and a short name. Two uses never share a stream, so adding a new use
later does not change the numbers an existing use produces.
"""

import hashlib

import torch


def generator_for(seed: int, purpose: str) -> torch.Generator:
    """Return a random stream fixed by (seed, purpose).

    The stream's internal seed is the first 8 bytes of SHA-256("seed:purpose"),
    reduced to the range PyTorch accepts.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    digest = hashlib.sha256(f"{seed}:{purpose}".encode()).digest()
    generator = torch.Generator()
    generator.manual_seed(int.from_bytes(digest[:8], "big") % (2**63 - 1))
    return generator
