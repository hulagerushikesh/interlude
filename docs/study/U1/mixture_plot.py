"""U1 exercise: draw points from a two-bump mixture in 2 dimensions and plot them.

Run from the interlude folder:
    uv run python docs/study/U1/mixture_plot.py

It saves a picture next to this file, mixture.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)  # the seed: same numbers every run

n = 1000  # how many points to draw
weights = [0.5, 0.5]  # chance of picking each bump
centres = np.array([[-2.0, 0.0], [2.0, 0.0]])  # where each bump sits
variance = 1.0  # spread of each bump, the same in every direction

# Step 1 of the recipe: pick a bump for every point.
which = rng.choice(len(weights), size=n, p=weights)

# Step 2: draw from that bump's bell curve (centre + noise of the right spread).
points = centres[which] + np.sqrt(variance) * rng.standard_normal((n, 2))

plt.figure(figsize=(5, 5))
plt.scatter(points[:, 0], points[:, 1], s=4, c=which, cmap="coolwarm")
plt.gca().set_aspect("equal")
plt.title(f"{n} points from a two-bump mixture")
out = Path(__file__).with_name("mixture.png")
plt.savefig(out, dpi=120)
print("saved", out)
print("average of the points:", points.mean(axis=0))
