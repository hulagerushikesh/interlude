# Findings

Every number or figure used in a note, the paper or the site has an entry here. Only findings with status "sceptic-passed" may become "published". Withdrawn findings stay in the file with the reason.

"Replicated" means the recorded command was re-run from a clean checkout and gave the same result.

## Entry format

```
## F-000  Short title
Status: proposed | replicated | sceptic-passed | sceptic-failed | published | withdrawn
Kind: exploratory | confirmation | derivation
Claim: one sentence, with the number, its spread across seeds, and the settings.
Evidence: command, config path, seeds, git commit, script path, output path.
Limits: what this does not show.
Sceptic: verdict, date, reason.
```

## F-001  Exact copying score returns training points; exact true score does not (reproduction R1)
Status: proposed
Kind: exploratory
Claim: Sampling two equal unit-variance blobs at ±(1, …, 1) with the probability-flow ODE, n = 64 training points, 2,000 samples per score, copy test k = 1/3: in d = 8 the copying score gave copy share 1.0000 on all 3 seeds (every sample within 1.2×10⁻⁷ of a training point, all 64 training points reached), while the true score gave 0.0000 to 0.0005, the same as fresh draws from the data (0.0000 to 0.0005). In d = 2 the copying score gave 0.9965 to 1.0000, the true score 0.0785 to 0.0985, and fresh draws 0.0960 to 0.1025, so in 2 dimensions about 1 point in 10 passes the copy test by chance.
Evidence: `uv run python scripts/r1_exact_scores.py run configs/r1.yaml`, then `... table configs/r1.yaml`; seeds 0, 1, 2; run on library code at commit 28d9c77; the script and config were added in the same commit as this entry; output `results/r1/r1/d{2,8}_seed{0,1,2}.json`. Run time 11 s, memory 0.3 GB.
Limits: no trained network, so this checks the formulas and the sampler, not learning. The sampler is the deterministic ODE, not the stochastic one of Bonnaire et al. Small n and three seeds only. In d = 8 the measured chance rate (up to 1 in 2,000) is above the k^d guide (about 1 in 6,600), which is why D-013 measures the baseline instead of using the formula; with 2,000 draws, rates this small are poorly resolved.
Sceptic: not yet.
