# H2 sampler check: does the dip survive a change of sampler?

Status: approved and binding, 20 Dec 2026 (owner: "Yes, push and run"). Committed before the first seed starts.
Owner: "Sampler check, then H3" (20 Dec), choosing this as the next step after F-004 and F-005 were sceptic-passed.

## 1. Why

F-004 and F-005 confirm H2 (a) and (b) in kind, but every sample behind them came from one sampler, the probability-flow ODE. The sceptic pass lists "other sampler" first among the untested checks. D-030 built a stochastic sampler and a way to sample stored runs again without training ("resample"), so this check costs no training.

## 2. What runs

- `configs/h2_samp_d16_n192.yaml` resamples the cell A runs (`configs/h2_conf_d16_n192.yaml`, hash 0641613437d7) and `configs/h2_samp_d24_n160.yaml` resamples the cell B runs (`configs/h2_conf_d24_n160.yaml`, hash 3bc2ed4b5e06), seeds 20 to 24 each.
- Every stored checkpoint (124 and 114), with the stochastic sampler on the same time grid (t from 3.0 to 0.0001, 300 steps), 10,000 samples, the same copy threshold and the same measures. Only the sampler changes; the code refuses to start if anything that shaped training differs.
- The fixtures (reference sets, directions, floor, starting noise) are drawn from the seed as before. The KL is stored as missing with this sampler (D-030).
- Labelled **exploratory**: the ODE result on these networks has been seen. What has not been seen is any stochastic sample from them.
- Planner: about 9 to 11 minutes a seed, about 1.7 hours for all ten before heat pauses. One at a time, 4 threads at low priority, with the usual heat, memory, battery (pause below 50%) and time guards.

## 3. How it is read *(fixed now)*

Each cell is read once, when all five of its seeds are done, by the frozen `scripts/h2_confirm_read.py` (unchanged since 214bcf6), which accepts a resample config:

    uv run python scripts/h2_confirm_read.py configs/h2_samp_d16_n192.yaml --seeds 20 21 22 23 24
    uv run python scripts/h2_confirm_read.py configs/h2_samp_d24_n160.yaml --seeds 20 21 22 23 24

The P2a and P2b rules, S, tol, the copying floor and "holds in a cell" (at least 4 of 5) are exactly those of `H2_CONFIRM_PLAN.md` section 5, applied to the new samples alone.

Also reported, deciding nothing: at each grid centre, the stochastic W minus the ODE W per seed, against the cell's S.

## 4. Prediction and outcomes *(fixed now)*

Prediction: with the stochastic sampler, P2a and P2b both hold in both cells.

| cell A | cell B | what it means |
|---|---|---|
| P2a and P2b | P2a and P2b | the H2 result survives a change of sampler, in both cells (exploratory) |
| either fails | – | the result depends on the sampler in that cell; F-004 / F-005 limits say so |
| – | either fails | as above, for F-005 |

If the two samplers' W differ at the grid centres by more than S in most seeds, D-030's revisit rule applies: Euler-Maruyama as a third check, which needs its own approval.

Every outcome is recorded in `FINDINGS.md` and `PROGRESS.md` with all seeds. No seed is re-run or replaced; a broken run follows `H2_CONFIRM_PLAN.md` section 7.

## 5. What it does not test

Noise schedule, optimiser, model size, data kind and H2's own grid stay untested. One stochastic sampler on one time grid is one alternative, not all samplers.
