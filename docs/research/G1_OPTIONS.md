# Gate G1: options after the five-seed reading

Research track, 24 November 2026. Nothing was run to write this note. The numbers in it were already produced by `scripts/r2_slopes.py` and are recorded in `R2_DESIGN.md` ("Gate G1, read on all five seeds"). The owner decides what happens next. This note only lays out the choices.

Labels: *(measured)* means read by a script from stored runs; *(derived)* means worked out here from those numbers or from how a rule works; *(cited)* means taken from the spec or the source paper, with the section given.

---

## 1. Where G1 stands, in plain words

The paper says two things. The point where copying starts moves later in proportion to how much training data there is. The point where the model starts making good new samples does not move at all.

On five seeds, our runs agree with the first claim and mostly agree with the second:

| | Our slope | 95% range | Rule set before the runs | Result |
|---|---|---|---|---|
| Copying clock τ_mem | 1.08 | 1.00 to 1.14 | range above 0.5 | holds |
| Good-samples clock τ_gen | 0.24 | 0.05 to 0.46 | range below 0.5 | holds |
| | | | range includes 0 | **fails** |

All of these numbers are *(measured)*.

**By the rule as written, G1 is not reproduced "in kind".** The miss is on one condition out of three, and the lower end of the range falls only 0.05 short of 0.

What a slope of 0.24 means in practice *(derived)*: going from 256 to 2,048 training points, 8 times the data, the fitted line has τ_gen growing about 8^0.24 ≈ 1.6 times. Seed 4 alone, for example, went from about 1,300 to about 1,900 steps *(measured, bracket middles)*. Over the same stretch τ_mem grows about 8^1.08 ≈ 9.5 times. The good-samples clock does move, but far less than the copying clock.

What the spec says to do *(cited, spec section 6)*: "If it does not within three weeks, the harness is wrong somewhere; fix it before anything else." R2 began on 15 November, so the three weeks run to about 6 December.

## 2. Two things worth knowing before choosing

**a. Our reading rule probably pushes the τ_gen slope upward** *(derived; not yet measured)*. τ_gen is the first group of checkpoints whose quality comes within a tolerance of its settled level. That tolerance is computed from how much quality wobbles between checkpoints, and the wobble is larger when n is small. At seed 4 the tolerance was 0.081, 0.045, 0.040 and 0.025 for n = 256, 512, 1,024 and 2,048 *(measured)*. A wider tolerance is met sooner, so τ_gen is read earlier at small n than at large n. That alone makes the fitted slope come out more positive. This weakness was written down when the rule was agreed (D-023, D-024, "known limit"). Our side readings at half and twice the tolerance cannot test it, because they scale every n by the same factor.

**b. The paper's own claim is read by eye from a figure** *(cited, Bonnaire et al. section 2 and Fig. 9)*. On a log-scale plot, a change of 1.6 times across the whole range of n would be hard to tell from flat. "Does not depend on n" in the paper may therefore be looser than our "the range must include 0" *(derived)*. That makes our result a sharper test than the paper's. It does not change what our rule says.

A known difference also stays on the record: we sample with the smooth ODE, while the source adds randomness at every step *(cited, appendix B)*. Nobody has checked whether this moves τ_gen.

## 3. The options

**Option A. Record the miss honestly and move on to Phase 3, with the caveat in writing.**
- What happens: G1 is marked "not reproduced by the advance rule: τ_mem matches, τ_gen grows weakly (about n^0.24)". R2's note says exactly that. Phase 3 (H1 to H3) starts.
- Cost: none in compute. One new decision entry.
- Risk: it departs from the spec's "fix the harness before anything else". That departure would have to be the owner's explicit choice, recorded in `DECISIONS.md`. It is defensible because τ_mem, the half that tests the harness hardest, matches the source closely (τ_mem/n of about 120 to 205 against about 200).

**Option B. Look for a harness or reading cause first, as the spec asks (recommended).**
- B1, no training (minutes of compute, laptop barely warm): re-read the stored runs of all five seeds with one common tolerance for every n, for example the largest-n tolerance, and report the τ_gen slope beside the official one. This tests point 2a directly. It is a check made after seeing the data, so it is exploratory and **cannot turn G1 into a pass**. It would only tell us whether the miss comes from the reading rule or from the model. It needs a small reader change in `scripts/`, written and tested first.
- B2, needs the build track: a sampler that adds randomness as the source does, to test point 2b's sampler difference. This would be a request in `REQUESTS.md`, then a short run at two values of n. The cost would be estimated by the planner before any ask.
- Then: the owner chooses A or C with the B results in hand.

**Option C. Write a confirmation plan and run it.**
- What happens: following the spec's rule for confirmation *(cited, spec section 4.5)*, a prediction and analysis are written in `ANALYSIS_PLAN.md` before any run, then fresh seeds at a new n and a new d are run, for example d = 16 with n = 256 to 2,048. The τ_gen reading rule would be fixed in advance, perhaps with a common tolerance if B1 supports it.
- Cost: large. One seed of the present design took about 8 hours of laptop time. A confirmation set would be several laptop-days, sized by the planner before asking, and each run would need approval.
- Value: this is the only route to a claim stronger than "exploratory", whichever way it comes out.

**Not offered, and why:**
- Running more seeds of the same setting until the range reaches 0 means stopping when the answer looks good, so the range would no longer mean what it says.
- Loosening the rule now, for example to "below 0.3", would change a prediction after seeing the data (CLAUDE.md, integrity rules).

## 4. Recommendation

Do B1 first. It costs minutes and no training, and it tells us whether the miss is in our ruler or in the model. Mark G1 as not reproduced by the advance rule whatever B1 shows. Then choose between A and C with B1's answer in hand. B2 can wait unless B1 points away from the reading rule.

## 4a. B1, the rule fixed before reading (24 Nov; owner: "Do B1 first")

- Same stored runs, same groups, same settled level P, same D-024 "held for two more groups", same τ_mem. Only the tolerance changes.
- **Main reading:** within each seed, every n uses that seed's n = 2,048 tolerance, the tightest one.
- **Beside it:** within each seed, every n uses the mean of that seed's four tolerances.
- Then the τ_gen slope and the seed bootstrap are worked out exactly as for G1 (`scripts/r2_slopes.py --common-tol`).
- How it will be read: if the τ_gen slope falls clearly towards 0, or its range now includes 0, the miss comes mostly from the reading rule. If it stays near 0.24, the weak growth is in the model's quality curves. Either way this is exploratory and does not change the G1 verdict.

## 4b. B1, results (24 Nov, exploratory; `scripts/r2_slopes.py --early --common-tol`, seeds 0 to 4)

Without the new option the script still gives the official numbers: τ_mem 1.08 (1.00 to 1.14) and τ_gen 0.24 (0.05 to 0.46).

- **Main reading, every n at the n = 2,048 tolerance (0.019 to 0.027 by seed):** no slope can be fitted. At n = 256, three of the five seeds (0, 3 and 4) never come within that tolerance of their settled level for three groups in a row before copying starts ("later than 27,172"). Where a time is found, it is often much later than the official reading, for example 10,000 to 11,000 steps at seed 1, n = 512 and 13,000 to 20,126 at seed 4, n = 512 *(measured)*.
- **Beside it, every n at the mean of the seed's four tolerances (0.036 to 0.059):** τ_gen slope **−0.18** (−0.19 low ends, −0.17 high ends), 95% seed-bootstrap range **−0.38 to −0.04** *(measured)*. Read this way, τ_gen comes slightly *earlier* as n grows, and the range misses 0 on the other side.

What B1 shows:
- **The τ_gen slope is set mostly by how "settled" is defined, not by the model.** The same stored quality curves give +0.24, −0.18, or no slope at all, depending only on the tolerance. Point 2a was right that the rule moves the slope. It moves it further than expected, and in both directions *(derived from the three readings)*.
- **At small n, quality never settles tightly before copying begins.** At n = 256 the quality curve wobbles more than the tightest tolerance, all the way until copying sets in. So "when does quality settle" has no sharp answer there.
- **What holds under every reading:** τ_gen lies roughly between 1,000 and 16,000 steps, always well before τ_mem, and it grows far less than τ_mem. In none of the three readings does τ_gen grow anywhere near in proportion to n *(measured)*.
- **What does not hold:** a claim that τ_gen's slope is exactly 0, or exactly anything. With this ruler our data cannot pin it down.

Consequences for the options:
- G1 by the advance rule is still "not reproduced in kind". B1 cannot change that.
- B1 points to the ruler rather than the model. That makes A (move on, with the caveat that τ_gen's dependence on n is not resolved by our measurement) easier to defend than before.
- If C is chosen, its first job is a τ_gen measurement that does not depend on a tolerance that changes with n, fixed in `ANALYSIS_PLAN.md` before any run. One example would be the step at which a smoothed quality curve first reaches a fixed fraction of the way from its start to its settled level.
- B2, the sampler check, is no longer the first suspect.

## 5. What this note does not settle

- It does not say the paper is wrong. Our τ_gen grows weakly, and the paper's "flat" was judged by eye.
- It does not say our harness is right. Point 2a is an argument, not a measurement, until B1 runs.
- Everything in R2 stays exploratory, whichever option is chosen.

## 6. Choice (24 Nov)

The owner left the choice to the research track ("choose whatever good … we can run big runs at night"). Chosen: **C**, recorded as D-025. The plan is `ANALYSIS_PLAN.md`: a pilot at d = 16, then 20 confirmation runs at n = 192 to 1,536 on seeds 10 to 14, with τ_gen read as the step where quality has made three quarters of its fall, a reading that uses no tolerance (tried on the R2 runs with `scripts/r2_drop_time.py`, exploratory: slope 0.15, range 0.04 to 0.29). G1 by its advance rule stays "not reproduced in kind".
