# Plan: hypothesis H2, does sample quality dip before copying, and why

Research track. Drafted 16 December 2026, after H1 closed (D-029). **Status: step 1 may run (it trains nothing); steps 2 to 4 need the owner's approval, with their cost.** The owner asked to "start the H2 runs once the plan is pushed".

Labels as in `ANALYSIS_PLAN.md`: *(measured)* read by a script or given by the planner; *(derived)* worked out here; *(cited)* from a paper or a project file with the section given; *(decided)* a choice made in this plan.

---

## 1. The question in plain words

Train a small network to generate samples and check their quality as training goes on. Quality improves quickly. Much later the network starts copying its training points. Marion and Wu saw something odd in between on images: quality got worse for a while and then better again (cited, B3 section 3.2). Nobody has explained it. The one synthetic study like ours reports no such dip (cited, B1 appendix B, Fig. 9).

H2 (`HYPOTHESES.md`, unchanged by this plan) says:
- (a) the dip exists for Gaussian mixtures in some setting;
- (b) the recovery after it is not a return to good generation. It is the network landing on its training points.

Why (b) could look like recovery: a training set of n points is itself a decent picture of the true distribution. A network that copies perfectly therefore scores as well as the training set does. That score can be worked out in advance without any network. Below it is called the **copying floor**.

Terms:
- **W**: the sliced Wasserstein distance between 10,000 generated samples and 10,000 true draws. Smaller is better.
- **Dip**: quality getting worse, so W going *up*, and then W coming down again.
- **Cell**: one choice of every setting, run with five seeds.
- **ρ**: where the network's score sits between the true score (0) and the copying score (1).

## 2. What we already have, and what has been seen *(stated so that the labels are honest)*

- Stored with curves of W: R2 (d = 8, n = 256 to 2,048, seeds 0 to 4) and C1 (d = 16, n = 192 to 1,536, seeds 10 to 14), all with width 128, SGD with momentum, and the smooth ODE sampler. 40 runs.
- Seen already: in the C1 pilot (seed 100) W reached about 0.11 near 10,000 steps and drifted up to about 0.20 by 90,000 (cited, `ANALYSIS_PLAN.md` section 2). So a rise was known before this plan. Whether W comes back down has not been read.
- C1 was a confirmation of F-002. Reading its W curves for H2 is a new, exploratory use and does not touch F-002.

So everything in steps 1 to 3 is exploratory. A positive result needs its own confirmation plan with new seeds.

## 3. The fixed grid *(cited, H2 stop condition; the open choices are decided here)*

The stop condition names d in {8, 32}, four n, two widths, SGD with momentum and Adam, ODE and stochastic samplers, five seeds each. Filled in:
- n = 256, 512, 1,024, 2,048, as in R2.
- Widths 64 and 128. Width 256 would cost about 1.7 to 4 times as much as width 128 at d = 8 *(measured, planner)*.
- One learning rate per optimiser, fixed across n. SGD keeps 0.006. Adam's is set once, from a short check, before any Adam run is read for H2.

That is 64 cells. The 4 cells with d = 8, width 128, SGD and the ODE sampler are already stored. The stochastic sampler can be applied to stored checkpoints, so it needs sampling but no training.

C1 (d = 16) is outside this grid. It is read beside it and does not count towards the stop condition.

## 4. Step 1: read the stored runs *(no training, a few minutes)*

`scripts/h2_read_stored.py`, with its rules written before it is first run:
- **Quality curve.** W averaged over groups of five neighbouring checkpoints (C), as in D-023.
- **Dip in one run.** A group centre, not after copying saturates (copy share 0.9), where C is above its earlier lowest value by more than S, and later falls by more than the run's own wobble (two standard errors). S is the spread between the five seeds: largest minus smallest, median over the centres.
- **P2a holds in a cell** if at least 4 of its 5 runs dip *(cited, P2a)*. A stricter version, where the fall must also exceed S, is printed beside it.
- **P2b.** W of 10,000 points taken evenly from each training set: the copying floor. It is printed beside the run's last quality and copy share. A run that has not saturated cannot test P2b and is reported as such.
- **P2c.** ρ and the copy share at the earlier minimum and at the peak.

What each outcome means:
- **A rise with no fall while copying is unfinished** is not a dip and not a null. It says those runs stop too early, and step 2 goes there first.
- **A dip in 4 of 5 seeds** anywhere: go to P2b and P2c in that cell before training anything new.
- **No rise:** go to step 2 in the grid's order.

## 5. Step 2: what must be built and read first

- **Build, a request to the build track (R-009; done 17 Dec, D-030):** Adam as a second optimiser, with exact resuming; a stochastic sampler, checked against the exact true score as the ODE sampler was; a way to continue a stored run past its last checkpoint under a new run id, because some stored runs may stop before copying saturates.
- **Reading, named before H2 in `RELATED_WORK.md` part F:** Wang and Pehlevan; Urfin et al. appendices B.3 and B.6; Zhang et al. in full. Nothing in step 1 depends on them.

## 6. Step 3: the training grid, cheapest first *(needs approval, one seed at a time)*

Planner estimates per seed, with the R2 checkpoint layout *(measured 16 Dec while other light work ran, so rough; Adam is assumed to cost the same as SGD)*:

| d | width | n = 256 | 512 | 1,024 | 2,048 | one seed |
|---|---|---|---|---|---|---|
| 8 | 64 | 0.5 h | 0.8 h | 1.8 h | 2.0 h | 5.1 h |
| 8 | 128 | 0.8 h | 1.1 h | 1.6 h | 3.0 h | 6.5 h (stored for SGD) |
| 32 | 64 | 1.1 h | 1.4 h | 1.9 h | 3.4 h | 7.7 h |
| 32 | 128 | 4.2 h | 3.5 h | 2.9 h | 4.7 h | 15.3 h |

- All five seeds *(derived)*: about 141 hours for the missing SGD cells and about 173 for Adam, so about 310 hours, or 39 nights of 8 hours. Stochastic sampling comes on top and has not been timed.
- **A cell stops early once two of its seeds show no dip,** because 4 of 5 is then out of reach. Both seeds are reported. If no cell dips, this leaves two seeds per cell, about 125 hours. This is a change of effort, not of the rule, but the stop condition says "five seeds each", so the owner must agree to it.
- Order: d = 8 width 64, then Adam at d = 8, then d = 32.
- Each job is asked for with its time. One at a time, with C1's pause, memory and heat guards.

## 7. Step 4: if a dip is found, find the cause

In the cell with the clearest dip:
1. P2b against the copying floor, with copying followed until it saturates.
2. P2c over the whole rise, by noise level.
3. Change one thing at a time (sampler, optimiser, width), as spec section 3 asks.

One rival cause to keep in view (cited, B4): in one theory the network passes through a stage that makes neither true nor copied samples. That would show as a rise in W while the copy share is still at chance.

## 8. Stop conditions *(cited, `HYPOTHESES.md` H2)*

- If no cell of the grid satisfies P2a, report the null with the grid.
- Four weeks of effort is the upper bound (spec section 3).

## 9. What this cannot show

- One kind of data and small networks. A null here would not contradict the dip seen on images.
- W is one measure of quality. A dip in it could be missed by others, and the reverse.
- Taking the largest rise over many centres favours finding one. The seed spread and the 4-of-5 rule guard against that; a confirmation on new seeds is the real test.

## 10. Decisions this needs from the owner

1. Accept R-009 (build).
2. The two-seed early stop in section 6.
3. Each training job, with its time, when it is ready.
