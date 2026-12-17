# Analysis plan: confirmation of H2, the dip and the recovery by copying

Research track. Drafted 17 December 2026. **Status: approved 17 December 2026, binding.** The owner replied "Approve and start" to the ask to approve the plan, commit and push it, and then start part A (cell A, about 16 to 19 hours). The pilot and cell B still need their own approval to run. Once the first confirmation run (cell A, seed 20) has started, nothing in sections 1 and 3 to 7 may change (CLAUDE.md, integrity rules; spec section 4.5).

Labels: *(measured)* read by a script from stored runs or given by the planner; *(derived)* worked out here; *(cited)* from a project file; *(decided)* a choice made in this plan.

Words used: **W** is the sliced Wasserstein distance between 10,000 generated samples and 10,000 true draws, so smaller is better. A **dip** is quality getting worse and then better, so W going up and then down. The **copying floor** is the W of the training points themselves, which is what a perfect copier would score. **Copy share** is the fraction of samples that are copies. **ρ** says where the network's score sits between the true score (0) and the copying score (1). A **cell** is one choice of settings, run with five seeds.

---

## 1. What is being tested

H2 (`HYPOTHESES.md`, unchanged): (a) sample quality has a dip during training in a solvable setting; (b) the recovery after it is the network landing on its training points, not a return to good generation.

Two cells *(decided)*, because spec section 4.5 asks for new seeds **and** at least one new n and one new d:

| | d | n | seeds | job |
|---|---|---|---|---|
| **A** | 16 | 192 | 20 to 24 | does the exploratory result repeat on new seeds? |
| **B** | 24 | 160 | 20 to 24 | does it also hold at a d and an n never used in this project? |

Everything else is as in the exploratory cell: two equal blobs at ±(1, …, 1), width 128, full-batch SGD with momentum, the smooth ODE sampler, 10,000 samples.

Why this B: the late rise has been clear at d = 16 and mostly absent at d = 8 *(measured)*, so a larger d is the natural next place. A small n keeps it affordable, because copying starts later in proportion to n (F-002). It is a guess that the effect carries over, which is what makes it a test.

## 2. What was seen before this plan *(stated so that the label is honest)*

Everything here is exploratory. Read by `scripts/h2_confirm_read.py`, the rules of section 5, on stored runs *(measured)*:

| d | n | runs to step | P2a | P2b |
|---|---|---|---|---|
| 16 | 192 | 1,819,061 | **5 of 5** | **4 of 5** |
| 16 | 384 | 302,000 | 0 of 5 | 0 of 5 |
| 16 | 768 | 548,853 | 2 of 5 | 0 of 5 |
| 16 | 1,536 | 998,829 | 2 of 5 | 0 of 5 |
| 8 | 256 | 998,829 | 1 of 5 | 0 of 5 |
| 8 | 512 | 302,000 | 1 of 5 | 0 of 5 |
| 8 | 1,024 | 548,853 | 0 of 5 | 0 of 5 |
| 8 | 2,048 | 998,829 | 2 of 5 | 0 of 5 |

- The rules of section 5 were written after the n = 192 result was seen, and they pass it. So that pass is not evidence for the rules. The other rows show the rules do not pass everything.
- Only the first row was followed to full copying (copy share 0.9), so the other P2b zeros say "not followed far enough", not "wrong".
- At d = 16, n = 384 to 1,536, W was still high when the runs stopped. Those cells are open, not null.
- d = 8, n = 256 was followed to a copy share of 0.85 to 0.88 and shows no dip by these rules. Why it differs from d = 16 is not known.

## 3. Pilot for cell B *(exploratory, never part of the reading)*

One run, seed 100, `configs/h2_pilot_d24_n160.yaml`. It fixes one thing, by a rule set now: **how long cell B's runs are.**
1. Let c be the first grid centre where the pilot's copy share is at least 0.9. Cell B's runs end at the next centre after c. If c is the pilot's last centre, the grid is carried on one step (×1.35).
2. If the pilot never reaches 0.9, no cell B run starts. The plan for B is revised and shown to the owner again.
3. Whether the pilot dips is reported but changes nothing: cell B runs either way, at this d and n.

Cell A needs no pilot, because the exploratory runs already fix its length.

## 4. Runs

- **Cell A:** `configs/h2_conf_d16_n192.yaml`, labelled confirmation. Each seed is trained from scratch to step 2,455,267. That is one grid step past the exploratory runs, because three of those passed 0.9 only at their last centre and one stopped at 0.893.
- **Cell B:** `configs/h2_conf_d24_n160.yaml`, written from the pilot's by rule 1 and shown to the owner before it runs.
- **Checkpoints:** every 1,000 steps to 15,000; groups of five around the R2 grid from 20,126 on; and, new here, every 1,000 from 23,000 to 46,000, where W starts to rise. The extra ones serve P2c only. They are never used as centres for P2a or P2b.
- **Order:** cell A, then the pilot, then cell B. If P2a fails in cell A, the pilot and cell B do not run: the claim has then already failed to repeat.
- A cell is read once, when all five of its seeds are finished. No seed is read on its own.

## 5. Rules *(decided)*

Read by `scripts/h2_confirm_read.py`, from grid centres 20,126 on only, so the early wobble cannot count as a dip.

- **C**: mean W over five checkpoints 1,000 steps apart. **S**: largest minus smallest C over the five seeds, median over the centres. **tol**: the run's own wobble, two standard errors.
- **P2a, one run:** a centre, not after copying saturates, where C is above its earlier minimum by more than S, and later falls by more than the larger of S and tol. This is stricter than the exploratory rule, where the fall had to exceed only tol.
- **P2b, one run**, all three:
  1. the copy share reaches 0.9;
  2. the mean C of the last two centres is within tol of the copying floor;
  3. that same mean is more than tol above the level that perfect samples reach, so it is not a return to good generation.
- **In a cell**, P2a holds if at least 4 of 5 runs meet it, and P2b the same. A run that never reaches 0.9 counts as not meeting P2b.

**Reported, not deciding (P2c, the cause of the rise).** At the first five-checkpoint mean that exceeds the earlier minimum by S, and at the peak: ρ, the copy share minus its chance level, and the distance to the training set. It is not a pass condition because the exploratory runs fit it only in part: at the peak 11 to 24% of samples were already copies *(measured)*.

## 6. Verdicts, fixed now *(decided)*

| cell A | cell B | verdict |
|---|---|---|
| P2a and P2b | P2a and P2b | **H2 (a) and (b) confirmed in kind** for this harness |
| P2a and P2b | either fails | repeats on new seeds in one cell; **not** confirmed in general |
| P2a only | P2a, with or without P2b | the dip is confirmed; its explanation by copying is not |
| P2a only | P2a fails | the dip repeats in one cell only; nothing is confirmed in general |
| P2a fails | not run | **not confirmed**; the exploratory result did not repeat |

Every outcome goes into `FINDINGS.md` as it comes, with all seeds, and has a sceptic pass.

## 7. Missing or broken runs *(decided)*

- A run that stops is resumed from its stored checkpoints. A run that cannot finish is recorded as failed and counts as not meeting P2a or P2b. No seed is replaced or added.
- `h2_confirm_read.py` refuses to read a cell with a missing checkpoint or without five seeds. If a run fails for good, the other seeds are read by the same functions and the count is still out of five.
- The reader, and the two scripts it takes its definitions from (`h2_read_stored.py`, `h2_read_more.py`), are frozen from the start of seed 20.

## 8. Cost and laptop

Planner, 17 December, laptop cool *(measured)*: cell A about 3.1 hours a seed; the pilot about 3.6 hours. Cell B is taken as the pilot's length *(derived, and only known after the pilot)*.

| step | time |
|---|---|
| cell A, 5 seeds | about 15.5 hours |
| pilot | about 3.6 hours |
| cell B, 5 seeds | about 18 hours |
| **all** | **about 37 hours, before cooling pauses** |

- Today's exploratory runs took 90 to 134 minutes a seed against an estimate of 107, because of cooling pauses. So allow up to a quarter more: about 46 hours, or five to six nights.
- One job at a time with the heat, charger and 3 GB guards. Today's runs stayed under 1 GB.
- Asked for in three parts: cell A, the pilot, cell B.

## 9. What this cannot show

- **It does not settle H2's stop condition.** Both cells are outside the agreed grid (d = 8 and 32). A pass answers "does a dip exist in a solvable setting"; the grid search would then need an owner decision, because its purpose was to find such a setting.
- One kind of data, one small network, one optimiser, one sampler. The dip seen on images may have another cause.
- "Settles at the floor" means within the run's own wobble, about 0.03 to 0.04 here. That is small beside the dip (falls of 0.08 to 0.11) but not exact.
- W is one measure of quality.
- It does not explain why d = 8, n = 256 shows no dip.

## 10. Decisions this needs from the owner

1. Approve this plan: the two cells, the rules and the verdict table.
2. Approve cell A's runs, about 15.5 hours plus cooling pauses.
