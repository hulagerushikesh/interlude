# Analysis plan: widening H2 to more settings

Research track. Drafted 21 December 2026, on the owner's "Yes, write the plan for widening Idea 2". **Status: approved 21 December 2026, binding** (owner: "Approve and run"; D-038). Step 1, the Adam length pilot, approved to run; every later step needs its own approval. Once the first confirmation run of any cell below has started, nothing in sections 1, 3, 5, 6 and 7 may change (CLAUDE.md, integrity rules).

Labels: *(measured)* read by a script from stored runs or given by the planner; *(derived)* worked out here; *(cited)* from a project file; *(decided)* a choice made in this plan. Words as in `H2_CONFIRM_PLAN.md`: **W** is the sliced Wasserstein distance from generated samples to the true distribution (smaller is better); a **dip** is W going up and then down; the **copying floor** is the W of the training points themselves; **copy share** is the fraction of samples that are copies; a **cell** is one choice of settings run with five seeds.

---

## 1. What is being tested

H2 (a) and (b) (`HYPOTHESES.md`, unchanged) were confirmed in kind in two cells, both with width 128, full-batch SGD and the ODE sampler (F-004, F-005, sceptic-passed); the stochastic sampler gave the same reading on the same networks (F-006). The sceptic named the untested settings: optimiser, model size, and the d of H2's own grid (8 and 32).

This plan asks: **does the dip, and its settling at the copying level, hold when one of those settings is changed?** Each new cell changes exactly one thing from a confirmed cell, so a failure points at that thing.

| cell | d | n | width | optimiser | changed from | seeds |
|---|---|---|---|---|---|---|
| **D** | 32 | 128 | 128 | SGD 0.006 | dimension (H2 grid value) | 30 to 34 |
| **E** | 16 | 192 | 128 | Adam 0.001 | optimiser (cell A) | 30 to 34 |
| **F** | 16 | 192 | 256 | SGD 0.006 | width (cell A) | 30 to 34 |

Everything else as in cell A: two equal blobs at ±(1, …, 1), three residual blocks, the ODE sampler, 10,000 samples, the same measures.

Choices *(decided)*:
- **D** uses n = 128 because its length pilot already exists (F-012) and fixes the run length; d = 32 is one of the two values H2's grid names.
- **E**'s learning rate 0.001 is the default of `torch.optim.Adam`, chosen before any Adam run so it cannot be tuned towards a dip. Betas 0.9 and 0.999, also defaults.
- **F** doubles the width, the second width H2's grid asks for.
- **d = 8 is not run again.** The stored d = 8 cells show no dip by these rules (1 of 5 at n = 256, followed to a copy share of 0.85 to 0.88; `H2_CONFIRM_PLAN.md` section 2, exploratory). That is reported as it stands: H2's dip is not seen at d = 8 in this harness.

## 2. What was seen before this plan *(so that the labels are honest)*

- Cell D's pilot (`configs/h3_d32_pilot_n128.yaml`, seed 100, exploratory) was run for H3 and its copy share read in F-012. Its W, read from the stored table while writing this plan and not by the reader: 0.204 at 20,126, rising to 0.311 at 49,530, then falling to 0.179 to 0.189 from 996,829 on *(measured, one run, single checkpoints, no group means)*. So a dip-like shape was seen in the pilot before cell D's prediction was written. As with cell B's pilot, it decides nothing.
- No Adam run and no width-256 run exists in this project.

## 3. Length pilots for cells E and F *(exploratory, never part of a reading)*

One run each, seed 100, 32 checkpoints to 2,453,267 steps: `configs/h2_pilot_adam_d16_n192.yaml` and `configs/h2_pilot_w256_d16_n192.yaml`. Rules *(decided, the same as `H2_CONFIRM_PLAN.md` section 3)*:
1. Let c be the first grid centre where the pilot's copy share is at least 0.9. The cell's runs end at the next centre after c, with its group of five.
2. If the pilot never reaches 0.9 by 2,453,267, that cell does not start; it is reported and shown to the owner again.
3. Whether the pilot dips is reported but changes nothing.

The cell's config is then written from the pilot's with only the name, run kind and checkpoints changed, and shown to the owner before it runs.

## 4. Runs

- **Cell D:** `configs/h2_wide_d32_n128.yaml`, confirmation, written now. Run length by rule 1 from the existing pilot: copy share first reached 0.9 at 1,345,845 (0.914), so runs end at 1,817,061 and its group of five, 119 checkpoints.
- **Cells E and F:** written after their pilots, as in section 3.
- **Checkpoints** for every cell as in cell B: every 1,000 to 15,000; every 1,000 from 23,000 to 46,000 (P2c only, never centres); five 1,000 apart around each grid centre from 20,126 to the run's end.
- A cell is read once, when all five of its seeds are finished. No seed is read on its own.

## 5. Rules and prediction *(decided)*

**Prediction, for each cell separately: P2a holds and P2b holds** (at least 4 of 5 runs each).

Read by the frozen `scripts/h2_confirm_read.py`, unchanged, with `--seeds 30 31 32 33 34`: the same C, S, tol, P2a, P2b and 4-of-5 rule as cells A and B (`H2_CONFIRM_PLAN.md` section 5). P2c is shown and not judged.

## 6. Verdicts, fixed now *(decided)*

Per cell:
- P2a and P2b: **H2 holds under that change.**
- P2a only: the dip holds under that change; its settling at the copying level does not.
- P2a fails: **H2 does not hold under that change.** This is reported as a finding, not a failure of the project: it names a setting that removes the dip.

Overall, over the cells that were run: all pass, "H2 (a) and (b) hold across the changes tested"; some pass, the list of which do and which do not, with no average. Every outcome goes into `FINDINGS.md` with all seeds and has a sceptic pass.

## 7. Missing or broken runs *(decided, as `H2_CONFIRM_PLAN.md` section 7)*

A stopped run is resumed from its stored checkpoints. A run that cannot finish is recorded as failed and counts as not meeting P2a or P2b. No seed is replaced or added. The reader and its two source scripts stay frozen.

## 8. Cost and laptop

Planner, 21 December *(measured)*: cell D about 4.1 hours a seed; Adam pilot about 2.2 hours; width-256 pilot about 3.2 hours. Cells E and F are only known after their pilots; as a rough guide *(derived)*, cell A took about 3.1 hours a seed at width 128, and width 256 roughly doubles the work per step.

| step | planner | with heat pauses (about +30%, from today's runs) |
|---|---|---|
| 1. Adam pilot | 2.2 h | about 3 h |
| 2. Cell D, 5 seeds | 20.5 h | about 27 h |
| 3. Cell E, 5 seeds | known after step 1 | |
| 4. Width-256 pilot | 3.2 h | about 4 h |
| 5. Cell F, 5 seeds | known after step 4 | |

In all, likely **60 to 80 hours of laptop time** over several weeks of nights, each step asked for on its own with its time stated. One job at a time, at nice 10, with the heat, memory (3 GB), battery (pause below 50%) and time guards. Suggested order: the Adam pilot first (cheapest, and it tells whether cell E is affordable), then cell D (ready now), then cell E, then the width pilot and cell F.

## 9. What this cannot show

- One kind of data (two Gaussian blobs), one noise schedule, small networks. It says nothing about image models.
- One Adam learning rate and one larger width; a different value could behave differently.
- The sceptic's open alternative stays open: the rise and fall may be one copying process, not a separate failure that copying repairs.
- W is the only quality measure.

## 10. Decisions this needs from the owner

1. Approve this plan: the three cells, the prediction and the verdicts.
2. Approve step 1, the Adam pilot: about 2.2 hours by the planner, about 3 with heat pauses.
