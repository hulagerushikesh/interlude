# H2 denser width test: is the dip there at width 256 when the centres are dense enough?

Status: **approved and binding** (29 Dec 2026, owner: "Approve and start"; D-039). Written on the owner's "Plan denser width test". Sections 3 to 6 and `scripts/h2_dense_read.py` are frozen from the first run on. Role: research.

## 1. Why

Cell F of `H2_WIDEN_PLAN.md` (width 256) found the dip (P2a) in only 3 of 5 seeds, so by the verdict fixed in advance H2 does not hold under the width change as read on that grid (F-017). The sceptic pass (29 Dec) found the wording "no early dip" too strong: at width 256 training reaches copying about six times sooner (F-016), but the grid centres (20,126, 27,172, 36,686, 49,530, ...) were set for width 128. On the denser checkpoints, which no rule judged, both missed seeds show a short rise that peaks between grid centres (`scripts/h2_dense_look.py`, exploratory). The sceptic's strongest alternative: the dip is present in all five seeds and the grid catches it in only three.

This test asks that question directly, with rules fixed before any run. F-017 and its verdict are not changed whatever this test finds.

## 2. What has already been seen *(stated so the reader can judge)*

- The dense look at seeds 30 to 34 (cells D and F) has been seen: every seed shows a rise on the every-1,000 checkpoints. With overlapping groups of five, 1,000 apart, that look tests about 30 centres per seed, so some rises can be chance; it is a reason for doubt, not evidence.
- So this test uses **new seeds, 40 to 44**, never run, and does not re-read seeds 30 to 34.
- The centres below were chosen after seeing that the missed seeds peaked near 26,000 and 32,000. To keep that from steering the result, they are a plain regular grid (every 5,000 from 10,000), not placed on those steps.

## 3. Runs *(decided)*

- `configs/h2_dense_w256_d16_n192.yaml`, **confirmation**, seeds 40 to 44, each trained from scratch. Training settings are cell F's exactly (d = 16, n = 192, width 256, full-batch SGD learning rate 0.006, momentum 0.95, the same sampler and measures); only the name and the checkpoints differ.
- Checkpoints: every 1,000 from 1,000 to 62,000, then the groups of five around 66,872, 90,286 and 121,898; 77 in all, ending at 123,898.
- Why stop at 123,898: the dip lies before copying saturates; the late lows of the missed cell F seeds were at 90,286 and 121,898, so those centres are kept; copying saturates near 222,201 at this width (F-016), and its end state (P2b) was already found in 5 of 5 (F-017). Stopping early saves about 60% of the training per seed.

## 4. Rules and prediction *(decided)*

Read once, when all five seeds have finished, by `scripts/h2_dense_read.py`, written now, before any run. It is the frozen `h2_confirm_read.py` with one change, the list of centres:

- **Centres:** 10,000 to 60,000 every 5,000, then 66,872, 90,286 and 121,898 (14 centres; the frozen reader used 10 on cell F). Each centre's five checkpoints belong to no other centre, so no two centres share data.
- **Unchanged:** C (mean W over a centre's five checkpoints), tol (the D-023 formula over the whole run), S (median over centres of the seed spread), the peak search and the dip rule (rise > S, fall > the larger of S and tol, not after copying saturates), and 4 of 5 seeds needed.
- **Self-check, already passing:** the script reads cell F (seeds 30 to 34) on cell F's own grid and reproduces the frozen reader's S, rise, fall, tol and P2a for every seed. That shows the code matches; it says nothing about the denser centres.

**Prediction: P2a holds on the denser centres (at least 4 of 5 of seeds 40 to 44).**

## 5. Verdicts *(decided)*

- **4 or 5 of 5:** at width 256 the dip is found when the centres are dense enough for the faster training. F-017's failure is then put down to the grid's timing, and the finding states: dip at width 256 on seeds 40 to 44, copying end at width 256 on seeds 30 to 34 (F-017).
- **3 or fewer:** even on denser centres the dip is found in at most 3 of 5 seeds at width 256. F-017's verdict then stands without the grid-timing doubt, and width 256 is named as a setting where the dip is weak or absent in this harness.
- Either way, the outcome goes into `FINDINGS.md` with every seed, and gets a sceptic pass in a fresh session.

## 6. Missing or broken runs *(as `H2_WIDEN_PLAN.md` section 7)*

A stopped run is resumed in place or carried on exactly by a "continue" run (D-030). A run that cannot finish is recorded as failed and counts as no dip. No seed is replaced or added. `scripts/h2_dense_read.py` is frozen from the first run on.

## 7. Cost and laptop

Planner, 29 Dec *(measured)*: **about 2.7 hours a seed**. Cell F's seeds took about 10 to 15% longer than planned with heat pauses, so likely **about 15 hours for five**, over two to four nights. One seed at a time, at nice 10, with the long-run flag and the usual guards: heat (pause at level 2), the owner's scenelog jobs, memory (3 GB), battery (pause below 50%) and a time limit. Each seed runs longer than 2 hours, so the whole set needs the owner's approval.

## 8. What this does not show

- It tests one width at one learning rate, on one grid choice; another spacing could read differently.
- A pass shows the dip is there at width 256, not why cell F's grid missed it, and not why the dip is weaker at d = 8 (`H2_CONFIRM_PLAN.md` section 2).
- It does not re-test P2b; that rests on F-017.
- More centres give more chances for a chance rise. This is held in check by the same thresholds as before (S and tol) and by non-overlapping groups, but it is not removed.

## 9. Asked of the owner

1. Approve this plan: the runs, the reading script and its centres, the prediction and the verdicts.
2. Approve about 15 hours of laptop time over several nights, one seed at a time, with the guards above.
