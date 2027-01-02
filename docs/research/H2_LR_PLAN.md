# H2 cause, first training change: does a smaller learning rate shrink the squeeze and the dip?

Research track, 1 January 2027. **Status: approved 1 January 2027, binding (owner: "Approve, start 2 seeds"; D-055).** `configs/h2_lr_half_d16_n192.yaml` was written and pushed before the first run; `interlude plan` on it estimates about 84 minutes a seed. Before approval nothing had been run for this plan. The run-time estimate in section 5 comes from `uv run interlude plan` on a scratch copy of the config (it starts nothing).

Owner, 1 January 2027: "Lay out options", then "Write that plan".

## 1. Why

F-026 to F-033 account for the dip in the samples: from the min to the peak, the network's samples get squeezed across the blob axis; that squeeze carries a large share of W's rise (F-030, F-031); it is the network's own score error, built up along sampling and half in place by middle noise (F-032, F-033). None of that says **why training** produces it. Only changing training can. The sceptic passes also found a trend trap: the squeeze keeps growing after the peak, so it may simply grow with training time rather than belong to the dip.

The **learning rate** is how big a step the network takes at each training update. This plan halves it (6e-3 to 3e-3, nothing else changed) and asks which of two readings holds:

- **Stretch:** training just runs slower. The dip, the squeeze and W's rise arrive later in steps but are the same size at the same stage.
- **Step size matters:** with smaller (less noisy) steps, the squeeze and W's rise at the peak are smaller, or the dip goes away.

It is a settings-only change: no new training code, nothing for the build track.

## 2. The runs

`configs/h2_lr_half_d16_n192.yaml`: cell A's config (`h2_conf_d16_n192.yaml`: d = 16, n = 192, width 128, SGD, momentum 0.95) with the learning rate 0.003 and checkpoints only up to the 405,038 grid centre, labelled exploratory. Seeds 20 to 24, the same as cell A, so each new run has **the same training set, the same starting network and the same noise draws** as its cell A partner; only the step size differs. The checkpoints are cell A's own grid centres from 20,126 to 405,038 (11 centres, five members 1,000 apart each), plus cell A's early checkpoints 1,000 to 15,000 (70 in all). If the learning rate only stretches time by 2, the min, peak and fall (cell A: 20,126, 27,172 to 90,286, about 121,898) move to about 40,000, 55,000 to 180,000 and 245,000, all inside this grid.

Cell B's partner for the confirmation is the same change to `h2_conf_d24_n160.yaml`, written only after step 2.

## 3. The measures

Each run is read with the frozen code: `h2_dense_read.read_cell` (the frozen reader's dip rule and noise spread, unchanged) on the centres 20,126 to 405,038. Cell A is re-read on the same centres and must give the same min and peak as the frozen reader did on its full grid, or the script stops. The fall is the first centre after the peak with copy share at least 0.5, as before. At the min, peak and fall, the five member sets of the new run are redrawn (each must reproduce its stored W and copy share exactly) and their across-axis spread c measured on the non-copies, as in F-026 and F-032; cell A's values come from the stored trace tables.

Per seed, new run against its cell A partner:

- **Dip:** does the new run show a dip by the frozen rule?
- **Rise ratio** = (W(peak) − W(min)) of the new run / the same for cell A, five-member means at each run's own min and peak.
- **Squeeze ratio** = (c(min) − c(peak)) of the new run / the same for cell A, on non-copies.
- **Shift:** how many grid centres later the new run's peak and fall are (a pure stretch by 2 is about 2 to 3 centres, since the grid steps by about 1.35).

~~A seed with no dip at half the learning rate has rise and squeeze ratio 0 for the reading below.~~ **Changed after step 1 (D-056, owner "Yes, change the test"):** the ratios are read at each run's own min and peak whatever the dip rule says; the dip rule is reported only.

**Reading** (by the median ratio over the five seeds, for each ratio): "same" if between 0.75 and 1.33; "smaller" if 0.5 or below; "partly" otherwise (and "larger" above 1.33).

Reported, deciding nothing: W, copy share and c at every centre; both ratios per seed with a standard error from the members; the squeeze ratio at matched steps (the new run at cell A's own min and peak steps) beside the matched-stage one; the stored score errors against the true score at the min and peak of each run, by noise level; the copy share at each run's peak.

## 4. Order

- **Step 0, timing.** The first seed's run prints its own estimate and is watched; if it is more than a quarter slower than section 5's figure, stop and ask before going on.
- **Step 1, exploratory: cell A at half the learning rate**, seeds 20 to 24, then the reading.
- **Step 2, fix the prediction.** From step 1 alone: the category of the squeeze ratio, and the same for the rise ratio, are named. The prediction for cell B is that its median squeeze ratio lies in the same category **and** at least 4 of its 5 seeds lie on the same side of 1 as cell A's median. Before writing it, the research session works out the chance of passing anyway (five seeds redrawn from cell A's, and with each seed's ratio redrawn from its member-level uncertainty) and writes both numbers down. Written into section 6 and pushed, with the cell B config, **before** any cell B run starts.
- **Step 3, confirmation: cell B at half the learning rate** (d = 24, n = 160, seeds 20 to 24, same centres), read once by the rule.

All seeds count. A run that fails or is stopped is recorded as such, never replaced.

## 5. Cost and laptop

| Step | Runs | Time | |
|---|---|---|---|
| 1, cell A at half rate | 5 seeds | `interlude plan`: about 82 minutes a seed | **about 7 hours, plus cooling pauses** |
| 1, reading | 75 sample sets | about 10.5 s a set | about 15 minutes |
| 3, cell B at half rate | 5 seeds | not yet timed; cell B ran about 15% longer than cell A before | **about 8 hours, plus cooling pauses** |

Each seed runs on its own, nice 10, with the heat and load guard as before; memory well under 1 GB. **This is long: step 1 is asked for in parts of at most two seeds (under 3 hours), each with its own yes**, and the laptop gets warm and slow while it runs. Runs are resumable, so a pause for heat, battery below 50% or the owner's other work loses nothing. A new `scripts/h2_lr_read.py` (reading only, importing the frozen readers and `h2_trace.py`'s sampler and measures, which stay unchanged) is written and pushed before the reading, and checked first on cell A alone: it must reproduce cell A's min and peak and the F-032 spreads.

## 6. The prediction for cell B

Written 2 January 2027 from step 1 alone (F-034, exploratory), read as D-056 sets out, before any cell B run. Squeeze ratios (half rate over partner, own min and peak, non-copies): 0.67 ± 0.07, 1.13 ± 0.09, 1.07 ± 0.06, 1.72 ± 0.13, 1.04 ± 0.06; **median 1.07, category "same"**, above 1 in 4 of 5. Rise ratios: 1.23 ± 0.66, 1.43 ± 0.52, 2.04 ± 1.40, 1.09 ± 0.52, 0.87 ± 0.27 (median 1.23, "same"); their standard errors are too large for a rule, so the rise is reported only.

**Prediction for cell B at half the rate** (`configs/h2_lr_half_d24_n160.yaml`, d = 24, n = 160, seeds 20 to 24, partners `configs/h2_conf_d24_n160.yaml`), read once: the median squeeze ratio lies between 0.75 and 1.33 ("same") **and** at least 4 of the 5 squeeze ratios are above 1. The command: `uv run python scripts/h2_lr_read.py configs/h2_lr_half_d24_n160.yaml --partner configs/h2_conf_d24_n160.yaml --trace results/tables/h2/trace_d24_n160.csv --seeds 20 21 22 23 24 --no-zero --rule --category same --side above --out results/tables/h2/lr_half_d24_n160`.

**Chance of passing anyway** (`scripts/h2_lr_prior.py`): **(a) 0.682, (b) 0.487.** So this is a real test: a pass is likely but far from certain, mostly because of the "above 1" condition. A pass would say halving the rate leaves the squeeze the same size in a second cell (a slower clock); a median below 0.75 would say the step size does feed it there.

`interlude plan` on the cell B config: about 116 minutes a seed, so about 10 hours for five; **asked for in parts of at most two seeds**, each with its own yes.

## 7. What this would and would not show

- **Would:** whether the size of SGD's steps feeds the squeeze and W's rise (they shrink at half the rate), or whether training simply runs slower (same size, later). Because each pair shares data, starting network and noise draws, the comparison is paired and its noise small.
- **Would not:** on its own, which mechanism. A smaller rate also changes how far the network moves between checkpoints and how fast it starts to copy; "smaller" points to step noise or overshoot but does not separate them. "Same" rules out step size as the cause and points to what the network learns per unit of training (a next test would then change the loss or the network, which needs build work).
- **Limits that stay:** one data family, SGD with momentum, width 128, one other rate; the dip's stage is read on a grid that steps by about 1.35, so a stretch that is not exactly 2 lands between centres; the fall marks copying onset.

## 8. What would change this plan

- A redrawn set does not reproduce its stored row, or cell A on the shorter centre list gives a different min or peak from the frozen reader: stop and report; nothing is read.
- A half-rate run reaches no fall (copy share below 0.5 at 405,038): it is continued, as cells D and F were (D-030), to the next grid centres with the owner's yes; nothing is read until it has one.
- A half-rate run shows no dip by the frozen rule: that is a result, reported as such, and it counts.
- The owner asks for another rate, another cell, or a different change before step 1: change this file first.

## 9. Result

Step 1 (cell A at half the rate, exploratory): F-034. By section 3's rule no half-rate run has a dip, so every ratio is 0 and the category is "smaller"; but every run has a rise and a fall, and "no dip" comes from the frozen tolerance (three times larger in these runs). Without the zeroing the squeeze ratio's median is 1.07 ("same") and the rise ratio's 1.23. The owner then changed the test (D-056: ratios not zeroed) and section 6 was written from step 1 on that reading.
