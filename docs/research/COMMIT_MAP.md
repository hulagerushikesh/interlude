# Commit map: old commit ids to new

On 30 December 2026 the author email on every commit was changed from the owner's personal address to GitHub's private noreply address, before any release (owner: "Replace with noreply"; D-044). Changing the email changes every commit id. Nothing else changed: for each pair below the files, the dates and the message are identical, checked one by one.

The old ids still appear in places written before the change: stored result rows (`git_commit`), `PROGRESS.md`, `FINDINGS.md`, sceptic reports and commit messages. They are left as written. To find the commit an old id means, look it up here.

| Date | Old id | New id | Message |
|---|---|---|---|
| 2026-11-14 | `f94e062` | `863e2d6` | Add project documents and the Phase 0 scaffold |
| 2026-11-14 | `01732e9` | `cba56c7` | Save study unit U1, session 1: derivations, exercises and reading list |
| 2026-11-14 | `fdb1cdc` | `cc58f4a` | Save study unit U1, session 2: work, exercises and a plotting script |
| 2026-11-14 | `6fd894d` | `ace4d0b` | Save study unit U1, session 3: covariance work and where it stopped |
| 2026-11-14 | `93d3a80` | `79e8581` | Add reading material: covariance-matrix primer and a U2 preview |
| 2026-11-14 | `4693f74` | `065334e` | Add the website frame and check it in CI |
| 2026-11-14 | `28d9c77` | `c969be7` | Add sampler, copy test, small network and training-speed measurement |
| 2026-11-15 | `065a35b` | `0b2505e` | Settle copy baseline and training times; write up reproduction R1 |
| 2026-11-15 | `6fd2bcd` | `d58483e` | Fix how the generalisation and memorisation times are read, before R2 |
| 2026-11-15 | `c5092f4` | `85a9292` | Start the literature watch and read the two papers that overlap H1 and H2 |
| 2026-11-15 | `888db2c` | `d9198d3` | Check the low-noise-first reasoning behind H3 against its source |
| 2026-11-15 | `fe291ba` | `147ccf7` | Open the seven never-read papers on the reading list |
| 2026-11-15 | `94bab95` | `ca73cc2` | Propose a staged design for reproduction R2 |
| 2026-11-15 | `7669d09` | `3d880cf` | Match the source paper's network and draw training times over 1,000 DDPM steps |
| 2026-11-15 | `c3542a6` | `11ead65` | Add the training experiment: checkpoints, exact resuming, copy share and baseline |
| 2026-11-15 | `94f56d8` | `599b6f9` | Build the agreed measurements and match the network to the authors' code |
| 2026-11-15 | `26e4ffa` | `d5397ed` | Record the authors'-code check and start of the R2 pilot |
| 2026-11-27 | `0741c60` | `70ae7de` | Average the training loss over coordinates, as the authors' code does |
| 2026-11-27 | `eb6907e` | `81552dc` | Add the R2 exploration: configs, reading scripts and design notes |
| 2026-11-27 | `8210702` | `cd2b27d` | Add confirmation C1: analysis plan, configs, frozen reading and F-002 |
| 2026-11-27 | `1baa1c2` | `d64b141` | Record R2, G1 and C1 decisions and progress; point F-002 at its commits |
| 2026-11-27 | `9895dcf` | `fd09b9a` | Pass F-002 through the sceptic and tighten its wording |
| 2026-12-16 | `a448953` | `01af8ce` | Add the H1 reference scores: smoothed copying, tempered weights, fitted mixture |
| 2026-12-16 | `88d77a7` | `25bf81d` | Add the H1 stage 1 plan, scripts and log for seeds 0 to 4 |
| 2026-12-16 | `2cc7948` | `b8e9122` | Read H1 stage 1 across five seeds and add families 2 and 3 |
| 2026-12-17 | `1a9f264` | `572d25a` | Record the H1 verdict and add the H2 plan with its first reading script |
| 2026-12-17 | `c760254` | `737cb01` | Add Adam, a stochastic sampler, and runs that continue a stored run |
| 2026-12-17 | `c39b8ec` | `3dd0dfa` | Carry the n = 256 runs on to 1M steps and read them for H2 |
| 2026-12-17 | `26e714c` | `3517d0a` | Carry the d = 16, n = 192 runs on to 1.8M steps and read them for H2 |
| 2026-12-17 | `214bcf6` | `f00b03c` | Fix the H2 confirmation plan, its reader and settings before any run |
| 2026-12-18 | `935e458` | `a9dad7f` | Record H2 confirmation cell A: dip and settling at the copying floor hold in 5 of 5 new seeds |
| 2026-12-18 | `19c46cf` | `7ac7f5d` | Record H2 cell B pilot and set cell B's run length by plan rule 1 |
| 2026-12-19 | `3db13b5` | `243322e` | Record H2 cell B: P2a and P2b hold in 5 of 5 at d = 24, n = 160 (F-005) |
| 2026-12-19 | `f3e1bbf` | `44a0782` | Record sceptic pass on F-004 and F-005: H2 (a) and (b) confirmed in kind |
| 2026-12-20 | `7bd7c9e` | `52ea768` | Plan the H2 sampler check: resample stored cell A and B runs with the stochastic sampler |
| 2026-12-20 | `9bae284` | `19991b6` | Record the sampler check runs, its failed read, and the proposed H3 plan |
| 2026-12-20 | `8503e15` | `2616b48` | Read the sampler check: the H2 dip and settling survive a change of sampler |
| 2026-12-20 | `9166042` | `86fbdb1` | H3 step 1 and band diagnosis: rho never passes 1/2 at the low noise levels |
| 2026-12-20 | `4d086cc` | `febcf9b` | R-010: best-Gaussian-fit and pure-noise reference errors on stored checkpoints |
| 2026-12-20 | `783bc5a` | `fd77363` | H3: remeasure stored runs and read where the low-noise score goes |
| 2026-12-20 | `7a7ceb1` | `b2dd2d4` | H3 step 1d: describe the leftover direction (F-011, D-035) |
| 2026-12-21 | `4eee6a7` | `474afba` | H3 step 2 pilots: learning rate and d = 32 (F-012, D-036) |
| 2026-12-21 | `148af4a` | `31c1150` | H3 step 2a continuation: band still unreadable at the smaller rate (F-013, D-037) |
| 2026-12-21 | `da79b86` | `2617d98` | H2 widening plan, Adam pilot result and G2 draft (D-038, F-014) |
| 2026-12-24 | `cd4a779` | `f333d61` | H2 widening cell D: dip and copying end hold at d = 32, n = 128 (F-015, D-038) |
| 2026-12-24 | `0d2888e` | `fef3546` | H2 widening width-256 pilot: cell F runs end at 300,000 (F-016, D-038) |
| 2026-12-29 | `d9b8cc7` | `2ddba59` | H2 widening cell F: at width 256 the dip fails (3 of 5) while the copying end holds, so H2 does not hold under the width change (F-017, D-038) |
| 2026-12-29 | `483445a` | `ee6b52a` | Sceptic pass on H2 widening cells D and F: F-015 passes, F-017 passes with narrower wording |
| 2026-12-29 | `2a23caf` | `3ee8c41` | H2 denser width test: plan, config and reader fixed before any run (D-039) |
| 2026-12-30 | `3729ad7` | `19af1e0` | H2 denser width test: dip at width 256 found in 4 of 5 new seeds on denser centres, so F-017's failure is put down to grid timing (F-018, D-039) |
| 2026-12-30 | `4396688` | `1299228` | Sceptic pass on F-018: passes with changed wording (narrowest seed is 44; result depends on centre placement) |
| 2026-12-30 | `1e5c661` | `e0d2ea3` | Gate G2 passed on H2 (D-040); H3 closed; Phase 4 plan proposed |
| 2026-12-30 | `4cf017e` | `f139f49` | Phase 4 approved (D-041); figures 1 and 2 of H2 drawn by a script that uses the frozen readers |
| 2026-12-30 | `ef5d6fd` | `bf4c2b3` | Sceptic passes S1 and S2: F-001 and F-003 pass with changed wording |
| 2026-12-30 | `fa107c7` | `463caa9` | Sceptic passes S3 and S4: F-006 to F-013 pass (seven with changed wording); H3 status narrowed to fresh points |
| 2026-12-30 | `16ed43f` | `1e7e7b4` | Sceptic pass S5: F-014 and F-016 pass with changed wording; every finding now sceptic-checked |
| 2026-12-30 | `436a4b7` | `7619a99` | Figures 3 to 5: copying against quality, the H1 null, the H3 band, each checked against its finding |
| 2026-12-30 | `e589ad2` | `bfe714f` | Site design accepted for now; draft H2 note for the site; R-011 filed for figures and status |
| 2026-12-30 | `d226c84` | `4aeee55` | Owner accepted the draft H2 note's wording |
| 2026-12-30 | `12289e5` | `df3677b` | Site: figures 1 to 3 on the H2 note, status box up to date, Not testable status (R-011) |
| 2026-12-30 | `b20cd1a` | `86ac1d0` | Literature watch to 30 Dec (Noor et al. overlaps H2); paper first draft, sections 1-5 |
| 2026-12-30 | `2ec155f` | `a137875` | H3 status reads Not testable now the site accepts it; R-012 filed (draft flag, site-style figures) |
| 2026-12-30 | `58f0692` | `108b7b5` | D-042: cite Noor et al. as independent agreement; paper first draft complete |
| 2026-12-30 | `6d7ec27` | `6c6a274` | Paper sceptic pass applied (passes with changed wording, 20 changes) |
| 2026-12-30 | `429f7b6` | `8093dd3` | Owner accepted the checked paper draft |
| 2026-12-30 | `1667d91` | `e40f46d` | README status brought up to date ahead of release; release step 1 prepared |
| 2026-12-30 | `dab557b` | `cfae73b` | Release step 1 deferred by the owner |
| 2026-12-30 | `12f9ec1` | `12116f1` | Site: draft flag for notes and site-styled SVG figures (R-012) |
| 2026-12-30 | `9769b66` | `97bc6eb` | Note captions completed per DESIGN.md after R-012 |
