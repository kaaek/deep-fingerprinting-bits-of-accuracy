# Why the naive attacker has a 23.4% false positive rate against Walkie-Talkie

## Conclusion

The 23.4% is not a bug. The scoring and the pipeline are correct, and I reproduced the number exactly from the saved scores.

It is a real effect of the Walkie-Talkie simulator as built. Each unmonitored trace is molded with a random monitored training trace. The naive attacker has never seen a molded trace, so it reads the monitored decoy inside the molded trace and answers the decoy's site.

The figure is trustworthy as a measurement of this simulator against this attacker. It is not a general statement about Walkie-Talkie. It depends on one design choice of the simulator (all decoys of unmonitored traces are monitored traces), and on the rule that the naive attacker keeps its undefended threshold. I recommend keeping the number and adding a footnote. Details are at the end.

## What I did

I changed nothing in the project, retrained nothing, and used no GPU. I read the code, the saved scores and the results of `projects/df-open-world/runs/v2/defended/`. I wrote scratch scripts in `/tmp/claude-1000/s/542089469858/scratchpad/` (`a1.py` to `a5.py`) and ran them with the project venv in isolated mode (`python -I`). The only model run was a CPU forward pass of the undefended seed 0 Standard model on 3000 traces (`a5.py`).

## Evidence

### 1. The number is computed as intended (no scoring or class-mapping bug)

- `src/df_repro/defresults.py:80` and `:97`: the adaptive attacker picks tau on defended validation traces. The naive attacker uses `t_u[s]`, the threshold picked on undefended validation traces (`ow.pick_threshold` on `seed<s>/scores/standard.npz`). The docstring (lines 9-13) and `report/defenses.md` line 99 say this on purpose: "its false positive rate on defended traces can be far from 1%".
- The class mapping is the same everywhere. `UNM_CLASS = 100` (`standard.py:28`), and the naive and the adaptive models both have 101 outputs. `openworld.answers` and `rates` (`openworld.py:61`, `:78`) are shared by every row.
- I recomputed the rates from `defended/walkietalkie/seed{0,1,2}/scores/standard_naive.npz` (`a1.py`). Test unmonitored false positive rates: 23.98%, 23.33%, 23.01%. Mean 23.44%, which matches `defended.json` (`by_defense.walkietalkie.open.naive.rates.fpr`, values 0.2398, 0.2333, 0.2301). Strict TPR 14.45, 14.26, 14.52%, mean 14.41%. Both match.
- The undefended row recomputes to 1.02, 1.09, 1.10% and the WTF-PAD naive row to 0.09, 0.10, 0.20%, as in the report.

### 2. Unmonitored traces are defended with the same function, but a different decoy

Code path: `defstage.open_sets` (`defstage.py:121-126`) calls `defenses.defend_pool` (`defenses.py:32`), which calls `walkietalkie.defend_pool` (`walkietalkie.py:124`). It uses the same `mold` as the closed world. The difference is the decoy:

| Trace | Molded with |
|---|---|
| Monitored trace of site A | a random trace of the partner site B (`walkietalkie.defend`) |
| Unmonitored trace | a random trace of 5000 monitored training traces (`defenses.defend_pool`, `n_decoy=5000`) |

`mold` takes the larger burst at every position, so the defended trace is a supersequence of the real trace and the decoy. The simulator's own doc says the unmonitored detail is a choice of this project, not of the paper (`walkietalkie.py` header: "it does not fix this detail for our pool").

### 3. Predicted-label distribution (seed 0, `a2.py`)

| Set | Naive model arg-max is "unmonitored" | Answers a site at the undefended threshold |
|---|---|---|
| Undefended unmonitored test | 98.0% | 1.02% |
| WT-defended unmonitored test | 68.0% | 23.98% |
| WT-defended monitored test | 49.2% | 34.0% (14.5% right site) |
| WTF-PAD-defended unmonitored test | 99.7% | 0.09% |

- The 76,721 false alarms of seed 0 are spread over all 100 sites (top 10 sites hold 28.5%). They are not a few "sink" classes.
- They are confident answers. The median log-odds z is 8.6, about p = 0.9998, against a threshold of 1.66. So this is not a threshold-edge effect.
- WTF-PAD is the opposite: the padding makes everything look unmonitored to the naive model, so its false positive rate is near 0 and so is its true positive rate. The two rows differ because the two defenses distort traces differently.

### 4. The false alarms follow the decoy (`a3.py`, `a5.py`)

I rebuilt the decoy of every unmonitored trace from the seeds (`rng [seed,2,3]` picks the 5000 decoy rows, `rng [seed,2,2]` picks one per pool trace, in pool order). I did this for a random 40,000 unmonitored test traces of seed 0.

- Of the false alarms, **81.1%** answer exactly the site of the decoy. Chance is about 1%.
- I checked the rebuild: running the undefended model on 3000 rebuilt molded traces gives the same arg-max as the saved scores for 100% of them (max |dz| = 0.011, float noise from CPU against GPU).
- The decoy traces alone, fed to the undefended model, get the right site 99.7% of the time. The decoys are monitored training traces, and the naive model was trained on them.
- The shorter the real unmonitored trace, the more the decoy dominates the mold. False positive rate by real length of the unmonitored trace: under 500 cells 76%, under 1000 cells 61%, under 2000 cells 43%, 3500 to 5000 cells about 12 to 15%. The mean real length of an unmonitored trace is 2840 cells, and 21% of them are under 1000 cells.
- When the mold equals the decoy exactly (0.44% of traces), the false positive rate is 100%, and every answer is the decoy's site. This is the limit case of the effect.

### 5. Control: change only the decoy (`a5.py`, 3000 unmonitored test traces of seed 0, undefended seed 0 model, undefended threshold)

| Input | False positive rate |
|---|---|
| Molded with a monitored decoy (what the run did) | 23.0% |
| Molded with an unmonitored decoy (control) | 3.1% |
| The same traces, undefended | 2.3% |

The 3000 are the lowest pool indices of the sampled set, so the absolute level is above the 1.0% of the full test set. The comparison between the three rows is on the same traces. Using an unmonitored decoy brings the naive false positive rate back to about the undefended level. So the monitored decoy is the cause.

### 6. The naive row with a fair threshold (`a4.py`)

If the naive attacker retunes only its threshold on defended validation traces (no retraining), its false positive rate is back to about 1% and its strict true positive rate collapses:

| Seed | Naive vs WT: strict TPR at about 1% FPR | FPR |
|---|---|---|
| 0 | 0.28% | 0.84% |
| 1 | 0.10% | 0.94% |
| 2 | 0.73% | 1.17% |

So the naive attacker's confident site answers on molded traces are mostly decoy answers. The 14.41% strict true positive rate and the 23.4% false positive rate are the same behavior seen on the two kinds of trace.

## Why the number is real but needs care

- Real: a Walkie-Talkie user who visits an unmonitored page produces a trace that contains a monitored page. An attacker who does not know the defense and matches on the contents gets many false alarms. This is the mechanism the defense relies on.
- Simulator choice: the decoy of every unmonitored trace is a monitored trace. In the paper's setup the decoy side is a page chosen by their cost model, so the size of the effect (23% against about 3%) belongs to our design, not to Walkie-Talkie in general. In the real defense a decoy that is itself unmonitored would give a different number.
- Metric choice: the naive row is a false positive rate at a fixed, wrongly calibrated threshold. Read alone, "23.4% false positive rate" sounds like a very bad attacker. In fact the naive attacker is just badly calibrated on this defense.
- The decoys are training traces of the naive model. It has memorized them, which probably raises the effect a little. The closed-world monitored traces also use training-split decoys 80% of the time, so I did not try to separate this.
- The same-seed sanity check (section 1) rules out a pipeline fault. The adaptive rows are fine: the adaptive attacker is trained on the same molded unmonitored traces and its threshold is picked on them, so it sits at 1.06% by construction.

## Recommendation

1. **Keep the number, add a footnote.** Nothing needs fixing in code and no rescore is needed. Suggested footnote for the open-world table: "Naive attacker keeps its undefended threshold. Walkie-Talkie molds each unmonitored trace with a random monitored trace, so the naive attacker often answers the decoy's site (81% of its false alarms). With a threshold retuned on defended traces the naive false positive rate is 0.8 to 1.2% and the strict true positive rate 0.1 to 0.7%."
2. **Optional, cheap, no training:** add a "naive, retuned threshold" row (section 6) computed offline from the saved scores. Add a sentence in `docs/defenses.md` that the unmonitored decoy is a monitored trace and that this drives the figure. `defenses.md` line 45 states the choice but not its consequence.
3. **Optional, needs a rerun of the Walkie-Talkie open-world stages (training of the Standard model, hours):** an ablation with unmonitored decoys for unmonitored traces. Section 5 predicts the naive false positive rate would fall to about the undefended level. I did not run this and I do not recommend it unless the write-up needs to claim the effect is independent of this choice.

No captain call is required for this report. Nothing here should ship as a fix.
