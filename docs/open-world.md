# Relaxing the assumptions: open world and time drift

This note covers the two relaxations I have done. The first is the open world, with realistic base rates. The second is time drift. I also explain the Standard model, the overlap check and how seeds work.

All numbers come from `runs/*.json`. `results.md` lists them with their source files.

## 1. Words I use

- **Monitored site.** A site the attacker trained on. Here there are 100.
- **Unmonitored site.** Any other site. The attacker never saw it.
- **Closed world.** Every test trace comes from a monitored site. The attacker only picks which one.
- **Open world.** The user also visits unmonitored sites. The attacker must first decide "is this a monitored site at all?" and only then "which one?".
- **Softmax and confidence.** The model gives one probability per site, and they add up to 1. The largest one is the **confidence**.
- **Threshold (tau).** A cutoff on the confidence. Below tau, I answer "unmonitored".
- **TPR (true positive rate, recall).** Of the monitored visits, the share flagged as monitored.
- **FPR (false positive rate).** Of the unmonitored visits, the share wrongly flagged as monitored.
- **Precision.** Of all alarms, the share that were really monitored visits. An attacker who acts on alarms cares about this one.
- **Base rate.** How common monitored visits are among all visits. I write it as a ratio of unmonitored to monitored visits, so "100:1" means 100 unmonitored visits per monitored one.
- **Relaxation.** I drop one assumption of DF's evaluation and measure again.
- **Drift (time drift).** The web changes over time. A model trained on one crawl meets traces from a later crawl that look different.
- **Standard model.** DF's own open-world method. It adds one output class, "unmonitored", and trains on unmonitored traces too.

## 2. Why precision collapses at a low base rate

DF's open-world test had 9,500 monitored and 20,000 unmonitored traces. That is about 2 unmonitored visits per monitored one. A real user visits many sites and only a few are monitored. The real ratio could be 100:1 or 1000:1.

TPR and FPR are measured inside each group. They do not change when I add more traffic of the other group. Precision mixes the groups, so it does change:

```text
precision = TPR / (TPR + ratio * FPR)        ratio = unmonitored visits per monitored visit
```

The reason is simple. Per monitored visit I expect `TPR` true alarms and `ratio * FPR` false alarms.

Worked example with TPR 95% and FPR 1%:

| unmonitored : monitored | true alarms | false alarms | precision |
|---|---|---|---|
| 1 : 1 | 0.95 | 0.01 | 0.99 |
| 10 : 1 | 0.95 | 0.10 | 0.90 |
| 100 : 1 | 0.95 | 1.00 | 0.49 |
| 1000 : 1 | 0.95 | 10.00 | 0.09 |

At 1000:1 about 91 of 100 alarms are false. The error rate on unmonitored traffic never changed. This is why the DF paper prefers precision-recall curves to ROC curves.

Pseudocode (`precision_at_ratio` in `openworld.py`):

```text
function precision_at_ratio(tpr, fpr, ratio):
    alarms = tpr + ratio * fpr
    if alarms == 0: return NaN
    return tpr / alarms
```

I do not build test sets with a given mix. The pool is much smaller than 1000 times the monitored test set. I measure TPR and FPR once and apply the formula. This is exact in expectation when monitored visits spread evenly over sites and unmonitored visits look like the pool. It is an estimate, not a measurement.

## 3. The threshold rule

I use the closed-world model of `train.py` without retraining. I take the largest softmax probability and compare it with tau.

```mermaid
flowchart TD
    T["Trace x"] --> M["DF closed-world model<br/>100 logits"]
    M --> SM["softmax gives 100 probabilities"]
    SM --> C["conf = largest probability<br/>pred = its site"]
    C --> Q{"conf at least tau?"}
    Q -->|yes| A["Answer: site pred<br/>flagged monitored"]
    Q -->|no| U["Answer: unmonitored<br/>label -1"]
```

Pseudocode (`decide`, `counts`, `rates` in `openworld.py`):

```text
function decide(conf, pred, tau):
    return pred if conf >= tau else UNMONITORED

# on the monitored test traces
TP = number with conf >= tau        FN = the rest
site_ok = number with conf >= tau AND pred == true site
# on the unmonitored test traces
FP = number with conf >= tau        TN = the rest

TPR = TP / (TP + FN)
FPR = FP / (FP + TN)
site_recall = site_ok / (TP + FN)
```

What tau does:

- tau = 0 never rejects. It is the plain closed-world model, and it flags every unmonitored trace (FPR 100%).
- Raising tau lowers FPR. It also lowers TPR, because some real monitored visits get rejected.
- The binary question is "monitored or not?", as in the DF paper (Sec. 5.7, Appendix B.2). `site_recall` is stricter: it also needs the right site.

### How I choose tau

I pick tau on validation data and report on test data. The test set never influences tau.

```text
function pick_tau(conf_mon_valid, conf_unm_valid, target_fpr = 0.01):
    for tau in sorted unique confidences seen on validation:
        if share of unmonitored valid traces with conf >= tau  <=  target_fpr:
            return tau                 # smallest such tau keeps the most TPR
    return largest confidence + 1e-9   # nothing reaches the target
```

The selected tau is very close to 1, about 0.999996 (mean of 3 seeds). The closed-world model is very confident on many unmonitored traces too. Softmax values are float32, so confidences this close to 1 are near the numerical limit. I evaluate at the exact selected value, not a rounded copy. An early run used the rounded 0.999999 and gave TPR 93.6% instead of 92.8%.

Common thresholds fail badly. At tau = 0.99, seed 0 gives FPR 18.7%.

## 4. The evaluation, start to finish

```mermaid
flowchart TD
    W["Weights of seed S"] --> SC
    MON["Monitored traces, seed S split<br/>valid 25,000 and test 25,000"] --> SC["Score every trace<br/>conf, pred"]
    POOL["Pool, 399,989 traces"] --> SP["split_unmonitored seed S<br/>20% valid, 80% test"]
    SP --> SC
    SC --> PT["pick_tau on both valid parts<br/>target FPR 1%"]
    PT --> EV["Evaluate at tau on both test parts"]
    EV --> TB["TPR, FPR, site recall"]
    TB --> PR["Precision at 1:1, 10:1, 100:1, 1000:1"]
    PR --> OUT["results.json, table.md, open_world.png"]
    SC --> SAVE["scores/threshold.npz"]
```

Details:

- Monitored traces come from the closed-world file, validation and test parts. The model trained only on the training part.
- The pool is the whole `tor_open_400000w.npz` by default. `--max-unmonitored N` takes a random sample instead.
- `openworld` refuses weights trained with a different seed than `--seed`. The monitored test set of seed A overlaps the training set of seed B, so a mismatch would leak.
- Fixed taus (0, 0.5, 0.9, 0.99, 0.999) are also reported next to the selected one.

## 5. The Standard model (`standard.py`)

The Standard model has 101 outputs. The 101st is "unmonitored". The network and hyperparameters are the same as in `model.py`. Only the output layer and the training set change.

```mermaid
flowchart LR
    POOL["Pool, 399,989"] --> SPL["split_unmonitored"]
    SPL --> TEST["80% test<br/>same traces as threshold method"]
    SPL --> REST["20% rest"]
    REST --> TRN["8/9 train, 71,109 traces<br/>label 100"]
    REST --> VAL["1/9 valid, 8,889 traces<br/>label 100"]
    MT["Monitored train and valid"] --> TRAIN["Train 101-class DF<br/>keep best validation epoch"]
    TRN --> TRAIN
    VAL --> TRAIN
    TRAIN --> TWO["Two operating points"]
```

I score it at two operating points on the same test traces as the threshold method:

```text
# Operating point 1: arg-max
flagged monitored  iff  argmax over 101 outputs is a site (not class 100)

# Operating point 2: threshold on a site score
site_score(x) = sum of the 100 site probabilities      # equals 1 - P(unmonitored)
tau = pick_tau(site_score on validation, target FPR 1%)
flagged monitored  iff  site_score(x) >= tau
```

Caveat: the Standard model saw 71,109 unmonitored traces in training. The threshold method saw none. The comparison is therefore not fully fair to the threshold method.

## 6. Open-world results (seeds 0, 1, 2, full pool)

Each seed retrains from scratch. The unmonitored test part has 319,991 traces per seed (80% of 399,989). Mean and sample standard deviation (ddof=1):

| Metric | Mean | Std |
|---|---|---|
| Closed-world accuracy | 99.52% | 0.09 pts |
| tau | 0.9999959 | 1.45e-06 |
| TPR | 92.81% | 0.38 pts |
| FPR | 1.04% | 0.04 pts |
| Precision 1:1 | 98.89% | 0.04 pts |
| Precision 10:1 | 89.91% | 0.34 pts |
| Precision 100:1 | 47.13% | 0.94 pts |
| Precision 1000:1 | 8.19% | 0.28 pts |

At a 100:1 base rate fewer than half of the alarms are correct. At 1000:1 only about 1 in 12 is.

The figure `docs/figures/open_world.png` (regenerated from seed 0 on the full pool) shows the same result. The left panel is precision against base rate for each tau, with the Standard model as dashed lines. The right panel is the precision-recall curve for each ratio, with an x at the selected tau. Colors come from the Okabe-Ito palette, and the lines also differ in style, so the figure reads in grayscale. A PDF copy sits beside the PNG.

![precision versus base rate, and precision-recall curves](figures/open_world.png)

The first run of this experiment used 100,000 sampled pool traces and the old weights. It gave tau 0.9999992847, TPR 92.77%, FPR 1.055% and precision 98.9 / 89.8 / 46.8 / 8.1%. The check in `runs/check/` repeats it and matches. The retrained seed 0 differs only because the pool is now 400k, and because GPU runs are not bit-exact (accuracy 99.608% against 99.58% before).

## 7. Time drift (`drift.py`)

The question is how accuracy falls when the test traces come from a later crawl. I use the `tor_time_test*_200w_100tr.npz` files of Rimmer et al. Each holds 200 sites with 100 traces each. 96 of my 100 monitored sites are in them.

```mermaid
flowchart TD
    FILE["tor_time_test file, 200 sites"] --> KEEP["Keep traces of the monitored sites"]
    KEEP --> HASH["Drop traces whose bytes also occur<br/>in the training file"]
    HASH --> SCORE["Score with the threshold model and the Standard model, seeds 0 to 2"]
    SCORE --> ROW["Accuracy and right-site rate per age"]
```

Pseudocode:

```text
seen = set of md5(trace) for every trace of tor_100w_2500tr.npz
for age in [10d, 2w, 4w, 6w]:                    # 3d is excluded, see below
    x, y = traces of that file whose site is monitored
    x, y = traces of (x, y) whose md5 is not in seen
    for seed in 0, 1, 2:
        closed_accuracy = mean(argmax of threshold model == y)
        right_site_above_tau = mean(conf >= tau AND pred == y)
        standard_right_site  = mean(argmax over 101 outputs == y)
    report mean and std over the seeds
```

The age is the file name, counted from the training crawl. I did not verify it independently.

The `3d` file is byte-identical to the training crawl: all 9,600 of its traces also occur in `tor_100w_2500tr.npz`. It is not a later test, so I exclude it. In the other files 120, 95, 87 and 96 traces were exact duplicates, and I dropped them.

| Age | Traces | Closed-world accuracy | Right site above tau | Standard, right site | Standard calls "unmonitored" |
|---|---|---|---|---|---|
| 10 days | 9,480 | 98.77% | 86.56% | 97.45% | 2.1% |
| 2 weeks | 9,505 | 94.54% | 74.12% | 92.45% | 6.6% |
| 4 weeks | 9,513 | 91.78% | 66.94% | 87.57% | 10.8% |
| 6 weeks | 9,321 | 90.59% | 64.95% | 86.59% | 11.2% |

Accuracy falls from 99.5% on the same-crawl test set to about 91% after 6 weeks. The threshold method loses much more than closed-world accuracy shows: only 65% of traces get the right site above tau after 6 weeks. The Standard model degrades a little less. It also starts to call monitored traces "unmonitored", which is a different failure.

Standard deviations are in `results.md`.

## 8. Overlap between the pool and the monitored sites

**Question.** Does the pool contain sites that are also monitored? A pool trace of a monitored site is not truly unmonitored. If the model recognises it, I count a false alarm that is really a right answer.

**What I compared.** The `labels` arrays of both files, after lowercasing and stripping `http(s)://`, `www.` and a trailing `/`. The normalisation changed nothing.

**Finding.** The pool has 399,989 traces and 399,989 distinct site names. 92 of the 100 monitored sites are in the pool, so 92 pool traces (0.023%) are of monitored sites. The 8 missing sites are extratorrent.cc, facebook.com, feedly.com, hola.com, nicovideo.jp, onedio.com, oracle.com and outbrain.com.

I tested the effect on the 100,000-trace sample (seed 0, old weights). In that sample, 23 traces were affected (4 validation, 19 test). `--exclude-overlap` drops them after the sample and split are drawn.

| Pool | Unmonitored test traces | TPR | FPR | False alarms | Precision 100:1 | Precision 1000:1 |
|---|---|---|---|---|---|---|
| All sites | 80,000 | 92.77% | 1.055% | 844 | 46.79% | 8.08% |
| Overlap removed | 79,981 | 92.77% | 1.035% | 828 | 47.26% | 8.22% |

16 of the 19 overlapping test traces had been flagged. The change is small, so I did not rerun the full-pool seeds with it. I do not know whether the pool trace of an overlapping site looks like that site's monitored traces. They come from the same crawl, so I expect it does.

## 9. Seeds, saved scores and regeneration

One `--seed S` controls five things:

1. The monitored 8:1:1 split.
2. The unmonitored 20/80 split (and for Standard, the 8/9 and 1/9 cut of the 20%).
3. The initial weights.
4. The order of training traces in each epoch.
5. The dropout masks.

It does not control the architecture, the hyperparameters, the pool file or GPU nondeterminism. cuDNN can change the last digits of two runs with one seed.

Every stage saves its raw scores. One seed directory holds:

| File | Written by | Content |
|---|---|---|
| `metrics.json`, `train_history.json` | `train` | per-epoch loss and accuracy, timing |
| `openworld/results.json`, `table.md` | `openworld` | rows per tau, counts, precision per ratio |
| `scores/threshold.npz` + `.json` | `openworld` | per trace: label or pool row, prediction, `conf`, `margin`, `lse_gap` |
| `standard/results.json`, `scores/standard.npz` | `standard` | arg-max class, `p_unm`, `site_score`, per split |
| `scores/drift.npz` | `drift` | both models on each time file |

`lse_gap` is `log((1 - conf) / conf)`. It keeps the resolution near 1, where float32 `conf` saturates. The `.json` next to each `.npz` is a manifest with shapes, checksums, seed, git commit and command line.

Rebuild everything from the scores alone, with no GPU, weights or dataset:

```bash
uv run python -m df_repro.regen --run-dir <runs>/seed0                           # one seed
uv run python -m df_repro.regen --runs <runs> --seeds 0 1 2 --report report.html # all
```

`regen` never overwrites stored files. It compares every regenerated number with them and exits with code 1 on a mismatch. Runs made before logging existed are completed with `python -m df_repro.backfill` (one GPU inference pass). Those runs lack train accuracy, learning rate and epoch time, and `train_history.json` says so.

## 10. Limits and loose ends

- Three seeds is a small sample. The standard deviations are rough.
- FPR below about 1e-4 is poorly measured with 320,000 test traces. At 1000:1 the precision estimate is sensitive to that noise.
- tau, the 1% target and the 20/80 split are my choices. The paper tuned thresholds per attack.
- The unmonitored traffic is one visit to each of 399,989 sites. Real users repeat a few popular sites.
- Monitored and unmonitored traces come from the same crawl, which favours the attacker.
- The drift files hold 100 traces per site, and ages come from file names only.
- `docs/c4.html` still shows the repo at commit `f50268a`.
