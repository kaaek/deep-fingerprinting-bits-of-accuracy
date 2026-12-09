# What survives of Deep Fingerprinting when I relax its test assumptions

This is my EECE 635 course project. I reproduce the Deep Fingerprinting (DF) attack, I test it under three relaxed assumptions, and I measure how many bits it leaks about the visited site. This report collects everything I have done so far in one place.

**Where the numbers come from.** Every number is read from a results file or from an existing doc. The accuracy, open-world, drift and Drift90 numbers come from `docs/results.md`, which cites `runs/*.json`. The leakage numbers come from `runs/leakage.json`, the file that `docs/leakage.md` is written from. The project's own `runs/` folder lacks that file, so I read it from `/home/khalil/Data/firstmate/data/df-leakage-metrics/runs/`. I checked the headline values against `leakage.json`, `crossdata.json`, `multiseed.json` and `drift.json` with a script. Unless I say otherwise, values are means over seeds 0, 1 and 2.

## 1. The question

DF reports 98.3% accuracy. It gets that number in a friendly setting. Every test visit is to a site the attacker trained on, and the test traffic comes from the same crawl as the training traffic.

I ask how the number changes when I remove these favours one at a time. I call each removal a **relaxation**. I did three:

1. **Open world.** The user also visits sites the attacker never saw. Those visits are far more common than the monitored ones.
2. **Time drift.** I test on traces collected 10 days to 6 weeks after the training crawl.
3. **Cross-crawl.** I test the same models on a different Tor crawl (NetCLR Drift90), with no retraining.

I also looked at which sites carry the errors. That is not a relaxation, because it only reads the saved scores. Last, I connect the results to the course: I ask how many bits the traces leak, and not only how often DF is right.

## 2. DF and the closed-world reproduction

### 2.1 The attack

A website fingerprinting attacker watches the encrypted traffic between a Tor user and the entry relay. The attacker cannot read the content. One page load is one **trace**, and DF keeps only the direction of each packet (+1 outgoing, -1 incoming). Each trace is cut or padded to 5,000 cells.

A CNN maps the trace to one of N sites. It has four convolution blocks (32, 64, 128 and 256 filters), two fully connected layers and one output per site. It trains with cross-entropy, the Adamax optimizer, a learning rate of 0.002, a batch of 128 and 30 epochs. The stage-by-stage description is in `docs/df-notes.md`.

### 2.2 Data

DF's own dataset is no longer downloadable. I use the public KU Leuven (AWF) dataset of Rimmer et al. instead.

| | DF paper | This project |
|---|---|---|
| Sites | 95 | 100 |
| Traces per site | 1,000 | about 2,500 |
| Total traces | 95,000 | 249,983 |
| Split | 8:1:1 | 199,983 / 25,000 / 25,000 |

The crawls, the site lists and the Tor Browser versions differ. So the two accuracies are close but they are not the same experiment.

### 2.3 Result

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| Closed-world test accuracy | 99.61% | 99.43% | 99.52% | 99.52% ± 0.09 pts |

The DF paper reports 98.3%. My number is higher, but I do not read that as "better than the paper". I train on 2,000 traces per site and the paper used 800. My split is also random over one pool, so near-duplicate loads can fall on both sides. I did not test whether these explain the gap.

Each seed trained from scratch, and each run took about 75 minutes on an RTX 3050 Laptop GPU. I use the final-epoch weights, so the test set does not influence any choice.

## 3. Relaxation 1: open world

### 3.1 Method

I use the closed-world weights with no retraining. The rule is simple. If the largest softmax probability is below a threshold tau, I answer "unmonitored". I pick tau on validation data as the smallest value with a validation false positive rate (FPR) of at most 1%. I report on test data: 25,000 monitored traces and 319,991 unmonitored traces per seed. The unmonitored traces come from a pool of 399,989 traces, one per site.

I also trained DF's own open-world model, which I call the Standard model. It is the same network with 101 outputs, and the extra output means "unmonitored". It saw 71,109 unmonitored traces in training, and the threshold method saw none.

### 3.2 Base rate and precision

TPR and FPR are measured inside each group, so adding more traffic of the other group does not change them. Precision mixes the groups, so it does change:

```text
precision = TPR / (TPR + ratio * FPR)      ratio = unmonitored visits per monitored visit
```

I do not build test sets with these ratios. I measure TPR and FPR once and apply the formula, so the 100:1 and 1000:1 values are estimates.

| Method | TPR | FPR | Precision 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|---|---|---|
| Threshold, tau for 1% validation FPR | 92.8% | 1.04% | 98.9% | 89.9% | 47.1% | 8.2% |
| Standard, arg-max | 99.4% | 2.01% | 98.0% | 83.2% | 33.1% | 4.7% |
| Standard, tau for 1% validation FPR | 99.1% | 1.03% | 99.0% | 90.5% | 49.0% | 8.8% |

![Open-world result](figures/open_world.png)

*Figure 1. Precision against base rate (left) and precision against recall (right), seed 0 on the full pool. Dashed lines are the Standard model.*

### 3.3 What I read from it

At a 1% false positive rate the attack looks strong. The threshold method keeps a TPR of 92.8%. But at 100:1 fewer than half of the alarms are correct, and at 1000:1 about 1 in 12 is.

A common cutoff such as 0.99 does not help. On seed 0 it still flags 18.72% of unmonitored traces. Only a tau very close to 1 brings the FPR down to 1%. The selected tau is about 0.999996.

The Standard model flags almost every monitored visit at arg-max. It also raises about twice as many false alarms as the threshold method. With its own tau for 1% FPR its precision is slightly higher than the threshold method. I keep in mind that it saw unmonitored traces in training.

92 of the 100 monitored sites also appear in the pool. On the old 100,000-trace run this changed the false alarms by 16 out of 844 (FPR 1.055% against 1.035%). I ignore it.

## 4. Relaxation 2: time drift

### 4.1 Method

The test files are `tor_time_test{10d,2w,4w,6w}_200w_100tr.npz`, from later crawls. I keep the traces of the monitored sites, which are 96 of the 100. The age is the file name, counted from the training crawl.

The 3-day file is byte-identical to the training crawl. All 9,600 of its traces occur in the training file, so I exclude it. In the other files I dropped 120, 95, 87 and 96 traces that were exact duplicates of training traces.

### 4.2 Result

| Age | Traces | Closed-world accuracy | Right site above tau | Standard, right site (arg-max) | Standard calls "unmonitored" |
|---|---|---|---|---|---|
| 10 days | 9,480 | 98.77% ± 0.16 | 86.56% ± 0.98 | 97.45% ± 0.39 | 2.12% ± 0.37 |
| 2 weeks | 9,505 | 94.54% ± 0.47 | 74.12% ± 1.08 | 92.45% ± 0.56 | 6.59% ± 0.47 |
| 4 weeks | 9,513 | 91.78% ± 0.25 | 66.94% ± 1.47 | 87.57% ± 0.49 | 10.77% ± 0.94 |
| 6 weeks | 9,321 | 90.59% ± 0.39 | 64.95% ± 1.93 | 86.59% ± 0.76 | 11.16% ± 0.98 |

"Right site above tau" counts a trace only when its confidence is at least tau and its predicted site is correct.

![Accuracy under drift](figures/drift_accuracy.png)

*Figure 2. Accuracy against the age of the test traces (mean of 3 seeds).*

### 4.3 What I read from it

Closed-world accuracy falls from 99.5% to 90.6% after 6 weeks. The threshold method loses much more, because the model also gets less sure. After 6 weeks only 65% of the traces get the right site above tau.

The Standard model degrades a little less. But it calls 11% of the monitored traces "unmonitored" at 4 and 6 weeks. This is a test on traces at most 6 weeks old, so it says little about longer gaps.

## 5. Relaxation 3: another crawl (Drift90)

### 5.1 Method

I test the same trained models on the NetCLR "Drift90" crawl (Bahramali, Bozorgi, Houmansadr, CCS 2023). I do no retraining and no fitting. The file has 93 sites, and 57 of them are among my 100 monitored sites, matched by name. I keep their traces and drop the rest.

The file has two test sets that I keep apart. Per the NetCLR paper, "superior" traces come from fast downloads (at least 40 kB/s) and "inferior" ones from slower downloads.

| Test set | Traces in file | Traces kept (57 shared sites) |
|---|---|---|
| Superior | 21,430 | 15,382 |
| Inferior | 6,882 | 5,450 |

### 5.2 Result

| Test set | 100 classes | 57 shared classes only | Predicted a site not in Drift90 | Mean max softmax | Right site above tau |
|---|---|---|---|---|---|
| Superior | 2.32% ± 0.13 pts | 2.97% ± 0.07 pts | 28.3% ± 4.4 pts | 0.64 ± 0.05 | 0.00% |
| Inferior | 1.85% ± 0.39 pts | 2.98% ± 0.41 pts | 41.4% ± 2.4 pts | 0.60 ± 0.05 | 0.00% |

"57 shared classes only" takes the arg-max over the logits of the 57 shared classes and ignores the other 43. Chance is 1% over 100 classes and about 1.8% over 57.

![Accuracy on the same crawl, 6 weeks later and on Drift90](figures/crossdata_accuracy.png)

*Figure 3. Accuracy on the AWF test split, on AWF traces 6 weeks later and on Drift90 (mean of 3 seeds, bars show one standard deviation).*

On superior traces 30 of 57 sites score exactly 0%, and only 3 sites reach 10%. The best sites are amazon.com (36.8%), exoclick.com (34.8%) and zippyshare.com (21.9%).

### 5.3 What I read from it

The models do not transfer. Accuracy is within about 1 point of chance on superior traces. Using only the shared logits helps by about one point, so the loss is not only the 43 missing classes. The mean max softmax is still about 0.6, so the confidence does not warn about the errors.

I cannot say why. The crawls are more than 5 years apart. The browser changed from Tor Browser 6.5 to 11.0.10. Drift90 also estimates cells from TLS record lengths, so the traces look different at the cell level. I cannot separate these causes. This is a cross-crawl test and not a larger time-drift test. A fair control would train on Drift90 and test on AWF, and I did not run it.

## 6. Per-site analysis

I ask whether the decoder is about equally accurate on all 100 sites, or whether a few sites carry most of the errors. I answer it offline from the saved scores, so no model and no GPU is involved. The "worst k sites" are the k sites with the most errors in that seed. The "chance" value is the share I would get if the same number of errors fell on random sites. Errors are rare, so even random errors pile up a little, and chance is the fair comparison.

### 6.1 Closed world

| | Mean ± std over seeds |
|---|---|
| Errors (of 25,000) | 120 ± 22.5 |
| Sites with at least one error | 57.3 ± 5.5 |
| Share of errors from the worst 5 sites | 35.4% ± 1.5 pts (chance 16.1%) |
| Share of errors from the worst 10 sites | 47.2% ± 0.6 pts (chance 28.3%) |

The errors are concentrated, but not wildly. 96 of the 100 sites have a mean recall of at least 99%.

One pair stands out. The decoder calls dictionary.com "thesaurus.com" 18, 32 and 28 times in seeds 0, 1 and 2. That is 22% of all errors on average. The reverse mistake is rarer (4, 6 and 3 times). Mean recall of dictionary.com is 89.60% ± 2.88 pts.

Only the top two sites repeat across seeds. The sites in the worst 10 of all three seeds are dictionary.com and thesaurus.com. The Spearman correlation of per-site error counts between two seeds is 0.15, 0.02 and 0.16. So I trust the dictionary and thesaurus finding and I do not trust the order of the other sites.

### 6.2 Open world, threshold method

| | Mean ± std over seeds | Chance |
|---|---|---|
| Misses from the worst 5 sites | 29.1% ± 4.1 pts | 7.5% |
| False alarms from the worst 5 sites | 54.7% ± 3.4 pts | 6.8% |
| False alarms from the worst 10 sites | 72.2% ± 1.9 pts | 13.1% |

False alarms are much more concentrated than closed-world errors. One site, abs-cbn.com, takes 19% of all false alarms (640 of 3,334 per seed). At a 100:1 ratio, an alarm for abs-cbn.com is right only 5.30% of the time. The sites with the most false alarms are the same across seeds: 9gag.com, abs-cbn.com, gamepedia.com, google.com and steampowered.com are in all three worst-10 lists.

The most missed site is dictionary.com, with a miss rate of 81.60%. The model is torn between the two labels, so its confidence is low and the threshold rejects most of its traces. spotscenered.info is missed 58.13% of the time and also attracts many false alarms.

![Share of errors from the worst k sites](figures/persite_error_share.png)

*Figure 4. Share of errors from the worst k sites, against the chance level.*

### 6.3 Time drift

A site "falls" when its recall at an age is below 90%. Using the mean recall over the seeds, 20 sites fall at some age and 80 never do.

| Age | Worst 5 share (chance) | Sites below 90% recall |
|---|---|---|
| 10 days | 60.1% (16.6%) | 2.0 |
| 2 weeks | 70.9% (10.2%) | 8.0 |
| 4 weeks | 51.5% (9.2%) | 13.7 |
| 6 weeks | 51.5% (9.1%) | 15.3 |

The drift is very uneven. At 6 weeks the worst 5 sites still hold 51.5% of the errors, where chance would give 9.1%. The first sites to fall are nih.gov and ntd.tv at 10 days. Then 9gag.com, naver.com and five other sites fall at 2 weeks.

The weak sites are not the same at every age. The worst 10 at 10 days and at 6 weeks share 2 sites (chance 1). Within one age the seeds agree well. I expect the sites that fall to be the ones whose pages changed, but I did not test that.

![Per-site drift](figures/persite_drift.png)

*Figure 5. Share of errors from the worst 5 sites at each age.*

## 7. The information-theory view

### 7.1 Question and definitions

Accuracy says how often DF is right. It does not say how much the trace tells the attacker. In EECE 635 I studied entropy, mutual information, guessing and maximal leakage, so I use them here. The full definitions, the method and the tables are in `docs/leakage.md`. I keep them short.

Let X be the visited site, uniform over M sites. Let Y be the trace. All logs are base 2, so the unit is the bit and the most that can leak is log2 M. For M = 100 that is 6.64 bits.

- **Mutual information** I(X;Y) is the bits the trace gives about the site. I compute three lower bounds: Fano, cross-entropy and plug-in.
- **Maximal leakage** L(X→Y) = log2 Σ_x̂ max_x C[x, x̂], on the confusion matrix C. It is at least I(X;Y).
- **Guessing entropy** is the mean rank of the true site in the softmax ranking.

Every value is a lower bound. It comes from a finite test set and one guesser, which is DF. I average every quantity per site first, so the prior is uniform. I use 1000 stratified bootstrap samples for intervals.

### 7.2 Bits leaked in each setting

| Setting | M | Fano | Cross-entropy | Plug-in | log2(M · acc) | Maximal leakage | Share of log2 M |
|---|---|---|---|---|---|---|---|
| Closed world | 100 | 6.57 | 6.61 | 6.60 | 6.64 | 6.64 | 99.9% |
| Drift, 10 days | 96 | 6.41 | 6.50 | 6.51 | 6.57 | 6.57 | 99.7% |
| Drift, 2 weeks | 96 | 5.93 | 6.11 | 6.34 | 6.50 | 6.51 | 98.8% |
| Drift, 4 weeks | 96 | 5.64 | 5.92 | 6.17 | 6.46 | 6.46 | 98.1% |
| Drift, 6 weeks | 95 | 5.51 | 5.71 | 6.14 | 6.43 | 6.43 | 97.9% |
| Drift90 superior | 57 | 0.01 | 0.00 | 2.11 | 0.81 | 3.70 | 63.3% |
| Drift90 inferior | 57 | 0.00 | 0.00 | 1.87 | 0.58 | 3.55 | 60.9% |

![Bits leaked per setting](figures/leak_bits_by_setting.png)

*Figure 6. The bound chain per setting for the closed-world model. The dashed line is log2 M.*

In the closed world the models leak almost all of the 6.64 bits. The guessing entropy is 1.04, against 50.5 for a blind guess. The Standard model gives the same values within 0.01 bits.

### 7.3 Bound ordering

For the confusion matrix of any guesser, Fano ≤ plug-in ≤ maximal leakage, and log2(M · acc) ≤ maximal leakage. These held in every setting and seed. The order plug-in ≤ log2(M · acc) is not an identity. It fails when the errors are systematic, and Drift90 shows this: the plug-in is 2.11 bits and log2(M · acc) is 0.81 bits.

The cross-entropy bound has no fixed order against the others. Under drift it falls faster than the accuracy-based ones. After 6 weeks the maximal leakage is 6.43 bits, but the cross-entropy bound has fallen from 6.61 to 5.71 bits. The top-5 accuracy is still 96.2%. So the softmax gets worse faster than the ranking does.

![Leakage against age](figures/leak_vs_age.png)

*Figure 7. Maximal leakage and the cross-entropy bound against the age of the test traces.*

### 7.4 Base-rate sensitivity

Precision depends on the base rate, and maximal leakage does not. Precision of the threshold method falls from 98.9% at 1:1 to 47.1% at 100:1 and 8.2% at 1000:1. The maximal leakage of the closed-world confusion matrix is 6.64 bits at every base rate, because the formula does not use the prior over sites.

So a high leakage does not mean the attack is useful in practice. I do not mix the open world into the 100-site bit counts. The figure only shows the contrast.

![Base rate](figures/leak_base_rate.png)

*Figure 8. Precision against the base rate, and the maximal leakage of the closed-world confusion matrix.*

### 7.5 The Drift90 surprise

On Drift90 superior the accuracy is about 3% (3.1% ± 0.1 pts over the 57 sites). Chance is 1.8%. Yet the maximal leakage is 3.70 ± 0.12 bits, which is 63.3% of log2 M.

The Fano and cross-entropy bounds say 0.01 and 0.00 bits, so they see nothing. The confusion-matrix numbers disagree. The plug-in value is 2.11 ± 0.11 bits, and its null value is 0.15 bits.

I read this as follows. The model's answers depend on the site, but not in the way its labels say. Maximal leakage and the plug-in value ignore the names of the guesses, so they count this dependence. A guesser that knew the map from DF's labels to the real sites could reach values like these.

I did not build such a guesser, so this is an explanation and not a measurement. What I can say is that low accuracy does not mean low leakage. DF as trained recovers almost nothing, but I cannot say that the traces leak almost nothing.

### 7.6 The finite-sample noise floor

A finite test set inflates maximal leakage. To see by how much, I shuffle the guesses across traces 20 times, so the true leakage is 0, and I average the statistic. In the closed world this null value is 1.53 bits, with 250 traces per site.

| Setting | Null maximal leakage | Measured maximal leakage |
|---|---|---|
| Closed world | 1.53 | 6.64 |
| Drift, 6 weeks | 2.21 | 6.43 |
| Drift90 superior | 1.01 | 3.70 |
| Drift90 inferior | 1.84 | 3.55 |

The closed-world and drift values are far above their floor, so they are not noise. The Drift90 values are above it by 2.69 and 1.71 bits. The floor is largest for Drift90 inferior, which has the fewest traces per site. The bias of the maximum is probably smaller at high accuracy than the null suggests, but I did not measure it.

### 7.7 Per site

The information about site x is log2 M − CE_x, where CE_x is the cross-entropy on the traces of x. Its mean over sites is the cross-entropy bound. The lowest site is dictionary.com with 6.11 bits and a recall of 89.6%. 99 of 100 sites are within 0.2 bits of log2 M. The Spearman correlation between per-site recall and bits is 0.83.

![Per-site information](figures/leak_per_site.png)

*Figure 9. Left: bits of information about each site (cross-entropy, mean of 3 seeds). Right: recall of each site against those bits.*

## 8. Limitations

- **Dataset.** It differs from DF's, so 99.5% against 98.3% is not a reproduction check.
- **Unmonitored pool.** It has one trace per site, which is friendlier than real browsing.
- **Precision at high base rates.** It is computed from TPR and FPR. I did not build a test set with these mixes.
- **Threshold and Standard model.** They are not trained alike. The Standard model saw unmonitored traces and the threshold method did not.
- **Drift90.** The result mixes several causes, and I cannot separate them. Only 57 of the 100 sites are shared. The file has 93 sites and the NetCLR paper says 90. I did not find out why.
- **Leakage values.** They are lower bounds from a finite test set and one guesser. A lower value after a change does not prove the traces leak less.
- **Leakage prior.** It is uniform over the sites in the test set. A real user does not visit sites with equal probability.
- **Comparing settings.** Drift and Drift90 have fewer sites than the closed world. So I give the share of log2 M next to the bits.
- **Seeds.** There are only 3, so the standard deviations are rough. Each site has about 250 test traces, so one error moves its recall by 0.4 points.
- **Per-site order.** Outside dictionary.com and thesaurus.com, the closed-world weak sites change from seed to seed.

## 9. What I would do next

I did not run any of these. They are outside this report.

1. **A defense, measured before and after.** I would apply a traffic defense and repeat the accuracy and leakage measures. The bit count gives a second view of what the defense removes.
2. **Other features.** DF uses only packet direction. I would add packet timing and size, and see how many more bits leak.
3. **Label-map recovery on Drift90.** I would fit the map from DF's labels to the real sites on part of Drift90 and test on the rest. This would check my explanation of the 3.7 bits.
4. **A Massey check.** I would compare the measured guessing entropy with Massey's lower bound, which links guessing entropy to Shannon entropy.
5. **Other relaxations.** Fewer training traces, imbalanced classes and shorter inputs are still open (see `README.md`).

## Reproduce

The commands are in `README.md`. To rebuild every table and figure from the saved scores, without a GPU:

```bash
uv run python -m df_repro.regen --runs runs --seeds 0 1 2 --report docs/report.html --npz data/awf/tor_100w_2500tr.npz
```

The full-size runs with per-trace scores are on the big partition, as `README.md` says.
