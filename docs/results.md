# Results

Every number here comes from a file under `runs/`. I checked each one against `metrics.json`, `openworld/results.json`, `standard/results.json`, `multiseed.json`, `drift.json` and `persite.json`. Method and jargon are in `open-world.md`.
Every number here comes from a file under `runs/`. I checked each one against `metrics.json`, `openworld/results.json`, `standard/results.json`, `multiseed.json`, `drift.json` and `crossdata.json`. Method and jargon are in `open-world.md`.

Seeds 0, 1 and 2 were each trained from scratch. "Mean ± std" uses the sample standard deviation over the three seeds.

## 1. Closed world

I trained the DF network of the paper on the AWF dataset `tor_100w_2500tr.npz`. It has 100 sites with about 2,500 traces each.

| | This project | DF paper (Table 2) |
|---|---|---|
| Dataset | AWF, 100 sites x about 2,500 | DF crawl, 95 sites x 1,000 |
| Train / valid / test | 199,983 / 25,000 / 25,000 | 8:1:1 of 95,000 |
| Epochs, batch, optimizer | 30, 128, Adamax lr 0.002 | same |
| Test accuracy, seed 0 | 99.61% | 98.3% |
| Test accuracy, seeds 0 / 1 / 2 | 99.61% / 99.43% / 99.52% | not reported per seed |
| Test accuracy, mean ± std | 99.52% ± 0.09 pts | 98.3% |

This is an approximate comparison, not an exact reproduction. The dataset differs. So I do not read 99.5% against 98.3% as "better than the paper".

Why mine may be higher (I did not test any of these):

- I train on 2,000 traces per site; the paper used 800. The paper's Fig. 5 shows accuracy rising with training size.
- The crawl, the site list and the Tor Browser version differ.
- My split is random over one pool, so near-duplicate loads of a page can fall on both sides.

Details of the first run, from `runs/awf100/metrics.json` (seed 0, weights from the old code):

- Test accuracy 99.58% (24,895 of 25,000). Train accuracy on the first 10,000 traces: 99.99%. Last-epoch validation accuracy: 99.52%.
- Validation accuracy was 96.3% after epoch 1 and 98.0% after epoch 2. It stayed near 99.5% from about epoch 20.
- 4,469 s on an RTX 3050 Laptop, about 150 s per epoch. Peak GPU memory 1.1 GB.
- The retrained seed 0 gave 99.608%, 0.03 points above the first run. The split is the same, so I put the difference down to GPU nondeterminism.

## 2. Open world, threshold method

I use the closed-world weights without retraining. The rule is: answer "unmonitored" when the largest softmax probability is below tau. I pick tau on validation data as the smallest value with validation FPR at most 1%. I report it on test data: 25,000 monitored and 319,991 unmonitored traces per seed.

Per seed:

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| tau | 0.9999975 | 0.9999946 | 0.9999957 |
| TPR | 92.49% | 92.72% | 93.24% |
| FPR | 0.99% | 1.05% | 1.08% |
| False alarms | 3,183 | 3,371 | 3,448 |
| Precision 1:1 | 98.94% | 98.88% | 98.86% |
| Precision 10:1 | 90.29% | 89.80% | 89.64% |
| Precision 100:1 | 48.18% | 46.81% | 46.39% |
| Precision 1000:1 | 8.51% | 8.09% | 7.96% |

Mean ± std (`runs/multiseed.json`):

| Metric | Mean | Std |
|---|---|---|
| tau | 0.9999959 | 1.45e-06 |
| TPR | 92.81% | 0.38 pts |
| FPR | 1.04% | 0.04 pts |
| False alarms | 3,334 | 136 |
| Precision 1:1 | 98.89% | 0.04 pts |
| Precision 10:1 | 89.91% | 0.34 pts |
| Precision 100:1 | 47.13% | 0.94 pts |
| Precision 1000:1 | 8.19% | 0.28 pts |

At a 100:1 base rate, fewer than half of the alarms are correct. At 1000:1, about 1 in 12 is. The 100:1 and 1000:1 values are estimates from TPR and FPR; I did not build a test set with that mix.

### Reproduction check of the first open-world run

The first run used the old weights and 100,000 sampled pool traces. I repeated it (`runs/check/results.json`) and got the same numbers: tau 0.9999992847, TPR 92.77%, FPR 1.055%, precision 98.9 / 89.8 / 46.8 / 8.1%. The full-pool seed 0 run differs because the pool is four times larger.

### Fixed thresholds, seed 0, full pool

| tau | TPR | FPR |
|---|---|---|
| 0 (closed world) | 100.00% | 100.00% |
| 0.5 | 99.84% | 75.87% |
| 0.9 | 99.39% | 36.72% |
| 0.99 | 98.85% | 18.72% |
| 0.999 | 98.01% | 10.42% |
| 0.9999975 (selected) | 92.49% | 0.99% |

A usual "confident" cutoff such as 0.99 still flags 19% of unmonitored traces. Only a tau very close to 1 brings FPR down to 1%.

## 3. Open world, Standard model

The Standard model is the same network with 101 outputs. The extra output is "unmonitored". It trained on the monitored training part and 71,109 unmonitored pool traces. It kept the best validation epoch: 29, 30 and 30 for seeds 0, 1 and 2. Test traces are the same as for the threshold method.

Mean ± std over seeds 0 to 2:

| Method | TPR | FPR | Prec 1:1 | Prec 10:1 | Prec 100:1 | Prec 1000:1 |
|---|---|---|---|---|---|---|
| Threshold, tau for 1% validation FPR | 92.81% ± 0.38 | 1.04% ± 0.04 | 98.9% ± 0.0 | 89.9% ± 0.3 | 47.1% ± 0.9 | 8.2% ± 0.3 |
| Standard, arg-max | 99.43% ± 0.03 | 2.01% ± 0.11 | 98.0% ± 0.1 | 83.2% ± 0.7 | 33.1% ± 1.2 | 4.7% ± 0.2 |
| Standard, tau for 1% validation FPR | 99.07% ± 0.06 | 1.03% ± 0.06 | 99.0% ± 0.1 | 90.5% ± 0.5 | 49.0% ± 1.5 | 8.8% ± 0.5 |

At arg-max the Standard model flags almost every monitored visit. It also raises about twice as many false alarms as the threshold method, so its precision is lower at high base rates. With its own tau for 1% validation FPR (score = sum of the 100 site probabilities), its FPR matches the threshold method. Its TPR is then 99.1% against 92.8%, and its precision is slightly higher.

The Standard model saw unmonitored traces in training and the threshold method did not. I keep this in mind when I read the gap.

## 4. Time drift

Test files: `tor_time_test{10d,2w,4w,6w}_200w_100tr.npz`, from later crawls. I keep the traces of the monitored sites (96 of the 100 are in them). The age is the file name, counted from the training crawl.

`tor_time_test3d` is byte-identical to the training crawl. All 9,600 of its traces also occur in `tor_100w_2500tr.npz`, so it is not a later test and I exclude it. In the other files I dropped 120, 95, 87 and 96 traces that were exact duplicates of training traces.

Mean ± std over seeds 0 to 2:

| Age | Traces | Closed-world accuracy | Right site above tau | Standard, right site (arg-max) | Standard calls "unmonitored" |
|---|---|---|---|---|---|
| 10 days | 9,480 | 98.77% ± 0.16 | 86.56% ± 0.98 | 97.45% ± 0.39 | 2.12% ± 0.37 |
| 2 weeks | 9,505 | 94.54% ± 0.47 | 74.12% ± 1.08 | 92.45% ± 0.56 | 6.59% ± 0.47 |
| 4 weeks | 9,513 | 91.78% ± 0.25 | 66.94% ± 1.47 | 87.57% ± 0.49 | 10.77% ± 0.94 |
| 6 weeks | 9,321 | 90.59% ± 0.39 | 64.95% ± 1.93 | 86.59% ± 0.76 | 11.16% ± 0.98 |

"Right site above tau" counts a trace only when its confidence is at least tau and its predicted site is correct. "Standard, right site" counts a trace when the arg-max over all 101 outputs is the true site.

Closed-world accuracy falls from 99.5% (same-crawl test) to about 91% after 6 weeks. The threshold method loses much more: after 6 weeks only 65% of traces get the right site above tau. The Standard model degrades a little less, but it calls 11% of monitored traces "unmonitored" by 4 and 6 weeks.

## 5. Per-site errors

Question: is the decoder about equally accurate on all 100 monitored sites, or do a few sites carry most of the errors? I answer it offline from the saved scores (`persite.py`, output `runs/persite.json`). No model and no GPU are used. The code compares the closed-world accuracy, tau, misses, false alarms and right-site count with `metrics.json` and `openworld/results.json`, and the accuracy at each age with `drift.json`. All of them match.

Two words need a definition. The "worst k sites" are the k sites with the most errors in that seed. The "chance" value is the share I would get if the same number of errors fell on sites at random (a Monte Carlo draw with a fixed seed). Errors are rare, so even random errors pile up a little on a few sites. The chance value is the fair comparison.

Figures: `docs/figures/persite_error_share.png` (share of errors from the worst k sites) and `docs/figures/persite_drift.png` (worst-5 share at each age). Each also has a PDF.

### 5.1 Closed world

Test split of each seed, no threshold. Errors are counted by true site.

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| Accuracy | 99.61% | 99.43% | 99.52% | 99.52% ± 0.09 pts |
| Errors (of 25,000) | 98 | 143 | 119 | 120 ± 22.5 |
| Sites with at least one error | 51 | 61 | 60 | 57.3 ± 5.5 |
| Share of errors from the worst 5 sites | 33.7% | 36.4% | 36.1% | 35.4% ± 1.5 pts |
| Chance level for the worst 5 | 17.4% | 15.0% | 16.0% | 16.1% ± 1.2 pts |
| Share of errors from the worst 10 sites | 46.9% | 46.9% | 47.9% | 47.2% ± 0.6 pts |
| Chance level for the worst 10 | 30.1% | 26.2% | 28.4% | 28.3% ± 2.0 pts |

The errors are concentrated, but less than the raw shares suggest. The worst 5 sites carry 35% of the errors against 16% by chance. The decoder is not even, yet 96 of the 100 sites have a mean recall of at least 99%. The median site recall is 99.6%.

The weak sites are few. These are the 10 sites with the most errors (mean over seeds, recall ± std over seeds):

| Site | Recall | Precision | F1 | Errors per seed |
|---|---|---|---|---|
| dictionary.com | 89.60% ± 2.88 pts | 97.54% | 93.38% | 26.0 |
| thesaurus.com | 97.87% ± 0.83 pts | 90.33% | 93.93% | 5.3 |
| ebay.com | 98.80% ± 0.40 pts | 99.33% | 99.06% | 3.0 |
| hclips.com | 98.93% ± 0.83 pts | 99.73% | 99.33% | 2.7 |
| amazonaws.com | 99.07% ± 0.61 pts | 100.00% | 99.53% | 2.3 |
| businessinsider.com | 99.20% ± 0.80 pts | 99.07% | 99.13% | 2.0 |
| deviantart.com | 99.20% ± 0.40 pts | 99.47% | 99.33% | 2.0 |
| kompas.com | 99.20% ± 1.06 pts | 99.47% | 99.33% | 2.0 |
| adobe.com | 99.33% ± 0.46 pts | 99.87% | 99.60% | 1.7 |
| breitbart.com | 99.33% ± 0.61 pts | 99.20% | 99.27% | 1.7 |

One pair stands out. The decoder calls dictionary.com "thesaurus.com" 18, 32 and 28 times in seeds 0, 1 and 2 (mean 26). That is 22% of all errors. The reverse mistake is rarer: 4, 6 and 3 times. No other pair averages more than 1 trace per seed. The 10 most confused pairs together hold 31% of the errors.

Do the weak sites repeat across seeds? Only the top two do. Two seeds share 5, 2 and 2 sites of their worst 10 (pairs 0-1, 0-2, 1-2), against 1 by chance. The sites in the worst 10 of all three seeds are dictionary.com and thesaurus.com. The Spearman correlation of the per-site error counts between two seeds is 0.15, 0.02 and 0.16. So I trust the dictionary and thesaurus finding and I do not trust the order of the rest. Each site has about 250 test traces, so one error moves its recall by 0.4 points.

### 5.2 Open world, threshold method

Same threshold as in section 2, chosen per seed on the validation split (tau 0.9999975, 0.9999946, 0.9999957). The counts agree with section 2: 1,877, 1,821 and 1,691 misses (TPR 92.49%, 92.72%, 93.24%), and 3,183, 3,371 and 3,448 false alarms. A miss is a monitored trace with confidence below tau. A false alarm is an unmonitored trace with confidence at least tau, counted for the site the decoder names. At this tau no accepted monitored trace has the wrong site, so every error is a miss or a false alarm.

| | Mean ± std over seeds | Chance level |
|---|---|---|
| Misses from the worst 5 sites | 29.1% ± 4.1 pts | 7.5% |
| Misses from the worst 10 sites | 38.6% ± 3.8 pts | 14.3% |
| False alarms from the worst 5 sites | 54.7% ± 3.4 pts | 6.8% |
| False alarms from the worst 10 sites | 72.2% ± 1.9 pts | 13.1% |
| Sites that receive at least one false alarm | 89.0 ± 3.6 | |

False alarms are much more concentrated than closed-world errors. The unmonitored traffic is not spread evenly over the 100 site labels. A few labels attract most of it.

The 10 sites that receive the most false alarms (mean per seed). Precision is per site at 100 unmonitored visits per monitored visit, as `tpr_site / (tpr_site + 100 * 100 * fpr_site)`. Here `tpr_site` is the share of that site's test traces accepted with the right site, and `fpr_site` is the false alarms for that site divided by the unmonitored test traces. The first 100 is the number of sites and the second is the ratio:

| Site | False alarms | Recall at tau | Precision at 100:1 |
|---|---|---|---|
| abs-cbn.com | 640 | 84.67% | 5.30% |
| spotscenered.info | 316 | 41.87% | 8.53% |
| steampowered.com | 242 | 95.47% | 12.19% |
| 9gag.com | 237 | 93.20% | 11.76% |
| google.com | 191 | 92.53% | 13.52% |
| onedio.com | 149 | 96.00% | 20.87% |
| livejournal.com | 138 | 92.00% | 25.74% |
| gamepedia.com | 121 | 97.20% | 22.37% |
| ouo.io | 106 | 94.80% | 42.72% |
| adf.ly | 104 | 95.87% | 28.99% |

One site, abs-cbn.com, takes 19% of all false alarms (640 of 3,334). The top two sites take 29%. An alarm for abs-cbn.com is wrong about 19 times in 20 at the 100:1 ratio, and an alarm for spotscenered.info about 11 times in 12. The overall precision at 100:1 is 47%.

The 10 sites that are missed most often (mean per seed):

| Site | Missed | Miss rate |
|---|---|---|
| dictionary.com | 204 | 81.60% |
| spotscenered.info | 145 | 58.13% |
| thesaurus.com | 73 | 29.20% |
| kompas.com | 45 | 18.00% |
| abs-cbn.com | 38 | 15.33% |
| ltn.com.tw | 36 | 14.27% |
| ntd.tv | 35 | 13.87% |
| ebay.com | 34 | 13.60% |
| liputan6.com | 32 | 12.93% |
| t.co | 32 | 12.93% |

The dictionary.com and thesaurus.com pair shows up again. The decoder is torn between the two labels, so the confidence for dictionary.com is low and the threshold rejects 82% of its traces. Two sites, spotscenered.info and abs-cbn.com, are weak in both ways: they are missed often and they attract many false alarms.

Stability across seeds is better than in the closed world. For false alarms, two seeds share 6, 6 and 7 of their worst 10 sites (Spearman 0.76, 0.68, 0.76). The sites in all three worst-10 lists are 9gag.com, abs-cbn.com, gamepedia.com, google.com and steampowered.com (site indices 0, 1, 33, 38 and 81). For misses, two seeds share 7, 6 and 6 sites (Spearman 0.50, 0.50, 0.50). The sites in all three lists are dictionary.com, ltn.com.tw, ntd.tv, spotscenered.info and thesaurus.com.

### 5.3 Time drift

I use the closed-world model of each seed on the four later files (3 days is excluded, see section 4). A site falls when its recall at an age is below 90%. The baseline is the recall of that site on the ordinary test split. Each site has about 95 traces per age, so a single recall is rough.

| Age | Accuracy | Errors per seed | Worst 5 share (chance) | Sites below 90% recall |
|---|---|---|---|---|
| 10 days | 98.77% ± 0.16 | 116 | 60.1% (16.6%) | 2.0 |
| 2 weeks | 94.54% ± 0.47 | 519 | 70.9% (10.2%) | 8.0 |
| 4 weeks | 91.78% ± 0.25 | 782 | 51.5% (9.2%) | 13.7 |
| 6 weeks | 90.59% ± 0.39 | 877 | 51.5% (9.1%) | 15.3 |

The accuracies are the same as in section 4. The drift is very uneven. At 10 days the worst 5 sites hold 60% of the errors. At 6 weeks they still hold 51%, while chance would give 9%.

The sites with the largest drop in recall at each age (mean recall at that age, baseline about 99.5%):

| Age | Largest drops |
|---|---|
| 10 days | ntd.tv 76%, nih.gov 78%, apple.com 93% |
| 2 weeks | 9gag.com 1%, naver.com 5%, ntd.tv 20%, breitbart.com 51%, doubleclick.net 54% |
| 4 weeks | 9gag.com 2%, netflix.com 20%, ntd.tv 20%, naver.com 27%, breitbart.com 28% |
| 6 weeks | ntd.tv 0%, battle.net 5%, 9gag.com 6%, naver.com 15%, adobe.com 23% |

Using the mean recall over the three seeds, 20 sites fall below 90% at some age and 80 never do. The sites first fall below 90% at these ages: 2 at 10 days, 7 at 2 weeks, 7 at 4 weeks and 4 at 6 weeks. The first sites to fall are nih.gov and ntd.tv (10 days). Then 9gag.com, naver.com and five other sites fall at 2 weeks.

The weak sites are not the same at every age. The worst 10 at 10 days and the worst 10 at 6 weeks share 2 sites (chance 1), and the Spearman correlation of the drops is 0.25. Within one age the seeds agree well: two seeds share 8 to 10 of their worst 10 sites. So the seed does not decide which sites fall. I expect the sites that fall to be the ones whose pages changed, but I did not test that.

## 6. Overlap check

92 of the 100 monitored sites also appear in the unmonitored pool, as 92 of 399,989 pool traces. The effect was measured on the old 100,000-trace run (seed 0, 80,000 unmonitored test traces, tau 0.9999992847). The full-pool seeds do not use `--exclude-overlap`.

| Pool | FPR | False alarms | Precision 100:1 | Precision 1000:1 |
|---|---|---|---|---|
| All sites | 1.055% | 844 | 46.79% | 8.08% |
| Overlap removed | 1.035% | 828 | 47.26% | 8.22% |

The difference is smaller than the seed-to-seed spread. I ignore it.

## 7. Another crawl (cross-dataset)

I test the same trained models on a different Tor crawl. I do no retraining and no fitting of any kind. The crawl is NetCLR "Drift90" (Bahramali, Bozorgi, Houmansadr, CCS 2023, MIT licence, 7.4 MB). It has 93 sites. 57 of them are among my 100 monitored sites, matched by site name. I keep their traces and drop the rest.

The file has two test sets, "superior" and "inferior". I keep them apart. Per the NetCLR paper, superior traces come from fast downloads (at least 40 kB/s) and inferior ones from slower downloads.

| Test set | Traces in file | Traces kept (57 shared sites) |
|---|---|---|
| Superior | 21,430 | 15,382 |
| Inferior | 6,882 | 5,450 |

Mean ± std over seeds 0 to 2 (`runs/crossdata.json`). Chance is 1% over 100 classes and about 1.8% over 57.

| Test set | 100 classes | 57 shared classes only | Predicted a site not in Drift90 | Mean max softmax | Right site above tau |
|---|---|---|---|---|---|
| Superior | 2.32% ± 0.13 pts | 2.97% ± 0.07 pts | 28.3% ± 4.4 pts | 0.64 ± 0.05 | 0.00% |
| Inferior | 1.85% ± 0.39 pts | 2.98% ± 0.41 pts | 41.4% ± 2.4 pts | 0.60 ± 0.05 | 0.00% |

Per seed (seeds 0 / 1 / 2):

| Test set | 100 classes | 57 shared classes only | Predicted a site not in Drift90 |
|---|---|---|---|
| Superior | 2.19% / 2.31% / 2.45% | 2.89% / 3.00% / 3.02% | 28.4% / 32.6% / 23.9% |
| Inferior | 1.41% / 2.00% / 2.15% | 2.51% / 3.21% / 3.23% | 43.0% / 42.4% / 38.6% |

"57 shared classes only" means I take the arg-max over the logits of the 57 shared classes and ignore the other 43. "Right site above tau" uses the stored tau of each seed (0.9999975, 0.9999946, 0.9999957). No trace has both the right site and a confidence of at least tau, so the recall is 0% for every seed.

All four test conditions side by side (accuracy over 100 classes, mean ± std):

| Test traces | Accuracy | Right site above tau |
|---|---|---|
| AWF test split (same crawl) | 99.52% ± 0.09 pts | not computed here |
| AWF drift, 10 days | 98.77% ± 0.16 pts | 86.56% ± 0.98 pts |
| AWF drift, 6 weeks | 90.59% ± 0.39 pts | 64.95% ± 1.93 pts |
| Drift90 superior | 2.32% ± 0.13 pts | 0.00% |
| Drift90 inferior | 1.85% ± 0.39 pts | 0.00% |

Per-site accuracy on the 57 shared sites (100 classes, mean over seeds):

- On superior traces, 30 of 57 sites score exactly 0%. The median site scores 0%. Only 3 sites reach 10%.
- The best sites are amazon.com (36.8%), exoclick.com (34.8%) and zippyshare.com (21.9%).
- On inferior traces, 36 of 57 sites score 0%, and the median is 0%. The best are amazon.com (24.5%), stackexchange.com (19.5%) and exoclick.com (13.7%).
- The full list with trace counts is in `runs/crossdata.json`, under `summary.per_site`.

What I read from this: the models do not transfer. The accuracy is within about 1 point of chance on superior traces. Limiting the logits to the shared classes helps by one point, so the loss is not just the 43 missing classes. The models also stay fairly sure of themselves, with a mean max softmax of 0.6. Their answers are wrong, and the confidence does not warn about it.

Caveats. These matter as much as the numbers.

- The crawls are years apart. NetCLR says Drift90 is more than 5 years after the AWF crawl. The time-drift files of section 4 are at most 6 weeks old, so this is not a larger version of that test.
- The browser differs. Drift90 used Tor Browser 11.0.10. The AWF crawl used Tor Browser 6.5. The Tor version differs too.
- Drift90 estimates cells from TLS record lengths, and it drops very short traces. The AWF crawl was processed by Rimmer et al. in another way. The traces look different at the cell level (for example, many Drift90 traces start with an incoming cell). I cannot tell how much of the drop comes from this and how much from real change.
- Only 57 of the 100 monitored sites are shared. The 43 other classes can only be wrong answers here.
- "Superior" and "inferior" are NetCLR's own split by download speed. The AWF training data was not split this way, and I do not know which side it resembles more.
- Drift90 has 93 sites in the file, and the NetCLR paper says 90. I did not find out why.
- The scout who found the file checked that no Drift90 trace is byte-identical to an AWF trace. I did not repeat that check.
- This is a cross-crawl test. It is not a clean time-drift test. A fair control would train on Drift90 and test on AWF, and I did not run it.

Data and commands. `Drift90.npz` has sha256 `91362d6795fe823397fdc067f81946690ed2de771554812e5d788b33b71c2d22`. It lives in the gitignored `data/drift/` folder.

```bash
mkdir -p data/drift
curl -fL -o data/drift/Drift90.npz \
  https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/artifacts/datasets/drift/Drift90.npz
uv run python -m df_repro.crossdata      # writes runs/crossdata.json and runs/seedN/scores/crossdata.npz
```

## 8. How to reproduce

Commands are in `README.md`. In short:

```bash
for s in 0 1 2; do
  uv run python -m df_repro.train     --seed $s --out-dir runs/seed$s
  uv run python -m df_repro.openworld --seed $s --weights runs/seed$s/df_awf100.pt --out-dir runs/seed$s/openworld
  uv run python -m df_repro.standard  --seed $s --out-dir runs/seed$s/standard
done
uv run python -m df_repro.drift
uv run python -m df_repro.crossdata
uv run python -m df_repro.aggregate --seeds 0 1 2
```

Each training run takes about 75 minutes on my GPU. To rebuild the tables from saved scores only, I run `python -m df_repro.regen`. With `--report docs/report.html` it also redraws every figure into `docs/figures/` (PNG and PDF). The plotted numbers are the stored ones: the figure code only draws what it is given.

## 8. Leakage metrics

Bits leaked, bounds and bootstrap intervals for the closed world, the drift sets and Drift90 are in `leakage.md`. They are computed from `runs/leakage.json`, not copied here.
