# Per-site error analysis

This folder is self-contained. The figures are in `figures/` as PNG (to view) and PDF (vector). The numbers come from `runs/persite.json`, and `docs/results.md` section 5 holds the full tables.

## Question

The Deep Fingerprinting (DF) attack reaches 99.5% closed-world accuracy on my data. I ask whether the decoder is about equally good on all 100 monitored sites. Or do a few sites carry most of the errors?

I ask this in three settings:

1. Closed world, no threshold.
2. Open world, with the softmax threshold method.
3. Time drift, on traces collected 10 days to 6 weeks after training.

## Approach

**Data.** I use the Rimmer et al. Tor data (AWF, 100 monitored sites with 2,500 traces each). The test split holds 25,000 monitored traces, about 250 per site. The open-world test also uses the 400,000-trace unmonitored pool. The drift test uses the four later files (10 days, 2 weeks, 4 weeks, 6 weeks).

**Models and seeds.** I use the DF closed-world models of seeds 0, 1 and 2. I train nothing new. The analysis reads the per-trace scores saved earlier, so it needs no GPU and no dataset.

**Module.** `src/df_repro/persite.py` produces the numbers. It writes `runs/persite.json`. It also checks its counts against `metrics.json`, `openworld/results.json` and `drift.json`. All of them match.

**Rebuild.** I rebuild the tables and the figures without a GPU with this command:

```bash
uv run python -m df_repro.regen --runs runs --seeds 0 1 2 --report docs/report.html
```

It prints any number that differs from the stored files. The figures are drawn by `src/df_repro/figures.py`.

**Two terms.** The "worst k sites" are the k sites with the most errors in that seed. The "chance" value is the share I would get if the same number of errors fell on random sites. I draw it by Monte Carlo with a fixed seed. Errors are rare, so even random errors pile up a little. The chance value is the fair comparison.

**Caveats.**

- I have 3 seeds, so every standard deviation is rough.
- Each site has about 250 test traces. One error moves its recall by 0.4 points.
- Under drift, each site has about 95 traces per age, so one recall value is rough.
- "Worst" is defined per seed. I only trust sites that repeat across seeds.
- I did not test why the drifting sites fall. I expect their pages changed, but I have no evidence.

## Answer

No. The decoder is not even. A few sites carry a large share of the errors, and the share is far above chance. The confusion of one pair of sites explains much of the closed-world result.

![Share of all errors from the worst k sites](figures/persite_error_share.png)

*Figure 1. Share of all errors that comes from the worst k sites (mean over 3 seeds). The dotted line is an even spread, k / 100. Files: `figures/persite_error_share.png` and `.pdf`.*

### Closed world

Test split of each seed, no threshold. Values are mean ± std over seeds.

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|
| Accuracy | 99.61% | 99.43% | 99.52% | 99.52% ± 0.09 pts |
| Errors (of 25,000) | 98 | 143 | 119 | 120 ± 22.5 |
| Sites with at least one error | 51 | 61 | 60 | 57.3 ± 5.5 |
| Share of errors from the worst 5 sites | 33.7% | 36.4% | 36.1% | 35.4% ± 1.5 pts |
| Chance level for the worst 5 | 17.4% | 15.0% | 16.0% | 16.1% ± 1.2 pts |
| Share of errors from the worst 10 sites | 46.9% | 46.9% | 47.9% | 47.2% ± 0.6 pts |
| Chance level for the worst 10 | 30.1% | 26.2% | 28.4% | 28.3% ± 2.0 pts |

The worst 5 sites carry 35% of the errors, against 16% by chance. Still, 96 of the 100 sites have a mean recall of at least 99%. The median site recall is 99.6%.

One pair stands out. The decoder calls dictionary.com "thesaurus.com" 18, 32 and 28 times in seeds 0, 1 and 2 (mean 26). That is 22% of all errors. The reverse mistake happens 4, 6 and 3 times. No other pair averages more than 1 trace per seed.

| Site | Recall | Precision | Errors per seed |
|---|---|---|---|
| dictionary.com | 89.60% ± 2.88 pts | 97.54% | 26.0 |
| thesaurus.com | 97.87% ± 0.83 pts | 90.33% | 5.3 |
| ebay.com | 98.80% ± 0.40 pts | 99.33% | 3.0 |
| hclips.com | 98.93% ± 0.83 pts | 99.73% | 2.7 |
| amazonaws.com | 99.07% ± 0.61 pts | 100.00% | 2.3 |

Only the top two sites repeat across seeds. The Spearman correlation of the per-site error counts between two seeds is 0.15, 0.02 and 0.16. I trust the dictionary and thesaurus finding. I do not trust the order of the other sites.

### Open world, threshold method

I use the threshold chosen on the validation split for 1% false positive rate (tau 0.9999975, 0.9999946, 0.9999957). The seeds give 1,877, 1,821 and 1,691 misses, and 3,183, 3,371 and 3,448 false alarms.

| | Mean ± std over seeds | Chance level |
|---|---|---|
| Misses from the worst 5 sites | 29.1% ± 4.1 pts | 7.5% |
| Misses from the worst 10 sites | 38.6% ± 3.8 pts | 14.3% |
| False alarms from the worst 5 sites | 54.7% ± 3.4 pts | 6.8% |
| False alarms from the worst 10 sites | 72.2% ± 1.9 pts | 13.1% |

False alarms are the most concentrated error. One site, abs-cbn.com, takes 19% of them (640 of 3,334 per seed). The top two sites take 29%. At 100 unmonitored visits per monitored visit, an alarm for abs-cbn.com is wrong about 19 times in 20.

| Site | False alarms | Recall at tau | Precision at 100:1 |
|---|---|---|---|
| abs-cbn.com | 640 | 84.67% | 5.30% |
| spotscenered.info | 316 | 41.87% | 8.53% |
| steampowered.com | 242 | 95.47% | 12.19% |
| 9gag.com | 237 | 93.20% | 11.76% |
| google.com | 191 | 92.53% | 13.52% |

The most missed sites are dictionary.com (81.6% of its traces rejected), spotscenered.info (58.1%) and thesaurus.com (29.2%). The same dictionary and thesaurus pair shows up again. The decoder is torn between the two labels, so its confidence is low.

This view is more stable across seeds than the closed world. Two seeds share 6 to 7 of their worst 10 sites for false alarms (Spearman 0.68 to 0.76). The sites in all three lists are 9gag.com, abs-cbn.com, gamepedia.com, google.com and steampowered.com.

### Time drift

I use the closed-world model of each seed on the four later files. A site falls when its recall at an age is below 90%.

| Age | Accuracy | Errors per seed | Worst 5 share (chance) | Sites below 90% recall |
|---|---|---|---|---|
| 10 days | 98.77% ± 0.16 | 116 | 60.1% (16.6%) | 2.0 |
| 2 weeks | 94.54% ± 0.47 | 519 | 70.9% (10.2%) | 8.0 |
| 4 weeks | 91.78% ± 0.25 | 782 | 51.5% (9.2%) | 13.7 |
| 6 weeks | 90.59% ± 0.39 | 877 | 51.5% (9.1%) | 15.3 |

![Share of drift errors from the worst 5 sites](figures/persite_drift.png)

*Figure 2. Share of the errors that comes from the worst 5 sites at each age, against the share expected by chance. Files: `figures/persite_drift.png` and `.pdf`.*

Using the mean recall over seeds, 20 sites fall below 90% at some age and 80 never do. The first to fall are nih.gov and ntd.tv at 10 days. At 2 weeks, 9gag.com and naver.com fall to 1% and 5% recall.

The sites that fall are not the same at every age. The worst 10 at 10 days and at 6 weeks share 2 sites (chance is 1). Within one age the seeds agree well, with 8 to 10 shared sites in their worst 10.

### In short

- The worst 5 sites carry 35% of the closed-world errors (chance 16%).
- Dictionary.com is called thesaurus.com in 22% of all errors.
- The worst 10 sites receive 72% of the threshold method's false alarms, and abs-cbn.com alone receives 19%.
- Under drift, 80 of 100 sites stay above 90% recall at 6 weeks.
