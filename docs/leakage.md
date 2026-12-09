# Leakage metrics for Deep Fingerprinting

Every number in this file is read from `runs/leakage.json`. `python -m df_repro.leakstudy` writes both files from the saved per-trace scores, so I never type a result by hand. The figures are in `docs/figures/` (PNG and PDF).

## Question

In EECE 635 I studied entropy, mutual information, guessing and maximal leakage. I ask how many bits a Tor trace leaks about the visited site when DF is the attacker. I measure it on the AWF closed world, on the time-drift sets and on the Drift90 crawl, which I already ran.

## Definitions

X is the visited site, uniform over M sites. Y is the trace. DF turns Y into a guess X̂. All logs are base 2, so the unit is the bit and the most that can leak is log2 M.

| Quantity | Definition | What I compute |
|---|---|---|
| One-guess success | P_succ = max over guessers of P(X̂ = X) | The accuracy of DF, averaged over sites |
| Guessing curve | success within k guesses, k = 1 to M | Top-k accuracy from the softmax ranking |
| Guessing entropy | G = E[rank of the true site] | The mean rank from the softmax ranking |
| Mutual information | I(X;Y) = log2 M − H(X\|Y) | Three lower bounds (below) |
| Maximal leakage | L(X→Y) = log2 Σ_y max_x P(y\|x) | log2 Σ_x̂ max_x C[x, x̂] on the confusion matrix C |

Three lower bounds on I(X;Y):

- Fano: log2 M − h(P_e) − P_e log2(M−1), with P_e = 1 − accuracy.
- Cross-entropy: log2 M − CE, where CE is the mean cross-entropy of the DF softmax on the test traces, in bits.
- Plug-in: I(X;X̂) from the confusion matrix. By data processing it is at most I(X;Y).

Maximal leakage is at least I(X;Y). For a uniform prior it also satisfies L = log2(M · P_succ) for the best guesser. The simple bound log2(M · accuracy) is never above the confusion-matrix value, since a column maximum is at least the diagonal entry.

## Method

The engine is `src/df_repro/leakage.py`. It uses only numpy. It takes the true labels and the log-softmax scores, or a confusion matrix. I average every quantity per site first and then over the M sites, so the prior is uniform. I restrict the guess to the M sites that occur in the test set and renormalise the softmax over them. This matters for drift (M = 95/96) and for Drift90 (M = 57).

I draw 1000 stratified bootstrap samples of the test traces. Each sample resamples traces inside each site. The interval is the 2.5% to 97.5% range. I report the mean of the three seeds' limits. I also compute a null value: I shuffle the guesses across traces 20 times, so the true leakage is 0, and I average the statistic. It shows how much the finite test set inflates the number.

Only some orderings are exact. For the confusion matrix of any guesser, Fano ≤ plug-in ≤ maximal leakage and log2(M · acc) ≤ maximal leakage. These hold in every setting and seed here. The ordering plug-in ≤ log2(M · acc) is not an identity. It fails when the errors are systematic, for example when site A is always called site B. The cross-entropy bound has no fixed order against the plug-in or Fano values.

The stored scores keep only the top-1 guess, so I saved the full log-softmax once with `python -m df_repro.leakscores`. It uses the saved weights and only runs inference. Its arg-max equals the saved guess on every trace of every seed and setting.

## Results

Values are the mean ± std over seeds 0, 1 and 2, in bits. The interval is the mean of the seeds' 95% bootstrap limits. The Standard model rows use its 100 site outputs only, renormalised.

### Bits per setting

![Bits leaked per setting](figures/leak_bits_by_setting.png)

*Figure 1. Bound chain per setting for the closed-world model. The dashed line is log2 M.*

| Setting | M | Traces | Fano | Cross-entropy | Plug-in | log2(M · acc) | Maximal leakage [95% interval] | Null leakage | Leakage as share of log2 M |
|---|---|---|---|---|---|---|---|---|---|
| Closed world, same crawl | 100 | 25,000 | 6.57 ± 0.01 | 6.61 ± 0.01 | 6.60 ± 0.01 | 6.64 ± 0.00 | 6.64 ± 0.00 [6.64, 6.64] | 1.53 | 99.9% ± 0.0 pts |
| Drift, 10 days | 96 | 9,480 | 6.41 ± 0.02 | 6.50 ± 0.01 | 6.51 ± 0.01 | 6.57 ± 0.00 | 6.57 ± 0.00 [6.56, 6.57] | 2.21 | 99.7% ± 0.0 pts |
| Drift, 2 weeks | 96 | 9,505 | 5.93 ± 0.05 | 6.11 ± 0.05 | 6.34 ± 0.02 | 6.50 ± 0.01 | 6.51 ± 0.01 [6.50, 6.51] | 2.07 | 98.8% ± 0.1 pts |
| Drift, 4 weeks | 96 | 9,513 | 5.64 ± 0.02 | 5.92 ± 0.01 | 6.17 ± 0.01 | 6.46 ± 0.00 | 6.46 ± 0.00 [6.46, 6.47] | 2.06 | 98.1% ± 0.1 pts |
| Drift, 6 weeks | 95 | 9,321 | 5.51 ± 0.04 | 5.71 ± 0.10 | 6.14 ± 0.01 | 6.43 ± 0.01 | 6.43 ± 0.00 [6.43, 6.44] | 2.21 | 97.9% ± 0.1 pts |
| Drift90 superior | 57 | 15,382 | 0.01 ± 0.00 | 0.00 ± 0.00 | 2.11 ± 0.11 | 0.81 ± 0.03 | 3.70 ± 0.12 [3.67, 3.74] | 1.01 | 63.3% ± 2.0 pts |
| Drift90 inferior | 57 | 5,450 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.87 ± 0.03 | 0.58 ± 0.34 | 3.55 ± 0.04 [3.55, 3.68] | 1.84 | 60.9% ± 0.8 pts |
| Closed world, same crawl (Standard model) | 100 | 25,000 | 6.58 ± 0.01 | 6.61 ± 0.01 | 6.61 ± 0.01 | 6.64 ± 0.00 | 6.64 ± 0.00 [6.64, 6.64] | 1.53 | 99.9% ± 0.0 pts |
| Drift, 10 days (Standard model) | 96 | 9,480 | 6.44 ± 0.02 | 6.52 ± 0.01 | 6.52 ± 0.01 | 6.57 ± 0.00 | 6.57 ± 0.00 [6.57, 6.57] | 2.21 | 99.8% ± 0.0 pts |
| Drift, 2 weeks (Standard model) | 96 | 9,505 | 6.00 ± 0.07 | 6.26 ± 0.06 | 6.36 ± 0.02 | 6.51 ± 0.01 | 6.52 ± 0.01 [6.51, 6.52] | 2.07 | 98.9% ± 0.1 pts |
| Drift, 4 weeks (Standard model) | 96 | 9,513 | 5.71 ± 0.03 | 6.05 ± 0.04 | 6.19 ± 0.01 | 6.47 ± 0.00 | 6.47 ± 0.00 [6.47, 6.48] | 2.06 | 98.3% ± 0.1 pts |
| Drift, 6 weeks (Standard model) | 95 | 9,321 | 5.52 ± 0.03 | 5.86 ± 0.04 | 6.13 ± 0.02 | 6.43 ± 0.00 | 6.43 ± 0.01 [6.43, 6.44] | 2.21 | 97.9% ± 0.1 pts |

| Setting | Accuracy | Accuracy over all 100 outputs | Top-5 | Top-10 | Guessing entropy | Blind guessing entropy |
|---|---|---|---|---|---|---|
| Closed world, same crawl | 99.5% ± 0.1 pts | 99.5% ± 0.1 pts | 99.9% | 99.9% | 1.04 ± 0.01 | 50.5 |
| Drift, 10 days | 98.8% ± 0.2 pts | 98.8% ± 0.2 pts | 99.8% | 99.9% | 1.05 ± 0.01 | 48.5 |
| Drift, 2 weeks | 94.6% ± 0.5 pts | 94.5% ± 0.5 pts | 98.0% | 99.0% | 1.34 ± 0.07 | 48.5 |
| Drift, 4 weeks | 91.9% ± 0.2 pts | 91.8% ± 0.2 pts | 97.0% | 98.5% | 1.62 ± 0.03 | 48.5 |
| Drift, 6 weeks | 90.6% ± 0.4 pts | 90.6% ± 0.4 pts | 96.2% | 97.9% | 1.75 ± 0.11 | 48.0 |
| Drift90 superior | 3.1% ± 0.1 pts | 2.3% ± 0.1 pts | 14.1% | 26.0% | 23.64 ± 0.49 | 29.0 |
| Drift90 inferior | 2.7% ± 0.6 pts | 1.9% ± 0.4 pts | 11.4% | 22.5% | 25.49 ± 0.42 | 29.0 |
| Closed world, same crawl (Standard model) | 99.6% ± 0.1 pts | 99.6% ± 0.1 pts | 99.9% | 99.9% | 1.05 ± 0.01 | 50.5 |
| Drift, 10 days (Standard model) | 99.0% ± 0.2 pts | 99.1% ± 0.1 pts | 99.7% | 99.9% | 1.06 ± 0.00 | 48.5 |
| Drift, 2 weeks (Standard model) | 95.3% ± 0.6 pts | 95.2% ± 0.6 pts | 98.3% | 99.2% | 1.30 ± 0.08 | 48.5 |
| Drift, 4 weeks (Standard model) | 92.5% ± 0.3 pts | 92.4% ± 0.3 pts | 96.5% | 98.0% | 1.70 ± 0.10 | 48.5 |
| Drift, 6 weeks (Standard model) | 90.8% ± 0.3 pts | 90.8% ± 0.3 pts | 95.7% | 97.5% | 1.86 ± 0.21 | 48.0 |

### Closed world

The closed-world models leak almost all of the 6.64 bits. Maximal leakage is 6.64 ± 0.00 bits, which is 99.9% ± 0.0 pts of log2 M. The chain is Fano 6.57 ≤ plug-in 6.60 ≤ log2(M · acc) 6.64 ≤ maximal leakage 6.64, in bits. The cross-entropy bound is 6.61 ± 0.01 bits. The guessing entropy is 1.04 ± 0.01, against 50.5 for a blind guess.

The null leakage is 1.53 bits. A guesser with no information would get this value on the same test set, with 250 traces per site. The measured value is far above it, so the closed-world number is not noise. The bias of the maximum is smaller at high accuracy than the null suggests, but I did not measure it.

### Time drift

![Leakage against age](figures/leak_vs_age.png)

*Figure 2. Maximal leakage and the cross-entropy bound against the age of the test traces.*

Maximal leakage of the closed-world model by age: Drift, 10 days: 6.57 bits; Drift, 2 weeks: 6.51 bits; Drift, 4 weeks: 6.46 bits; Drift, 6 weeks: 6.43 bits. After 6 weeks the accuracy is 90.6% ± 0.4 pts, and the cross-entropy bound is 5.71 ± 0.10 bits. So the maximal leakage loses 0.20 bits, and the cross-entropy bound loses 0.90 bits. The top-5 accuracy is still 96.2%. The cross-entropy bound falls faster than the accuracy bounds, so the softmax gets worse faster than the ranking.

![Guessing curve](figures/leak_guessing_curve.png)

*Figure 3. Probability that the true site is within the first k guesses. Dotted lines show chance.*

### Drift90

Drift90 has M = 57 shared sites. Chance is 1.8%, and log2 M is 5.83 bits. The accuracy on the superior set is 3.1% ± 0.1 pts, and on the inferior set 2.7% ± 0.6 pts. The Fano and cross-entropy bounds are 0.01 and 0.00 bits on the superior set. These two bounds show no information.

The confusion-matrix numbers disagree. Maximal leakage is 3.70 ± 0.12 bits on the superior set and 3.55 ± 0.04 bits on the inferior set. The plug-in value is 2.11 ± 0.11 and 1.87 ± 0.03 bits. The null values are 1.01 and 1.84 bits for maximal leakage, and 0.15 and 0.53 bits for the plug-in. The plug-in values are far above their null values. Maximal leakage is above its null by 2.69 and 1.71 bits.

I read this as follows. The model's answers depend on the site, but not in the way the labels say. Maximal leakage and the plug-in value do not depend on the names of the guesses, so they count this dependence. A guesser that knew the map from its labels to the sites would reach values like these. DF as trained does not. I did not build such a guesser, so this is an explanation and not a measurement.

So I cannot say that the leakage is near zero here. I can say that DF as trained recovers almost nothing. The plug-in value is also above log2(M · acc). The exact orderings above allow this.

### Open world and the base rate

![Base rate](figures/leak_base_rate.png)

*Figure 4. Precision of the threshold method against the base rate, and the maximal leakage of the closed-world confusion matrix.*

The threshold method keeps a true positive rate of 92.8% ± 0.4 pts and a false positive rate of 1.04% ± 0.04 pts. Its precision falls from 98.9% ± 0.0 pts at 1:1 to 47.1% ± 0.9 pts at 100:1 and 8.2% ± 0.3 pts at 1000:1. The maximal leakage of the closed-world confusion matrix is 6.64 ± 0.00 bits at every base rate, because the formula does not use the prior over sites. I do not mix the open world into the 100-site numbers. This figure only shows that precision depends on the base rate and maximal leakage does not.

### Per site

![Per site](figures/leak_per_site.png)

*Figure 5. Left: bits of information about each site, from the cross-entropy, mean of 3 seeds. Right: recall of each site against those bits.*

The per-site information is log2 M − CE_x, where CE_x is the cross-entropy on the traces of site x. Its mean over sites is the cross-entropy bound. The lowest site is dictionary.com with 6.11 bits and a recall of 89.6%. 99 of 100 sites are within 0.2 bits of log2 M. The Spearman rank correlation between per-site recall and bits is 0.83.

## Limits

- Every value is a lower bound on what the trace leaks. It comes from a finite test set and one guesser, DF.
- A lower measured leakage after a change does not prove the traces leak less. A better guesser might recover it. The Drift90 case shows this: DF's accuracy is near chance, but a relabelled DF would do better.
- Maximal leakage and the plug-in value are biased upward on small test sets. The null column shows the size of the bias. It is largest for Drift90 inferior, which has few traces per site.
- The prior is uniform over the sites in the test set. A real user does not visit sites with equal probability.
- The drift and Drift90 sets contain fewer sites than the 100 classes, so the numbers are not directly comparable to the closed world. I give the share of log2 M for this reason.
- Three seeds give rough standard deviations.

## Rebuild

```bash
uv run python -m df_repro.leakscores --runs runs      # full log-softmax, needs the weights and data (inference only)
uv run python -m df_repro.leakstudy --runs runs --out runs/leakage.json --figures docs/figures --doc docs/leakage.md
```
