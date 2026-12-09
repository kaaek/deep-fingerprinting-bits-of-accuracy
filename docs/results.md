# Results

Every number here comes from a file under `runs/`. I checked each one against `metrics.json`, `openworld/results.json`, `standard/results.json`, `multiseed.json` and `drift.json`. Method and jargon are in `open-world.md`.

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

## 5. Overlap check

92 of the 100 monitored sites also appear in the unmonitored pool, as 92 of 399,989 pool traces. The effect was measured on the old 100,000-trace run (seed 0, 80,000 unmonitored test traces, tau 0.9999992847). The full-pool seeds do not use `--exclude-overlap`.

| Pool | FPR | False alarms | Precision 100:1 | Precision 1000:1 |
|---|---|---|---|---|
| All sites | 1.055% | 844 | 46.79% | 8.08% |
| Overlap removed | 1.035% | 828 | 47.26% | 8.22% |

The difference is smaller than the seed-to-seed spread. I ignore it.

## 6. How to reproduce

Commands are in `README.md`. In short:

```bash
for s in 0 1 2; do
  uv run python -m df_repro.train     --seed $s --out-dir runs/seed$s
  uv run python -m df_repro.openworld --seed $s --weights runs/seed$s/df_awf100.pt --out-dir runs/seed$s/openworld
  uv run python -m df_repro.standard  --seed $s --out-dir runs/seed$s/standard
done
uv run python -m df_repro.drift
uv run python -m df_repro.aggregate --seeds 0 1 2
```

Each training run takes about 75 minutes on my GPU. To rebuild the tables from saved scores only, I run `python -m df_repro.regen`. With `--report docs/report.html` it also redraws every figure into `docs/figures/` (PNG and PDF). The plotted numbers are the stored ones: the figure code only draws what it is given.
