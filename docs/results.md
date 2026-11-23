# Results: closed-world DF, PyTorch, AWF-100 dataset

**This is an approximate comparison, not an exact reproduction.** DF's own dataset is no
longer downloadable, so the model (exactly as the paper describes it) was trained on the
public KU Leuven/AWF set `tor_100w_2500tr.npz` (100 sites, ~2,500 traces each). See
`README.md` for source, size and checksum.

| | This repo | DF paper (Table 2) |
|---|---|---|
| Dataset | AWF, 100 sites x ~2,500 | DF crawl, 95 sites x 1,000 |
| Train / valid / test | 199,983 / 25,000 / 25,000 (8:1:1, seed 0) | 8:1:1 of 95,000 |
| Epochs, batch, optimiser | 30, 128, Adamax lr 0.002 | same |
| **Test accuracy** | **99.58%** (24,895 / 25,000) | 98.3% |
| Train accuracy (first 10k, eval mode) | 99.99% | training/test gap < 2% |
| Validation accuracy, last epoch | 99.52% | - |

Run details (`runs/awf100/metrics.json`, gitignored): 4,469 s on an RTX 3050 Laptop GPU
(~150 s/epoch), peak GPU memory 1.1 GB at the paper's batch size 128 (so no batch-size
change was needed), single run with seed 0, final-epoch weights, test set evaluated once.
The binomial 95% interval on the test accuracy is about +-0.08 points; seed-to-seed
variation was not measured.

## How to read the number

* It lands in the same range as the paper (both are about 98-100%): the architecture works
  in PyTorch and the pipeline is sound. It does **not** show that the paper's exact figure
  was reproduced; 99.6% vs 98.3% should not be read as "we beat the paper".
* Reasons ours is plausibly higher, none tested: 2,000 training traces per site vs 800 in
  the paper (the paper's Fig. 5 shows accuracy rising with training size); a different crawl,
  site list and Tor Browser version; our split is IID random over one pool, so near-duplicate
  loads of a page collected close in time can fall on both sides of the split.
* This is the closed-world, undefended, IID-split setting, which is the most favourable one
  for the attacker. The follow-up experiments (open-world base rates, time drift, fewer
  training traces; see section 7 of `df-notes.md`) are what test how much of this survives.
* Epoch 1 already reached 96.3% validation accuracy and epoch 2 98.0%; validation accuracy
  plateaued at about 99.5% from roughly epoch 20.

## Open world (stage 2)

The same weights, with no retraining, were evaluated against 100,000 sampled unmonitored traces
from `tor_open_400000w.npz` using a max-softmax threshold (details and caveats in
`docs/open-world.md`, section 7). tau was chosen on validation data as the smallest value with
FPR <= 1%, which gave tau = 0.9999992847 (evaluated at that exact value). On the test split that gives TPR 92.8% and FPR 1.06%
(an earlier run at the rounded 0.999999 gave 93.6% and 1.15%).
Precision (alarm is a real monitored visit) by unmonitored:monitored ratio:

| 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|
| 98.9% | 89.8% | 46.8% | 8.1% |

The 99.6% closed-world accuracy therefore does not carry over: at a 100:1 base rate fewer than
half the alarms are correct, and at 1000:1 about 1 in 12. The 100:1 and 1000:1 figures are
reweighted estimates from one run (one seed, ~844 false alarms), not measured on a mixed test set.
Overlap check: 92 of the 100 monitored sites also appear in the pool (92 of 399,989 pool traces; 23 of the
100,000 sampled). Excluding them lowers test FPR from 1.055% to 1.035% (844 -> 828 false alarms) and moves precision
to 98.9% / 90.0% / 47.3% / 8.2%, so the overlap was real but made no meaningful difference (`docs/open-world.md`, section 8).

## Multi-seed (seeds 0, 1, 2, full unmonitored pool)

Seeds 0, 1, 2, each retrained from scratch with one `--seed` (monitored split, unmonitored validation/test split,
initial weights, epoch shuffle, dropout) and evaluated on the whole ~400,000-trace pool (80% = 319,991 test traces
per seed, tau from the other 20%). Protocol and commands: `docs/open-world.md`, section 8a. Aggregate
(`python -m df_repro.aggregate`, written to `runs/multiseed.json`), mean and sample std (ddof=1):

| metric | mean | std | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| closed-world test accuracy | 99.52% | 0.09 pts | 99.61% | 99.43% | 99.52% |
| tau | 0.9999959469 | 1.45e-06 | 0.9999974966 | 0.9999946356 | 0.9999957085 |
| TPR | 92.81% | 0.38 pts | 92.49% | 92.72% | 93.24% |
| FPR | 1.04% | 0.04 pts | 0.99% | 1.05% | 1.08% |
| false alarms | 3334.0 | 136.3 | 3183 | 3371 | 3448 |
| precision 1:1 | 98.89% | 0.04 pts | 98.94% | 98.88% | 98.86% |
| precision 10:1 | 89.91% | 0.34 pts | 90.29% | 89.80% | 89.64% |
| precision 100:1 | 47.13% | 0.94 pts | 48.18% | 46.81% | 46.39% |
| precision 1000:1 | 8.19% | 0.28 pts | 8.51% | 8.09% | 7.96% |

**Seed 0 reproduction check.** Old weights on the same 100,000 sample: tau 0.9999992847, TPR 92.77%, FPR 1.055%,
precision 98.9/89.8/46.8/8.1%, identical to the earlier run. Retrained seed 0: closed-world accuracy 99.608% against
99.58% before (+0.03 pt, about 7 of 25,000 traces; same split, so the difference is GPU nondeterminism). The
open-world numbers differ from section 7 only because the pool is now 400k instead of a 100k sample
(seed 0: TPR 92.49%, FPR 0.99%, tau 0.9999975).

## Standard model (101 outputs, unmonitored as a class)

Same DF network and hyperparameters; trained on the monitored training part plus about 71k unmonitored pool traces
(8/9 of the 20% non-test part), validation (monitored valid + ~8k unmonitored) used to keep the best-accuracy epoch (29, 30, 30).
Scored on the same test traces as the threshold method. Mean ± std over seeds 0-2 (`runs/seedS/standard/results.json`):

| method | TPR | FPR | prec 1:1 | prec 10:1 | prec 100:1 | prec 1000:1 |
|---|---|---|---|---|---|---|
| threshold (tau on validation) | 92.81% ± 0.38 | 1.04% ± 0.04 | 98.9% ± 0.0 | 89.9% ± 0.3 | 47.1% ± 0.9 | 8.2% ± 0.3 |
| Standard, arg-max | 99.43% ± 0.03 | 2.01% ± 0.11 | 98.0% ± 0.1 | 83.2% ± 0.7 | 33.1% ± 1.2 | 4.7% ± 0.2 |
| Standard, tau for 1% validation FPR | 99.07% ± 0.06 | 1.03% ± 0.06 | 99.0% ± 0.1 | 90.5% ± 0.5 | 49.0% ± 1.5 | 8.8% ± 0.5 |

At arg-max the Standard model catches nearly every monitored visit but raises about twice the false alarms of the
threshold method, so its precision at high base rates is lower. With tau chosen on validation for 1% FPR (score = sum of
the 100 site probabilities) it has the same FPR as the threshold method with a much higher TPR (99.1% against 92.8%) and
slightly higher precision. Caveat: it saw unmonitored traces in training and the threshold method did not.

## Time drift (`tor_time_test*_200w_100tr.npz`)

Downloaded from tor-wf-dl.distrinet-research.be (5 files, 5.7 MB each). Each holds 200 sites x 100 traces; 96 of the 100
monitored sites are in them. **`tor_time_test3d` is byte-identical to the training crawl** (9,600 of 9,600 traces
also occur in `tor_100w_2500tr.npz`), so it is not a later test and is excluded. In the other files 120/95/87/96 traces
also occur there (exact duplicates, dropped). Models of seeds 0-2 (Standard: argmax over the 100 site outputs, "right
site" = argmax over all 101 equals the true site), mean ± std over seeds:

| age | traces/file | closed-world acc | right site above tau | Standard, right site (arg-max) |
|---|---|---|---|---|
| 10d | 9480 | 98.77% ± 0.16 | 86.56% ± 0.98 | 97.45% ± 0.39 |
| 2w | 9505 | 94.54% ± 0.47 | 74.12% ± 1.08 | 92.45% ± 0.56 |
| 4w | 9513 | 91.78% ± 0.25 | 66.94% ± 1.47 | 87.57% ± 0.49 |
| 6w | 9321 | 90.59% ± 0.39 | 64.95% ± 1.93 | 86.59% ± 0.76 |

Accuracy falls with age from 99.5% (same-crawl test) to about 91% after 6 weeks; the threshold method loses much more
(right site above tau: 65% at 6 weeks). The Standard model degrades a little less, and calls 2% / 7% / 11% / 11% of
monitored traces unmonitored at 10d / 2w / 4w / 6w. Ages are the file names, counted from the training crawl.

## Reproduce

```bash
uv run python -m df_repro.train        # writes runs/awf100/{df_awf100.pt,metrics.json}
```
