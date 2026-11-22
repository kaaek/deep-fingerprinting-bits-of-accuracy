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

## Multi-seed (seeds 0, 1, 2, full unmonitored pool): NOT RUN YET

Everything above is one run with seed 0 and a 100,000-trace pool sample. The code now supports
a single `--seed` that drives the monitored split, the unmonitored validation/test split, the initial
weights, the per-epoch shuffle and dropout, and the open-world evaluation uses the whole ~400,000-trace
pool. The protocol, the exact list of what a seed randomizes, and the commands to run are in
`docs/open-world.md`, section 8a. `uv run python -m df_repro.aggregate --seeds 0 1 2` prints the table
with these rows, each as mean, std and per-seed values:

| metric | mean | std | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| closed-world test accuracy, tau, open-world TPR, FPR, false alarms, precision at 1:1 / 10:1 / 100:1 / 1000:1 | not run | not run | - | - | - |

No numbers have been generated for this table; do not quote the single-run figures above as seed averages.

## Reproduce

```bash
uv run python -m df_repro.train        # writes runs/awf100/{df_awf100.pt,metrics.json}
```
