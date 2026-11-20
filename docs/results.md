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

## Reproduce

```bash
uv run python -m df_repro.train        # writes runs/awf100/{df_awf100.pt,metrics.json}
```
