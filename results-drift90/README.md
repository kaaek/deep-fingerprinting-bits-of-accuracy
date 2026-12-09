# Cross-dataset test on Drift90

This folder is self-contained. The figure is in `figures/` as PNG (to view) and PDF (vector). The numbers come from `runs/crossdata.json`, and `docs/results.md` section 7 holds the full tables.

## Question

My DF models reach 99.5% accuracy on test traces from their own crawl. After 6 weeks of drift they still reach 90.6%. I ask what happens on a different Tor crawl, made years later by other people. I test the same models with no retraining.

## Approach

**Data.** The other crawl is NetCLR "Drift90" (Bahramali, Bozorgi, Houmansadr, CCS 2023, MIT licence). The file has 93 sites. 57 of them are among my 100 monitored sites, matched by site name. I keep their traces and drop the rest.

The file has two test sets, "superior" and "inferior". I keep them apart. Per the NetCLR paper, superior traces come from fast downloads (at least 40 kB/s) and inferior ones from slower downloads.

| Test set | Traces in file | Traces kept (57 shared sites) |
|---|---|---|
| Superior | 21,430 | 15,382 |
| Inferior | 6,882 | 5,450 |

**Models and seeds.** I use the closed-world DF models of seeds 0, 1 and 2, trained on the AWF crawl of Rimmer et al. I do no retraining and no fitting of any kind. I report the mean and standard deviation over the 3 seeds.

**Module.** `src/df_repro/crossdata.py` produces the numbers. It writes `runs/crossdata.json` and the per-trace scores `runs/seedN/scores/crossdata.npz`. `Drift90.npz` has sha256 `91362d6795fe823397fdc067f81946690ed2de771554812e5d788b33b71c2d22`. It lives in the gitignored `data/drift/` folder.

**Rebuild.** To run the test I use these commands:

```bash
mkdir -p data/drift
curl -fL -o data/drift/Drift90.npz \
  https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/artifacts/datasets/drift/Drift90.npz
uv run python -m df_repro.crossdata
```

To rebuild the tables and the figure from the saved scores, without a GPU, I use:

```bash
uv run python -m df_repro.regen --runs runs --seeds 0 1 2 --report docs/report.html
```

**Two accuracies.** "100 classes" is the arg-max over all 100 outputs. "57 shared classes only" is the arg-max over the logits of the 57 shared classes. It ignores the other 43.

**Caveats.** They matter as much as the numbers.

- The crawls are years apart. NetCLR says Drift90 is more than 5 years after the AWF crawl. My time-drift files are at most 6 weeks old, so this is not a larger version of that test.
- The browser differs. Drift90 used Tor Browser 11.0.10. The AWF crawl used Tor Browser 6.5.
- Drift90 estimates cells from TLS record lengths, and it drops very short traces. Rimmer et al. processed the AWF crawl in another way. The traces look different at the cell level. For example, many Drift90 traces start with an incoming cell. I cannot tell how much of the drop is this and how much is real change.
- Only 57 of the 100 monitored sites are shared. The 43 other classes can only be wrong answers here.
- "Superior" and "inferior" are NetCLR's split by download speed. The AWF data was not split this way. I do not know which side it resembles more.
- I do no retraining. I also did not train on Drift90 and test on AWF, which would be a fair control.
- Drift90 has 93 sites in the file, and the NetCLR paper says 90. I did not find out why.
- Another worker checked that no Drift90 trace is byte-identical to an AWF trace. I did not repeat that check.
- This is a cross-crawl test. It is not a clean time-drift test.

## Answer

The models do not transfer. Accuracy on Drift90 is within about 1 point of chance.

![Accuracy on the same crawl, 6 weeks later, and on Drift90](figures/crossdata_accuracy.png)

*Figure 1. Accuracy on the AWF test split, on AWF traces 6 weeks later, and on Drift90 (mean of 3 seeds, bars show one standard deviation). Chance is 1% over 100 classes and about 1.8% over 57. Files: `figures/crossdata_accuracy.png` and `.pdf`.*

Mean ± std over seeds 0 to 2:

| Test set | 100 classes | 57 shared classes only | Predicted a site not in Drift90 | Mean max softmax | Right site above tau |
|---|---|---|---|---|---|
| Superior | 2.32% ± 0.13 pts | 2.97% ± 0.07 pts | 28.3% ± 4.4 pts | 0.64 ± 0.05 | 0.00% |
| Inferior | 1.85% ± 0.39 pts | 2.98% ± 0.41 pts | 41.4% ± 2.4 pts | 0.60 ± 0.05 | 0.00% |

Per seed (seeds 0 / 1 / 2):

| Test set | 100 classes | 57 shared classes only | Predicted a site not in Drift90 |
|---|---|---|---|
| Superior | 2.19% / 2.31% / 2.45% | 2.89% / 3.00% / 3.02% | 28.4% / 32.6% / 23.9% |
| Inferior | 1.41% / 2.00% / 2.15% | 2.51% / 3.21% / 3.23% | 43.0% / 42.4% / 38.6% |

"Right site above tau" uses the stored threshold of each seed (0.9999975, 0.9999946, 0.9999957). No Drift90 trace has both the right site and a confidence of at least tau. So the recall is 0% for every seed.

All test conditions side by side (accuracy over 100 classes):

| Test traces | Accuracy | Right site above tau |
|---|---|---|
| AWF test split (same crawl) | 99.52% ± 0.09 pts | not computed here |
| AWF drift, 10 days | 98.77% ± 0.16 pts | 86.56% ± 0.98 pts |
| AWF drift, 6 weeks | 90.59% ± 0.39 pts | 64.95% ± 1.93 pts |
| Drift90 superior | 2.32% ± 0.13 pts | 0.00% |
| Drift90 inferior | 1.85% ± 0.39 pts | 0.00% |

Per-site accuracy on the 57 shared sites (mean over seeds):

- On superior traces, 30 of 57 sites score exactly 0%. The median site scores 0%. Only 3 sites reach 10%.
- The best superior sites are amazon.com (36.8%), exoclick.com (34.8%) and zippyshare.com (21.9%).
- On inferior traces, 36 of 57 sites score 0%. The best are amazon.com (24.5%), stackexchange.com (19.5%) and exoclick.com (13.7%).
- The full list is in `runs/crossdata.json`, under `summary.per_site`.

What I read from this:

- Limiting the logits to the shared classes adds only about one point. So the loss is not only the 43 missing classes.
- The models stay fairly sure of themselves, with a mean max softmax of 0.6. Their answers are wrong, and the confidence gives no warning.
- I cannot split the drop into real change and differences in crawler, browser and processing. This is why I call it a cross-crawl test.
