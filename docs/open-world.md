# Open world with realistic base rates

Stage 2 of the project: relax DF's closed-world assumption. **Status: run on the real unmonitored pool (section 7).** The code was first written and
unit-tested on synthetic traces; the real results are below, with caveats.

## 1. What changes compared with the closed world

Closed world: every test trace comes from one of the 100 monitored sites and the attacker only
has to say which. Open world: the victim also visits sites the attacker never trained on
("unmonitored"). The attacker must first decide *is this a monitored site at all?* and only then
*which one?* This note measures the first question, as the DF paper does (section 5.7, appendix B.2).

## 2. What "base rate" means, and why precision collapses

The **base rate** is how common monitored visits are among all visits. DF's open-world test
used 9,500 monitored and 20,000 unmonitored traces, roughly 2 unmonitored visits per monitored
one. A real user visits a huge number of sites and only a few are monitored, so the real ratio
could be 100:1 or 1000:1.

Two kinds of rates describe a classifier:

* **TPR (recall)**: of the monitored visits, the fraction flagged as monitored.
* **FPR**: of the unmonitored visits, the fraction wrongly flagged as monitored.
* **Precision**: of everything flagged as monitored, the fraction that really was monitored.
  This is what an attacker acting on an alarm cares about.

TPR and FPR are measured *within* each group, so they do not change when you add more traffic of
the other group. Precision mixes the groups, so it does:

    precision = TPR / (TPR + ratio * FPR)        ratio = unmonitored visits per monitored visit

**Worked example.** Take a good-looking classifier: TPR 95%, FPR 1% (it is wrong on only 1 in
100 unmonitored traces). Per monitored visit, you get 0.95 true alarms and `ratio x 0.01` false ones:

| unmonitored : monitored | true alarms | false alarms | precision |
|---|---|---|---|
| 1 : 1 | 0.95 | 0.01 | 0.99 |
| 10 : 1 | 0.95 | 0.10 | 0.90 |
| 100 : 1 | 0.95 | 1.00 | 0.49 |
| 1000 : 1 | 0.95 | 10.00 | 0.09 |

At 1000:1, 91 of every 100 alarms are false, although the per-trace error rate on unmonitored
traffic never changed. This is the base-rate fallacy the DF paper warns about when it prefers
precision-recall curves to ROC curves.

## 3. The decision rule: a confidence threshold

The closed-world DF model ends in a softmax: 100 probabilities that sum to 1. We take the largest
one, the model's **confidence**. The rule is:

* confidence >= tau: answer with the most probable monitored site;
* confidence < tau: answer "unmonitored".

Low tau (0) never rejects, so it is the plain closed-world model and flags every unmonitored trace
as monitored (FPR 100%). Raising tau lowers FPR (fewer false alarms) and TPR (some real monitored
visits are rejected too): it trades precision against recall. The model is **not retrained**; it
is the closed-world model of stage 1 (`df_awf100.pt`, the stage 1 weights). The DF paper instead adds
unmonitored traces to training as an extra class ("Standard model"); that is a possible later variant.

## 4. How the evaluation works (`df_repro/openworld.py`)

1. Monitored traces: the closed-world file's validation split (to choose tau) and test split (to report).
2. Unmonitored traces: the open-world pool (the whole ~400,000-trace pool by default; `--max-unmonitored N` takes a random sample
   instead), split 20% validation / 80% test (`split_unmonitored`, seeded by `--seed`). The model never trained on any of them.
3. For several tau values, count TP/FN on monitored test traces and FP/TN on unmonitored test traces,
   giving TPR and FPR. **tau is picked on validation data** (smallest tau with validation FPR <= 1%,
   `--target-fpr`) and then reported on the test data, so the test set does not influence it. Fixed
   taus (0, 0.5, 0.9, 0.99, 0.999) are reported alongside.
4. **Ratios by reweighting.** The pool is far smaller than 1000 x 25,000 monitored traces, so we do not
   build test sets with a given mix. We measure TPR and FPR once and compute precision for 1:1, 10:1,
   100:1, 1000:1 with the formula above. This is exact in expectation if monitored visits are spread
   evenly over sites and unmonitored visits resemble the pool.
5. Outputs in `runs/openworld/` (gitignored): `results.json`, `table.md`, `open_world.png`
   (left: precision vs ratio per tau; right: precision-recall curve per ratio).

The table also has **site recall**: the fraction of monitored traces flagged monitored *and* given
the right site. The paper's binary TP does not require the right site; site recall is the stricter number.

## 4a. What each run saves, and how to regenerate everything offline

Every stage saves its raw material, so no table, figure or report number needs a rerun. `runs/` is gitignored and big
runs live on the large partition (the backfilled seeds are in `/home/khalil/Data/firstmate/projects/df-open-world/runs/`;
point `--out-dir` / `--run-dir` there, `/home` has only a few GB free). One seed directory `runs/seedN/` holds:

| file | written by | content |
|---|---|---|
| `metrics.json`, `train_history.json` | `train` | per epoch: train loss, valid loss and accuracy, train accuracy (first 10k traces), learning rate, epoch seconds |
| `openworld/results.json`, `table.md` | `openworld` | tau grid rows incl. the exact selected tau, TPR/FPR, site recall, per-ratio precision, TP/FN/FP/TN counts, false alarms |
| `scores/threshold.npz` + `.json` | `openworld` | per trace, for monitored valid/test and unmonitored valid/test: true label (monitored) or pool row (unmonitored), predicted site, `conf` (float32 max-softmax, the value tau is compared with), `margin` (top-1 minus top-2 logit), `lse_gap` (log((1-conf)/conf), keeps the resolution near 1) |
| `standard/results.json`, `standard/train_history.json`, `scores/standard.npz` + `.json` | `standard` | Standard model: arg-max class, best site, unmonitored probability `p_unm`, `site_score` (sum of the 100 site probabilities), `logit_gap`, `p_max`, per split |
| `scores/drift.npz` + `.json` | `drift` | both models on each time-drift file: true site, predictions and scores per trace |

The `.json` next to each `.npz` is a manifest: shapes, dtypes, sha256, seed, git commit, weights checksum, date, command line.
Storage is about 11 MB per seed for the 450k open-world traces of both models, plus drift (float32 scores, int16 classes, `savez_compressed`).

Rebuild from those files only (no weights, no GPU, no dataset):

    uv run python -m df_repro.regen --run-dir <runs>/seed0                      # -> <runs>/seed0/regen/
    uv run python -m df_repro.regen --runs <runs> --seeds 0 1 2 --report report.html   # all seeds, drift, multiseed, report

Regeneration never overwrites the stored files; it compares every number with them and prints any mismatch (exit code 1).
Runs made before logging existed are completed from their weights with `python -m df_repro.backfill --src-run runs/seed0
--run-dir <big partition>/seed0 --seed 0` (one inference pass on the GPU, then `python -m df_repro.drift --runs <runs>`).
Backfilled runs lack train accuracy, learning rate and epoch time, which were never recorded; `train_history.json` says so.

## 5. Data

* Monitored sites: the same 100-site AWF closed-world file as stage 1.
* Unmonitored pool: `tor_open_400000w.npz` on the same host. HEAD request: 105,724,222 bytes
  (about 100.8 MiB). Its first bytes and zip directory were read with HTTP range requests (a few KB):
  `data` is int16 `[399989, 5000]`, deflate-compressed (so it is slower to read than the closed-world
  file; 2 GB as int8 if kept whole; decompression time not measured), and there is a `labels` array of
  4,359,876 bytes uncompressed.
* **Labels (checked, section 8):** `labels` is one site name per trace, 399,989 distinct names (one trace per
  site). The loader (`load_unmonitored`) does not read it by default: it keeps the whole pool by default (`--max-unmonitored 0`; N keeps a random
  N traces, and 100,000 was the default for the section 7 results) and calls them all unmonitored (label -1). **92 of the 100 monitored sites also
  appear in the pool**, 92 traces in total; `--exclude-overlap` drops them (section 8).

## 6. Design choices and ambiguities

* **Threshold on max softmax** is the simplest rule and is known to be imperfect: a network can be
  confidently wrong on traces unlike anything it saw. Expect FPR to fall slowly as tau rises.
* **Monitored set is 100 sites**, not the paper's 95 (dataset difference, as in stage 1).
* **Validation is the only tuning data**: tau, the 1% target and the 20/80 pool split are our choices,
  not the paper's (the paper tuned thresholds per attack for "high TPR and low FPR").
* **FPR resolution**: with ~80,000 test unmonitored traces FPR below about 1e-4 is poorly measured; at
  1000:1 the precision estimate is dominated by that noise. Seed-to-seed variation was not measured.
* **Same crawl conditions.** Monitored and unmonitored traces come from the same crawling setup, a
  favourable condition (no time drift, see stage 3 ideas in `df-notes.md`).
* **Unmonitored traffic is assumed homogeneous.** Real users repeat visits to a few popular sites,
  which would not look like one visit each to 400,000 sites.

## 7. Real results (closed-world weights, no retraining)

Run: `df_repro.openworld` with the stage 1 weights (test accuracy 99.58%), the AWF-100 file for the
monitored traces and 100,000 randomly sampled traces (the default cap; seed 0) from
`tor_open_400000w.npz` as unmonitored, split 20,000 validation / 80,000 test. Monitored
test set: 25,000 traces. Wall time about 1 to 2 minutes on the RTX 3050 including reading the pool.
Outputs: `runs/openworld/{results.json,table.md}` (gitignored); plot copied to `docs/open-world.png`.

**Threshold choice.** The rule "smallest tau with validation FPR <= 1%" selected
**tau = 0.9999992847** (printed as 0.999999 elsewhere). That is the very top of the softmax range: the closed-world model is
extremely confident on many unmonitored traces too, so only a near-1 threshold rejects them. Every
softmax output is float32, so confidences this close to 1 are near the numerical resolution; the
result is sensitive to the exact tau. The evaluation uses this exact value; an earlier version of this run
evaluated at the rounded 0.999999 and reported different (slightly higher TPR and FPR) numbers, see below.

| tau | TPR | FPR | site recall | prec 1:1 | prec 10:1 | prec 100:1 | prec 1000:1 |
|---|---|---|---|---|---|---|---|
| 0 (plain closed world) | 1.0000 | 1.00000 | 0.9958 | 0.500 | 0.091 | 0.010 | 0.001 |
| 0.5 | 0.9987 | 0.79963 | 0.9955 | 0.555 | 0.111 | 0.012 | 0.001 |
| 0.9 | 0.9939 | 0.41087 | 0.9925 | 0.708 | 0.195 | 0.024 | 0.002 |
| 0.99 | 0.9900 | 0.21686 | 0.9893 | 0.820 | 0.313 | 0.044 | 0.005 |
| 0.999 | 0.9837 | 0.10969 | 0.9836 | 0.900 | 0.473 | 0.082 | 0.009 |
| **0.9999992847 (selected)** | **0.9277** | **0.01055** | 0.9277 | **0.989** | **0.898** | **0.468** | **0.081** |

![precision vs base rate](open-world.png)

**Reading it.**

* At the selected tau the attacker flags 92.8% of monitored visits and 1.06% of unmonitored ones
  (test FPR 1.06% against the 1% validation target; 80,000 unmonitored test traces, so about
  844 false alarms). Site recall equals TPR: every accepted monitored trace was also assigned the
  right site.
* Precision falls with the base rate as predicted by section 2: 98.9% at 1:1, 89.8% at 10:1,
  **46.8% at 100:1 and 8.1% at 1000:1**. At 1000:1 about 92 of 100 alarms are false.
* Lower, more common thresholds are much worse: at tau = 0.99 (a typical "confident" cutoff)
  FPR is 21.7% and precision at 100:1 is 4.4%. The closed-world model is confident on many
  traffic patterns it never saw, which is the weakness of the max-softmax rule noted in section 6.

**Change from the rounded-threshold run.** The first run evaluated at tau = 0.999999 (rounded) instead of
the selected 0.9999992847: TPR 93.6%, FPR 1.15%, precision 98.8 / 89.1 / 44.9 / 7.5% at 1:1, 10:1, 100:1,
1000:1. At the exact threshold: TPR 92.8% (-0.8 points), FPR 1.06% (-0.09 points), precision 98.9 / 89.8 /
46.8 / 8.1% (+0.1, +0.7, +1.9, +0.6 points). The rounding mattered because so many confidences sit between the two values;
the qualitative conclusions are unchanged. `docs/open-world.png` was not regenerated (matplotlib is not installed and
the environment is offline at that time), so it showed the rounded-threshold run. (Regenerated later at the exact threshold, see section 8.)

**Caveats.**

* Precision at 10:1 and above is computed by reweighting TPR and FPR (section 4), not by a test set with that mix.
  At 1000:1 the estimate depends on an FPR of about 1e-2 measured from ~844 events, so it carries
  sampling noise (a binomial interval on FPR of roughly +-0.07 percentage points, which moves the 1000:1 precision by
  about +-0.5 points). Seed-to-seed variation (pool sample, split) was not measured, and only 100,000 of
  the ~400,000 pool traces were used.
* tau was selected on 20,000 validation unmonitored traces; test FPR landed slightly above the target.
* Pool sites do overlap the monitored sites (92 of 100), but only 23 of the 100,000 sampled pool traces are
  affected, so the effect on FPR is negligible; see section 8.
* Monitored and unmonitored traces come from the same crawl setup and the unmonitored traffic is
  one visit per site, which is favourable to the attacker compared with real browsing.
* Not tested: DF's "Standard model" with an unmonitored class, other score functions, or other seeds.

## 8a. Multi-seed protocol (full pool, seeds 0, 1, 2)

Sections 7 and 8 come from one run (seed 0, a 100,000-trace sample). The multi-seed experiment repeats
the whole pipeline for seeds 0, 1, 2 on the **whole** unmonitored pool, with the same 20% validation /
80% test split and tau chosen on validation data (smallest tau with validation FPR <= 1%), evaluated at
that exact tau. Each metric is reported as mean and sample standard deviation (ddof=1) over the seeds,
with the per-seed values and the false-alarm count. The results (seeds 0-2, run 2026-11-23) are in `docs/results.md`.

**What one seed randomizes** (a single `--seed S`, passed to both `train` and `openworld`):

1. Which monitored traces go to train / validation / test (stratified 8:1:1 per site; `stratified_split`).
2. Which pool traces form the unmonitored validation part (20%, picks tau) and which the test part (80%; `split_unmonitored`).
3. The network's initial weights (`torch.manual_seed`).
4. The order of the training traces in each epoch (`np.random.seed`, drawn by `np.random.permutation`).
5. Which units dropout switches off (`torch.manual_seed`, same generator as 3).

Not randomized: the architecture, hyperparameters, the pool file itself, and GPU-kernel nondeterminism
(cuDNN can make two runs of one seed differ in the last digits). `openworld` refuses weights whose
`metrics.json` records a different seed, because the monitored test set of seed A overlaps the training
set of seed B. Seed 0 keeps the old behaviour (the previous constant `SPLIT_SEED = 0`), so the monitored and
unmonitored splits are identical to the earlier runs; only the pool size default changed.

**Commands** (data paths as in the README; each training run is about 75 minutes on the RTX 3050):

```bash
export PYTHONPATH=src
# 0. reproduction check of the old result (existing weights, 100k sample, seed 0): expect tau 0.9999992847,
#    TPR 92.8%, FPR 1.06%, precision 98.9/89.8/46.8/8.1% (section 7)
uv run python -m df_repro.openworld --max-unmonitored 100000 --seed 0 --out-dir runs/check
# 1. seeds 0, 1, 2, sequentially (train, then evaluate on the full pool)
for s in 0 1 2; do
  uv run python -m df_repro.train --seed $s --out-dir runs/seed$s
  uv run python -m df_repro.openworld --seed $s --weights runs/seed$s/df_awf100.pt --out-dir runs/seed$s/openworld
done
# 2. aggregate: prints the mean/std table, writes runs/multiseed.json
uv run python -m df_repro.aggregate --seeds 0 1 2
# 3. optional overlap check on the full pool: add --exclude-overlap to the openworld command (new --out-dir)
# 4. regenerate the plot (needs matplotlib) for one seed: openworld writes runs/seedS/openworld/open_world.png;
#    copy the seed 0 one to docs/open-world.png
```

`docs/open-world.png` was regenerated from the seed 0 run on the full pool (`runs/seed0/openworld/open_world.png`).
The left panel also shows the Standard model (arg-max, and tau for 1% validation FPR; mean over seeds 0-2 of the stored
`runs/seedS/standard/results.json`) and the figure is redrawn offline by `python -m df_repro.regen --runs runs`.
The Standard model is `python -m df_repro.standard`, the time-drift evaluation `python -m df_repro.drift`, and
`python -m df_repro.report` renders `docs/report.html` from the results files.

## 8. Overlap between the unmonitored pool and the monitored sites

**Question.** Does the unmonitored pool contain sites that are also among the 100 monitored sites? If so, a
pool trace of a monitored site is not really "unmonitored", and when the model correctly recognises it, we
count a false alarm that is in fact a right answer, so the FPR would look worse than it truly is.

**What was compared.** The `labels` arrays of both files (site names such as `google.com`), read once from the
local files with the whitelisted unpickler already used for the closed-world file (no `allow_pickle`).
Names were compared after lowercasing and stripping a leading `http(s)://`, `www.` and trailing `/`;
this changed nothing, since both files use plain registered names, so exact and normalized matches agree
(a looser "same first label" comparison also gave the same 92).

**Finding.** The pool has 399,989 traces with 399,989 distinct site names (one trace per site). **92 of the 100 monitored sites are
in the pool**, so **92 pool traces (0.023%) belong to monitored sites**. The 8 monitored sites not in the pool are
extratorrent.cc, facebook.com, feedly.com, hola.com, nicovideo.jp, onedio.com, oracle.com, outbrain.com.
In the 100,000-trace sample used for the evaluation, 23 traces are affected (4 validation, 19 test).

**Option.** `python -m df_repro.openworld --exclude-overlap` drops those traces from the unmonitored pool *after* the
same random sample and the same 20/80 split are drawn, so everything else (seed, weights, tau procedure) is unchanged.
The code is `load_labels`, `normalize_site`, `overlapping_sites` in `data.py`.

**Before and after** (stage 1 weights, seed 0, same tau procedure; both runs selected tau = 0.9999992847 and evaluated at it):

| | unmonitored test traces | TPR | FPR | false alarms | prec 1:1 | prec 10:1 | prec 100:1 | prec 1000:1 |
|---|---|---|---|---|---|---|---|---|
| all pool sites (before) | 80,000 | 92.77% | 1.0550% | 844 | 98.88% | 89.79% | 46.79% | 8.08% |
| overlapping sites removed (after) | 79,981 | 92.77% | 1.0352% | 828 | 98.90% | 89.96% | 47.26% | 8.22% |

**Reading it.** Of the 19 overlapping test traces, 16 were flagged as monitored (844 -> 828 false alarms), i.e. they
were real monitored-site visits, so the old FPR was too high by about 0.02 percentage points. Precision at 100:1 rises by
0.5 points and at 1000:1 by 0.1 points. TPR is unchanged (the monitored test set is untouched). This is well inside
the sampling noise estimated in section 7, so the conclusions do not change; the corrected figures are the second row.
With only ~1 trace per site in the pool, this check cannot say whether the pool traces of an overlapping site look like the
monitored traces of that site (same crawl, so likely).
