# Open world with realistic base rates

Stage 2 of the project: relax DF's closed-world assumption. **Status: code written and unit-tested
on synthetic traces only. No real open-world run has been done yet** (the real file is not
downloaded; see "Data" below), so this note contains no real results.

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
is the closed-world model of stage 1 (`runs/awf100/df_awf100.pt`). The DF paper instead adds
unmonitored traces to training as an extra class ("Standard model"); that is a possible later variant.

## 4. How the evaluation works (`df_repro/openworld.py`)

1. Monitored traces: the closed-world file's validation split (to choose tau) and test split (to report).
2. Unmonitored traces: a random sample of the open-world pool, split 20% validation / 80% test
   (`split_unmonitored`, seed 0). The model never trained on any of them.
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

## 5. Data

* Monitored sites: the same 100-site AWF closed-world file as stage 1.
* Unmonitored pool: `tor_open_400000w.npz` on the same host. HEAD request: 105,724,222 bytes
  (about 100.8 MiB). Its first bytes and zip directory were read with HTTP range requests (a few KB):
  `data` is int16 `[399989, 5000]`, deflate-compressed (so it is slower to read than the closed-world
  file; 2 GB as int8 if kept whole; decompression time not measured), and there is a `labels` array of
  4,359,876 bytes uncompressed.
* **Unverified:** the contents of `labels` (assumed one site per trace) and whether any pool site is also
  one of the 100 monitored sites. The loader (`load_unmonitored`) never reads `labels`, it keeps only a
  random `--max-unmonitored` traces (default 100,000) and calls them all unmonitored (label -1).
  Overlap with monitored sites, if any, would make FPR look worse than the truth, and should be
  checked after download.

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
