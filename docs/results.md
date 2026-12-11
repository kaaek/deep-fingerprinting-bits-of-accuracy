# Results

Every number is a placeholder like `{{closed.acc}}`. The pipeline fills it from the saved scores of one run (`python -m df_repro.report`). The filled copy is in `runs/<root>/report/results.md`. Values are means over seeds {{seeds}}, with the sample standard deviation over seeds in points. There are only {{n_seeds}} seeds, so the deviations are rough.

## 1. Closed world

The closed world is the setting of the DF paper: every test trace comes from one of the 100 monitored sites, and the test traces come from the same crawl as the training traces. The network has 100 outputs and the answer is the arg-max. The accuracy is the share of test traces with the right site.

The test accuracy is {{closed.acc}} ± {{closed.acc.sd}} points on {{closed.n_test}} test traces per seed. The paper reports 98.3% on its own 95-site dataset. I use the public AWF data of Rimmer et al., so the two numbers are close but not from the same experiment.

![Guessing curve](figures/fig01_guessing_curve.png)

*Figure 1. Probability that the true site is among the k best guesses, in each test setting.*

## 2. Open world, Standard model

The method, the decision rule, the scoring and the choice of tau are in `open-world.md`. Short version: the network has 101 outputs, the guesser answers with the arg-max site only if its probability is above tau, and tau is the smallest value with a validation FPR of at most {{ow.fpr_cap}}.

| Rule | Strict TPR | Detection rate | Misidentified | Called unmonitored | FPR |
|---|---|---|---|---|---|
| Arg-max (tau = 0) | {{am.strict_tpr}} ± {{am.strict_tpr.sd}} | {{am.detection}} ± {{am.detection.sd}} | {{am.misidentified}} ± {{am.misidentified.sd}} | {{am.called_unmonitored}} ± {{am.called_unmonitored.sd}} | {{am.fpr}} ± {{am.fpr.sd}} |
| Chosen tau | {{ow.strict_tpr}} ± {{ow.strict_tpr.sd}} | {{ow.detection}} ± {{ow.detection.sd}} | {{ow.misidentified}} ± {{ow.misidentified.sd}} | {{ow.called_unmonitored}} ± {{ow.called_unmonitored.sd}} | {{ow.fpr}} ± {{ow.fpr.sd}} |

| Precision at base rate | 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|---|
| Strict, arg-max | {{am.prec.strict.1}} | {{am.prec.strict.10}} | {{am.prec.strict.100}} | {{am.prec.strict.1000}} |
| Strict, chosen tau | {{ow.prec.strict.1}} | {{ow.prec.strict.10}} | {{ow.prec.strict.100}} | {{ow.prec.strict.1000}} |
| Detection precision, chosen tau | {{ow.prec.det.1}} | {{ow.prec.det.10}} | {{ow.prec.det.100}} | {{ow.prec.det.1000}} |

The chosen tau is {{ow.tau.s0}}, {{ow.tau.s1}} and {{ow.tau.s2}} for seeds 0, 1 and 2. The precisions at base rates above 1 are estimates from the measured rates. I did not build a test set with that mix. Figures 3 to 7 are in `open-world.md`.

## 3. Time drift

The test files hold traces of the same sites, collected 10 days, 2 weeks, 4 weeks and 6 weeks after the training crawl. I keep the monitored sites. The age is the file name, counted from the training crawl.

The file `tor_time_test3d` is byte-identical to the training crawl, so it is not a later test and I leave it out. In the other files I remove every trace that is an exact copy of a training trace. The numbers removed are {{drift.removed.10d}}, {{drift.removed.2w}}, {{drift.removed.4w}} and {{drift.removed.6w}} traces.

| Age | Traces | Closed-world accuracy | Standard: right site | Standard: wrong site | Standard: called unmonitored |
|---|---|---|---|---|---|
| Same crawl | {{drift.n.same}} | {{drift.closed.same}} ± {{drift.closed.same.sd}} | {{drift.std.same.right}} | {{drift.std.same.wrong}} | {{drift.std.same.called}} |
| 10 days | {{drift.n.10d}} | {{drift.closed.10d}} ± {{drift.closed.10d.sd}} | {{drift.std.10d.right}} | {{drift.std.10d.wrong}} | {{drift.std.10d.called}} |
| 2 weeks | {{drift.n.2w}} | {{drift.closed.2w}} ± {{drift.closed.2w.sd}} | {{drift.std.2w.right}} | {{drift.std.2w.wrong}} | {{drift.std.2w.called}} |
| 4 weeks | {{drift.n.4w}} | {{drift.closed.4w}} ± {{drift.closed.4w.sd}} | {{drift.std.4w.right}} | {{drift.std.4w.wrong}} | {{drift.std.4w.called}} |
| 6 weeks | {{drift.n.6w}} | {{drift.closed.6w}} ± {{drift.closed.6w.sd}} | {{drift.std.6w.right}} | {{drift.std.6w.wrong}} | {{drift.std.6w.called}} |

The Standard columns use the tau chosen on the same-crawl validation traces. The drift files hold only monitored sites, so there is no FPR here. The "same crawl" row is the monitored test split.

![Accuracy against age](figures/fig08_drift_accuracy.png)

*Figure 8. Closed-world accuracy against the age of the test traces.*

![Standard model under drift](figures/fig09_drift_standard.png)

*Figure 9. Standard model at the fixed tau: right site, wrong site and called unmonitored, by age.*

## 4. Per-site errors

The question is whether the errors spread evenly over the 100 sites or sit on a few of them. I take the closed-world model and count the errors by true site. The worst 5 sites carry {{ps.top5}} of all closed-world errors. If the same number of errors fell evenly, the worst 5 sites would carry {{ps.even5}}. For the worst 10 sites the shares are {{ps.top10}} and {{ps.even10}}. The most common confusion is {{ps.pair}}, which is {{ps.pair.share}} of all errors.

Errors are rare, so even an even spread puts more than 5% of them on the worst 5 sites by chance. I always print the chance level next to the observed value.

![Error concentration](figures/fig02_error_concentration.png)

*Figure 2. Share of all errors that comes from the worst k sites, against an even spread.*

Under drift, the share from the worst 5 sites is {{ps.drift.top5.10d}}, {{ps.drift.top5.2w}}, {{ps.drift.top5.4w}} and {{ps.drift.top5.6w}} at 10 days, 2 weeks, 4 weeks and 6 weeks. The chance levels are {{ps.drift.even5.10d}}, {{ps.drift.even5.2w}}, {{ps.drift.even5.4w}} and {{ps.drift.even5.6w}}.

![Drift error share](figures/fig11_drift_error_share.png)

*Figure 11. Share of the errors from the worst 5 sites at each age, against chance.*

## 5. Another crawl (Drift90)

I test the closed-world models on a different Tor crawl, with no retraining and no fitting. The crawl is NetCLR "Drift90" (Bahramali, Bozorgi, Houmansadr, CCS 2023, MIT licence, 7.4 MB). I match its sites to my 100 monitored sites by name and keep the traces of the shared sites. The file has two test sets, "superior" and "inferior", and I keep them apart.

The model keeps all 100 outputs and answers with the arg-max, so the accuracy is the 100-class accuracy. Chance is 1%.

| Test set | Traces kept | Sites present | Accuracy (100 classes) |
|---|---|---|---|
| Drift90 superior | {{d90.n.superior}} | {{d90.sites.superior}} | {{d90.superior}} ± {{d90.superior.sd}} points |
| Drift90 inferior | {{d90.n.inferior}} | {{d90.sites.inferior}} | {{d90.inferior}} ± {{d90.inferior.sd}} points |

The leakage engine restricts the answers to the sites that occur in the Drift90 set (see `leakage.md`). The accuracy above does not.

![Drift90 accuracy](figures/fig10_drift90_accuracy.png)

*Figure 10. Accuracy on the same crawl, six weeks later, and on the two Drift90 sets.*

Caveats. They matter as much as the numbers.

- The crawls are years apart. The time-drift files are at most 6 weeks old, so this is not a larger version of that test.
- The browser differs. Drift90 used Tor Browser 11.0.10 and the AWF crawl used 6.5.
- Drift90 estimates cells from TLS record lengths, and the AWF crawl was processed another way. I cannot tell how much of the drop comes from this and how much from real change.
- "Superior" and "inferior" are NetCLR's own split by download speed.
- This is a cross-crawl test. It is not a clean time-drift test.

`Drift90.npz` has sha256 `91362d6795fe823397fdc067f81946690ed2de771554812e5d788b33b71c2d22`. It lives in the gitignored `data/drift/` folder.

```bash
mkdir -p data/drift
curl -fL -o data/drift/Drift90.npz \
  https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/artifacts/datasets/drift/Drift90.npz
```

## 6. Leakage

The bits of maximal leakage, the bounds and the bootstrap intervals are in `leakage.md`.

## 7. How to reproduce

One command runs everything from the raw data into a new run root. See `README.md`.
