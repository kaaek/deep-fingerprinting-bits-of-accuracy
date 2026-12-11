# What survives of Deep Fingerprinting when I relax its test assumptions

EECE 635 course project. Every number in this report is a placeholder like `{{closed.acc}}`. The pipeline fills it from the saved scores of one run (`python -m df_repro.report`), so each number comes from a result file. The filled copy and its figures are in `runs/<root>/report/`.

## 1. The question

Deep Fingerprinting (DF, Sirinam, Imani, Juarez and Wright, CCS 2018) is a website fingerprinting attack. The attacker watches the encrypted Tor traffic of a user and guesses which website the user visited. A convolutional network does the guessing from the direction of each packet.

DF reports 98.3% accuracy in a friendly setting. Every test visit goes to a site the attacker trained on, and the test traffic comes from the same crawl as the training traffic. I ask how the result changes when I remove these favours one at a time. I call each removal a relaxation. I run three seeds (0, 1 and 2) of every experiment, and I give the mean over seeds. The standard deviation over seeds is in the filled tables.

## 2. DF and the closed-world reproduction

### 2.1 The attack

A trace is a list of 5,000 cells with value +1 (outgoing packet), -1 (incoming packet) or 0 (padding). The network has four convolution blocks and fully connected layers (`model.py`). I train it with Adamax, learning rate 0.002, batch size 128 and 30 epochs, as in Table 1 of the paper.

### 2.2 Data

The authors' own dataset is no longer available, so I use the public AWF data of Rimmer et al.: 100 monitored sites with about 2,500 traces each (249,983 traces in all). For each seed I split the traces 8:1:1 into training, validation and test traces, per site.

### 2.3 Result

In the closed world the network has 100 outputs and the answer is the arg-max. The test accuracy is {{closed.acc}} ± {{closed.acc.sd}} points on {{closed.n_test}} test traces per seed. The paper reports 98.3% on its own dataset, so the two numbers are close but not from the same experiment.

![Guessing curve](figures/fig01_guessing_curve.png)

*Figure 1. Closed world: probability that the true site is among the k best guesses.*

## 3. Relaxation 1: open world

### 3.1 Method

In the open world most visits go to sites the attacker does not monitor. I use the Standard model of the paper: a network with 101 outputs, the 100 monitored sites and one class "unmonitored". I train it on monitored traces plus a share of an unmonitored pool of 399,989 traces. The training code is the closed-world code.

The decision rule is the one in Sec. 5.7 of the paper. Let k be the arg-max over the 101 outputs and p_k its probability. If k is a site and p_k is greater than tau, the guesser answers site k. Otherwise it answers "unmonitored". Plain arg-max is the case tau = 0.

The paper scores a trace as monitored or not. I score the answer itself, and this is my own change. The answer set is the 100 sites plus "unmonitored". A monitored trace gets the right site, a wrong site, or "unmonitored". An unmonitored trace is rejected or raises a false alarm (it gets any site).

- True positive rate (TPR): the share of monitored traces answered with the right site. I call it the strict TPR.
- Detection rate: the share of monitored traces answered with any site. This is the TPR of the paper.
- False positive rate (FPR): the share of unmonitored traces answered with any site.
- ROC curve: the plot of TPR against FPR as tau moves.
- Base rate r: the number of unmonitored visits for each monitored visit.
- Precision: the share of site answers that are right. At base rate r, strict precision is strict TPR / (detection rate + r x FPR). The paper-style detection precision is detection rate / (detection rate + r x FPR).

I compute precision from the measured rates. I did not build a test set at each base rate.

### 3.2 Choosing tau

This is the Neyman-Pearson idea from class: maximize the detection under a cap on the false alarms. A false alarm has probability FPR. A misdetection is a monitored visit with no site answer, and the detection rate is 1 minus its probability. A higher tau lowers both FPR and TPR, so the cap has a real cost.

I take the smallest tau whose FPR on the validation traces is at most {{ow.fpr_cap}}. The cap is my choice, not the paper's. I choose tau once per seed on validation traces and I evaluate on the test traces at that fixed tau. The chosen tau is {{ow.tau.s0}}, {{ow.tau.s1}} and {{ow.tau.s2}}.

p_k is very close to 1 at this tau, so I compare z = log(p_k / (1 - p_k)) in float64 and not p_k in float32. A float32 comparison would change {{f32.answers_changed}} answers (by seed). {{f32.verdict}}

![Tuning tau](figures/fig07_tau_tuning.png)

*Figure 7. Validation FPR and strict TPR against 1 - tau. Dots mark the chosen tau.*

### 3.3 Result

| Rule | Strict TPR | Detection rate | Misidentified | Called unmonitored | FPR |
|---|---|---|---|---|---|
| Arg-max (tau = 0) | {{am.strict_tpr}} | {{am.detection}} | {{am.misidentified}} | {{am.called_unmonitored}} | {{am.fpr}} |
| Chosen tau | {{ow.strict_tpr}} | {{ow.detection}} | {{ow.misidentified}} | {{ow.called_unmonitored}} | {{ow.fpr}} |

| Precision at base rate | 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|---|
| Strict, chosen tau | {{ow.prec.strict.1}} | {{ow.prec.strict.10}} | {{ow.prec.strict.100}} | {{ow.prec.strict.1000}} |
| Detection precision, chosen tau | {{ow.prec.det.1}} | {{ow.prec.det.10}} | {{ow.prec.det.100}} | {{ow.prec.det.1000}} |

![ROC curve](figures/fig03_roc.png)

*Figure 3. Strict TPR (solid) and detection rate (dashed) against FPR on the test traces.*

![Precision against TPR](figures/fig04_precision_vs_tpr.png)

*Figure 4. Strict precision against strict TPR, one curve per base rate.*

![Precision against base rate](figures/fig05_precision_vs_base_rate.png)

*Figure 5. Precision against base rate at the chosen tau.*

![Outcomes](figures/fig06_outcomes.png)

*Figure 6. What the guesser answers at the chosen tau.*

Precision falls as the base rate falls, even with the FPR capped. A small FPR still gives many false alarms when unmonitored visits are far more common than monitored ones.

## 4. Relaxation 2: time drift

I test on traces of the same sites collected 10 days, 2 weeks, 4 weeks and 6 weeks after the training crawl. I remove every trace that is an exact copy of a training trace. The file for 3 days is identical to the training crawl, so I leave it out.

The closed-world accuracy is {{drift.closed.same}} on the same crawl, then {{drift.closed.10d}}, {{drift.closed.2w}}, {{drift.closed.4w}} and {{drift.closed.6w}} at the four ages.

![Accuracy against age](figures/fig08_drift_accuracy.png)

*Figure 8. Closed-world accuracy against the age of the test traces.*

The drift files hold only monitored sites, so there is no FPR. I run the Standard model at the tau of the same seed. At 6 weeks it answers the right site for {{drift.std.6w.right}} of the traces, a wrong site for {{drift.std.6w.wrong}}, and "unmonitored" for {{drift.std.6w.called}}.

![Standard model under drift](figures/fig09_drift_standard.png)

*Figure 9. Standard model at the fixed tau: right site, wrong site and called unmonitored, by age.*

## 5. Relaxation 3: another crawl (Drift90)

I test the closed-world models on the NetCLR Drift90 crawl, with no retraining. I keep the traces of the sites shared with my 100 monitored sites. The model keeps its 100 outputs, so the accuracy is the 100-class accuracy and chance is 1%. The accuracy is {{d90.superior}} on the superior set and {{d90.inferior}} on the inferior set.

![Drift90 accuracy](figures/fig10_drift90_accuracy.png)

*Figure 10. Accuracy on the same crawl, six weeks later, and on the two Drift90 sets.*

This test mixes real change with other differences: the crawl is years later, the browser version differs and the cells are estimated in another way. I call it a cross-crawl test. `results.md` lists the caveats.

## 6. Per-site analysis

The per-site analysis is not a relaxation. It reads the saved scores and asks which sites cause the errors. The worst 5 sites carry {{ps.top5}} of the closed-world errors, and an even spread would give {{ps.even5}}. The most common confusion is {{ps.pair}}.

![Error concentration](figures/fig02_error_concentration.png)

*Figure 2. Share of all closed-world errors from the worst k sites, against an even spread.*

![Drift error share](figures/fig11_drift_error_share.png)

*Figure 11. Share of the errors from the worst 5 sites at each age, against chance.*

## 7. The information-theory view

I ask how many bits a trace leaks about the visited site. Maximal leakage depends on the prior only through its support. The mutual-information bounds (Fano, cross-entropy, plug-in) need a prior. `leakage.md` has the definitions.

In the closed world, X is uniform over the sites that occur in the test set. The maximal leakage is {{lk.closed.cm}} bits of at most {{lk.closed.log2M}} on the same crawl, and {{lk.6w.cm}} bits at 6 weeks. On Drift90 superior it is {{lk.drift90_superior.cm}} bits although the accuracy is near chance. A low accuracy does not mean low leakage.

![Bound chain](figures/fig12_leakage_chain.png)

*Figure 12. Closed world: the bound chain for each test setting.*

![Leakage against age](figures/fig13_leakage_vs_age.png)

*Figure 13. Closed world: leakage against the age of the test traces.*

In the open world, X is one of the 100 sites or "unmonitored", and so is the answer. The maximal leakage of the Standard model is {{lk.open.cm}} bits of at most {{lk.open.log2K}}. I set the prior from the base rate, uniform among the monitored sites. The plug-in bound is {{lk.open.1.plugin}} bits at 1:1 and {{lk.open.100.plugin}} bits at 100:1. I do not compare these with the closed-world numbers.

![Open-world leakage](figures/fig14_leakage_open_world.png)

*Figure 14. Open world, Standard model: bits of maximal leakage and mutual information.*

## 8. Limits

- The unmonitored pool has one trace per site, which is friendlier than real browsing.
- The cap of {{ow.fpr_cap}} on the FPR is my choice.
- Precision at base rates above 1 is computed from rates and not measured.
- The Drift90 result mixes several causes, and I cannot separate them.
- Three seeds give rough standard deviations.
- Every leakage value is a lower bound from a finite test set and one guesser.

## 9. Reproduce

One command runs everything from the raw data into a new run root. See `README.md`.
