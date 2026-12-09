# Open world with the Standard model

This file describes how I test the DF attack when most visits go to sites the attacker does not monitor. Every number is a placeholder like `{{ow.strict_tpr}}`. The pipeline fills it from the saved scores of a run (`python -m df_repro.report`). The filled copy is in `runs/<root>/report/open-world.md`.

## 1. Words I use

- **Monitored site.** One of the 100 sites the attacker trained on.
- **Unmonitored site.** Any other site. The pool has 399,989 unmonitored traces, one per site.
- **Base rate r.** The number of unmonitored visits for each monitored visit. In real browsing r is large.
- **Answer.** What the guesser says for a trace: one of the 100 sites, or "unmonitored".
- **True positive rate (TPR).** The share of monitored traces that the guesser gets right.
- **False positive rate (FPR).** The share of unmonitored traces that get a site as answer, so they raise a false alarm.
- **Precision.** Among all traces that get a site as answer, the share that deserve it. It depends on r.
- **ROC curve.** The plot of TPR against FPR when I move the threshold tau from one end to the other.
- **tau.** A probability. The guesser answers with a site only if the network is more sure than tau.

## 2. The model

I use the Standard model of the DF paper. It is the closed-world network with 101 outputs: the 100 monitored sites and one extra class, "unmonitored". I train it on the monitored training traces plus a share of the unmonitored pool, labelled with the extra class. The training code is the closed-world code (`train.py` loop, Adamax, learning rate 0.002, batch size 128, 30 epochs). Only the output layer has one more unit.

For each seed the monitored traces are split 8:1:1 into training, validation and test traces. The unmonitored pool is split once: 80% are test traces. The other 20% are cut again, 8/9 for training and 1/9 for validation. I keep the epoch with the best validation accuracy.

## 3. The decision rule

I follow the paper (Sec. 5.7). Let k be the output with the largest probability among all 101, and let p_k be that probability.

1. If k is a site and p_k is greater than tau, the guesser answers site k.
2. Otherwise it answers "unmonitored".

Plain arg-max, with no threshold, is the case tau = 0 of this rule. It is not a second method.

## 4. How I score an answer

The paper asks one question: is the trace monitored or not? I score the answer itself, and this is my own change. The answer set is the 100 sites plus "unmonitored".

A monitored trace has three outcomes:

- the guesser names the right site,
- the guesser names a wrong site (misidentified),
- the guesser says "unmonitored".

An unmonitored trace has two outcomes:

- the guesser says "unmonitored" (rejected),
- the guesser names any site (false alarm).

From these I compute four rates:

| Rate | Meaning |
|---|---|
| Strict TPR | share of monitored traces answered with the right site |
| Detection rate | share of monitored traces answered with any site (this is the TPR of the paper) |
| Misidentified | share of monitored traces answered with a wrong site |
| FPR | share of unmonitored traces answered with any site |

The detection rate equals strict TPR plus misidentified. I write TPR for the strict one and "detection rate" for the other.

## 5. How I choose tau

This is the Neyman-Pearson idea from class: fix a cap on the false alarms and maximize the detection under that cap. The guesser tests "unmonitored" against "monitored". A false alarm is an unmonitored visit that gets a site answer, so FPR = P(false alarm). A misdetection is a monitored visit that gets no site answer. The detection rate is 1 - P(misdetection).

A higher tau means fewer site answers. So the FPR and the strict TPR both fall as tau rises. The cost is real: every false alarm I remove also removes some true hits.

My rule: I take the smallest tau whose FPR on the **validation** traces is at most {{ow.fpr_cap}}. The cap of {{ow.fpr_cap}} is my choice, not the paper's. I choose tau once per seed on validation traces, and I evaluate on the test traces at that fixed tau. The test traces never influence tau.

The chosen tau of each seed is {{ow.tau.s0}}, {{ow.tau.s1}} and {{ow.tau.s2}}. Written as 1 - tau, it is {{ow.omt.s0}}, {{ow.omt.s1}} and {{ow.omt.s2}}. At the chosen tau the validation FPR is {{ow.valid.fpr}} (mean of seeds) and the validation strict TPR is {{ow.valid.strict_tpr}}. The validation set has {{ow.n_valid_unmonitored}} unmonitored traces per seed.

![Tuning tau on validation traces](figures/fig07_tau_tuning.png)

*Figure 7. Validation FPR (dashed) and strict TPR (solid) against 1 - tau. The dotted line is the cap. Dots mark the chosen tau of each seed.*

## 6. Precision at a base rate

For one monitored visit there are r unmonitored visits. The guesser gives a site answer to a share of the monitored traces (the detection rate) and to a share FPR of the unmonitored ones. So the number of site answers is detection rate + r times FPR. Only strict TPR of them are right. I compute:

    strict precision    = strict TPR / (detection rate + r * FPR)
    detection precision = detection rate / (detection rate + r * FPR)

The second one is the paper style: it counts a wrong site on a monitored trace as correct. I show both. These precisions are estimates from the measured rates. I did not build a test set with that mix.

Precision falls as r grows, even when the FPR is capped. At r = 1000 a small FPR still produces many false alarms.

## 7. Numerical care

At the chosen tau, p_k is very close to 1. A float32 number cannot tell apart values that are closer to 1 than about 6e-8, so ties can appear. I compare in log space instead. For each trace I compute z = log(p_k / (1 - p_k)) in float64 from the logits. The rule p_k > tau is the same as z > logit(tau), so the comparison has no rounding at 1.

I also measured what a plain float32 comparison would change. In the test traces, {{f32.p1_unmonitored}} of the unmonitored traces have a float32 p_k of exactly 1. The number of answers that change, by seed, is {{f32.answers_changed}}. {{f32.verdict}} All results use the float64 comparison.

## 8. Results

All values are test-set means over seeds {{seeds}}, with the sample standard deviation over seeds in points. There are only {{n_seeds}} seeds, so the deviations are rough.

| Rule | Strict TPR | Detection rate | Misidentified | Called unmonitored | FPR |
|---|---|---|---|---|---|
| Arg-max (tau = 0) | {{am.strict_tpr}} ± {{am.strict_tpr.sd}} | {{am.detection}} ± {{am.detection.sd}} | {{am.misidentified}} ± {{am.misidentified.sd}} | {{am.called_unmonitored}} ± {{am.called_unmonitored.sd}} | {{am.fpr}} ± {{am.fpr.sd}} |
| Chosen tau | {{ow.strict_tpr}} ± {{ow.strict_tpr.sd}} | {{ow.detection}} ± {{ow.detection.sd}} | {{ow.misidentified}} ± {{ow.misidentified.sd}} | {{ow.called_unmonitored}} ± {{ow.called_unmonitored.sd}} | {{ow.fpr}} ± {{ow.fpr.sd}} |

The test set has {{ow.n.n_monitored}} monitored and {{ow.n.n_unmonitored}} unmonitored traces per seed. At the chosen tau there are {{ow.n.false_alarms}} false alarms per seed on average.

Strict precision, by base rate (unmonitored visits per monitored visit):

| Rule | 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|---|
| Arg-max, strict | {{am.prec.strict.1}} | {{am.prec.strict.10}} | {{am.prec.strict.100}} | {{am.prec.strict.1000}} |
| Chosen tau, strict | {{ow.prec.strict.1}} | {{ow.prec.strict.10}} | {{ow.prec.strict.100}} | {{ow.prec.strict.1000}} |
| Chosen tau, detection precision | {{ow.prec.det.1}} | {{ow.prec.det.10}} | {{ow.prec.det.100}} | {{ow.prec.det.1000}} |

![ROC curve](figures/fig03_roc.png)

*Figure 3. Strict TPR (solid) and detection rate (dashed) against FPR on the test traces. The dots mark the chosen tau.*

![Precision against TPR](figures/fig04_precision_vs_tpr.png)

*Figure 4. Strict precision against strict TPR, one curve per base rate. The crosses mark the chosen tau.*

![Precision against base rate](figures/fig05_precision_vs_base_rate.png)

*Figure 5. Precision against base rate at the chosen tau.*

![Outcomes](figures/fig06_outcomes.png)

*Figure 6. What the guesser answers at the chosen tau.*

## 9. Time drift

The drift files hold only monitored sites, so there is no FPR for them. I run the Standard model on them at the tau of the same seed, chosen on the same-crawl validation traces. I report the share of right site, wrong site and called unmonitored, by age of the test traces. The numbers are in `results.md`, and the plot is Figure 9.

## 10. Limits

- The pool has one trace per site. Real browsing revisits sites, which is easier for the attacker.
- The Standard model saw unmonitored traces in training. Its pool and the test pool come from the same crawl.
- The cap of {{ow.fpr_cap}} on the FPR is my choice. Another cap gives another tau and another trade-off.
- Precision at r above 1 is computed from rates. A real test set at that mix would add sampling noise.
- Three seeds give rough standard deviations.
