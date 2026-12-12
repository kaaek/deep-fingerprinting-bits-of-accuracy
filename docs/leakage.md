# Leakage metrics for Deep Fingerprinting

Every number is a placeholder like `{{lk.closed.cm}}`. The pipeline fills it from `results/leakage.json` of one run (`python -m df_repro.report`). The filled copy is in `runs/<root>/report/leakage.md`. All logs are base 2, so the unit is the bit. All values are means over seeds {{seeds}}.

## 1. Question

In EECE 635 I studied entropy, mutual information, guessing and maximal leakage. I ask how many bits a Tor trace leaks about the visited site when DF is the attacker. I measure it in the closed world, under time drift and on Drift90, and then in the open world with the Standard model.

## 2. Definitions

X is the visited site. Y is the trace. DF turns Y into a guess, written X-hat.

| Quantity | Definition | What I compute |
|---|---|---|
| One-guess success | max over guessers of P(X-hat = X) | The accuracy of DF, averaged over the values of X |
| Guessing curve | success within k guesses | Top-k accuracy from the ranking of the softmax |
| Mutual information | I(X;Y) | Three lower bounds, below |
| Maximal leakage | L(X to Y) = log2 of the sum over y of the max over x of P(y given x) | The same formula on the confusion matrix of the guesses |

Maximal leakage depends on the prior of X only through its support. So it needs no base rate.

Three lower bounds on I(X;Y) need a prior:

- Fano: H(X) - h(P_e) - P_e log2(K - 1), with P_e = 1 - accuracy under the prior and K the number of values of X.
- Cross-entropy: H(X) minus the mean cross-entropy of the softmax on the test traces, in bits.
- Plug-in: I(X; X-hat) from the confusion matrix.

Maximal leakage is at least I(X;Y). The simple bound log2(K x accuracy) is never above the confusion-matrix value. In every setting I check the orders that always hold: Fano at most plug-in, plug-in at most maximal leakage.

## 3. Closed world

X is uniform over the M sites that occur in the test set. The engine is `src/df_repro/leakage.py`. I average each quantity per site first and then over the sites. I restrict the answers to the M sites that occur in the test set and renormalise the softmax over them. This changes nothing for the 100-site settings. It matters for Drift90, where only the shared sites occur, and for the drift ages that lose a site.

I draw 1000 stratified bootstrap samples of the test traces. Each sample resamples traces inside each site. The interval is the 2.5% to 97.5% range, and I report the mean of the seeds' limits. The null value shuffles the guesses across traces, so the true leakage is 0. It shows how much the finite test set inflates the number.

![Bound chain per setting](figures/fig12_leakage_chain.png)

*Figure 12. Closed world: the bound chain in bits for each test setting. The dashed line is log2 M.*

| Setting | M | Fano | Cross-entropy | Plug-in | log2(M x accuracy) | Maximal leakage | Null leakage |
|---|---|---|---|---|---|---|---|
| Same crawl | {{lk.closed.M}} | {{lk.closed.fano}} | {{lk.closed.ce}} | {{lk.closed.plugin}} | {{lk.closed.acc}} | {{lk.closed.cm}} | {{lk.closed.null}} |
| Drift, 10 days | {{lk.10d.M}} | {{lk.10d.fano}} | {{lk.10d.ce}} | {{lk.10d.plugin}} | {{lk.10d.acc}} | {{lk.10d.cm}} | {{lk.10d.null}} |
| Drift, 2 weeks | {{lk.2w.M}} | {{lk.2w.fano}} | {{lk.2w.ce}} | {{lk.2w.plugin}} | {{lk.2w.acc}} | {{lk.2w.cm}} | {{lk.2w.null}} |
| Drift, 4 weeks | {{lk.4w.M}} | {{lk.4w.fano}} | {{lk.4w.ce}} | {{lk.4w.plugin}} | {{lk.4w.acc}} | {{lk.4w.cm}} | {{lk.4w.null}} |
| Drift, 6 weeks | {{lk.6w.M}} | {{lk.6w.fano}} | {{lk.6w.ce}} | {{lk.6w.plugin}} | {{lk.6w.acc}} | {{lk.6w.cm}} | {{lk.6w.null}} |
| Drift90 superior | {{lk.drift90_superior.M}} | {{lk.drift90_superior.fano}} | {{lk.drift90_superior.ce}} | {{lk.drift90_superior.plugin}} | {{lk.drift90_superior.acc}} | {{lk.drift90_superior.cm}} | {{lk.drift90_superior.null}} |
| Drift90 inferior | {{lk.drift90_inferior.M}} | {{lk.drift90_inferior.fano}} | {{lk.drift90_inferior.ce}} | {{lk.drift90_inferior.plugin}} | {{lk.drift90_inferior.acc}} | {{lk.drift90_inferior.cm}} | {{lk.drift90_inferior.null}} |

The largest value any row can reach is log2 M. For a drift set the sites that occur differ a little from the 100 monitored sites, so M can be 95 or 96. A low accuracy does not mean low leakage: the wrong answers of the model can still depend on the site.

![Leakage against age](figures/fig13_leakage_vs_age.png)

*Figure 13. Closed world: leakage against the age of the test traces.*

## 4. Open world, Standard model

Here X is one of the 100 sites or "unmonitored", so there are K = {{lk.open.K}} values. The answer set is the same K values. The answers come from the decision rule of `open-world.md` at the tau chosen on the validation traces.

Maximal leakage needs only the support of X. It is {{lk.open.cm}} bits of at most {{lk.open.log2K}} (null value {{lk.open.null}}).

The mutual-information bounds need a prior. I set it from the base rate r, the number of unmonitored visits for each monitored visit: P(unmonitored) = r / (1 + r), and each of the 100 sites gets 1 / (100 (1 + r)). So the prior is uniform among the monitored sites. I show r = 1 and r = 100.

| Base rate | H(X) | Accuracy under the prior | Fano | Cross-entropy | Plug-in |
|---|---|---|---|---|---|
| 1:1 | {{lk.open.1.entropy}} | {{lk.open.1.acc}} | {{lk.open.1.fano}} | {{lk.open.1.ce}} | {{lk.open.1.plugin}} |
| 100:1 | {{lk.open.100.entropy}} | {{lk.open.100.acc}} | {{lk.open.100.fano}} | {{lk.open.100.ce}} | {{lk.open.100.plugin}} |

The cross-entropy bound moves the posterior of the network from the training mix to the prior at r. The training mix has the counts of monitored and unmonitored traces of the training set. A prior at r = 100 puts most of the mass on "unmonitored", so H(X) is small and so are all three bounds.

I do not compare these numbers with the 100-site closed-world ones. The answer set has one more value and the prior is not uniform.

![Open-world leakage](figures/fig14_leakage_open_world.png)

*Figure 14. Open world, Standard model: maximal leakage, and the mutual-information bounds at base rates 1:1 and 100:1.*

![Bounds against the base rate](figures/fig16_leakage_vs_base_rate.png)

*Figure 16. Open world, Standard model: the same bounds as the base rate goes from 1:1 to 1000:1. Maximal leakage does not depend on the base rate. I do not draw log2(M x accuracy): the open-world code does not define it.*

## 5. Limits

- Every value is a lower bound from a finite test set and one guesser. A better guesser could recover more.
- Maximal leakage is biased upward on small test sets. The null value shows by how much.
- The mutual-information bounds in the open world depend on the prior that I set.

## 6. Defended traces

I also measure the same quantities when the traces are defended by Walkie-Talkie or by my approximation of WTF-PAD. The metrics, the bootstrap and the null value are the same code as above. The extra section of `docs/defenses.md` gives the mechanisms, the two attackers (adaptive and naive), the bound chain per defense and the leakage in bits against the bandwidth overhead. It is filled by the defended run and not by this report.
