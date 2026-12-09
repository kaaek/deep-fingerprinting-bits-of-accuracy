# Two defenses against Deep Fingerprinting

Every number is a placeholder like `{{df.wt.ad.acc}}`. The defended run fills it from `defended/results/defended.json` (`python -m df_repro.defreport`). The filled copy is in `runs/<root>/defended/report/defenses.md`. All values are means over seeds {{df.seeds}}. All logs are base 2, so the unit is the bit.

## 1. Question

DF reaches high accuracy on undefended Tor traces. I ask what happens when the traces are defended. I test two defenses: WTF-PAD and Walkie-Talkie. I measure the accuracy, the leakage in bits and the cost of each defense.

## 2. What is real and what is ours

| Item | Source | What is ours |
|---|---|---|
| DF and the metrics | The DF paper (Sirinam et al., CCS 2018) and the code of this project | Nothing new. I use the same code as for the undefended traces. |
| WTF-PAD traces | **Our approximation** (`src/df_repro/wtfpad_approx.py`) | Everything. It is not the real WTF-PAD. |
| Walkie-Talkie traces | Our burst-level simulator (`src/df_repro/walkietalkie.py`) | The code. The mechanism is from Wang and Goldberg (USENIX Security 2017). |

I tried to get the defended dataset that the DF authors published. The README of their repository points to a Google Drive folder. On 2026-12-10 that folder answered "not found". So did the folder named in the README of the minipatch project. Two issues in the DF repository (numbers 35 and 40) report the same dead link. I found no mirror. So the WTF-PAD numbers below come from my approximation, and **they are not the DF authors' numbers**. If the real dataset is found later, it only needs a loader: the evaluation code does not change.

## 3. WTF-PAD, our approximation

The real defense is adaptive padding (Juarez et al., ESORICS 2016). It uses timestamps: it sends a dummy cell when a packet is late, and it draws the delay from histograms of inter-arrival times. My traces have only directions and no timestamps. So I rebuild the idea on the direction sequence.

- The cell index stands in for time. One slot is one cell.
- Two padders run, one for outgoing cells and one for incoming cells. Each has a timer.
- A real cell in a direction restarts the timer of that direction. The timeout is short: one plus a geometric draw.
- If the timer ends before the next real cell of its direction, the padder inserts a dummy cell. Then it draws the next timeout from a heavier log-normal distribution.
- With a small probability the draw is infinite. The padder then stops until the next real cell of its direction.
- A dummy cell takes a slot, so the cells after it move back by one. Padding stops when the real trace ends. The result is cut at 5000 cells.

I chose the parameters so that the bandwidth overhead is close to what the literature reports for WTF-PAD (about 50% to 65%). I did this on 3000 traces and without looking at the accuracy of any attacker. I do not fit histograms and I do not model time. Dummy and real cells look the same in a direction sequence.

Cost on our traces: bandwidth overhead {{df.wtfpad.bw}} (std {{df.wtfpad.bw.sd}} points over seeds). The latency proxy is 0 by design, because WTF-PAD does not delay real cells.

## 4. Walkie-Talkie, our simulator

Walkie-Talkie (Wang and Goldberg 2017) has two parts. The first is half-duplex: the browser and the server take turns, so the trace is a list of alternating bursts. The second is molding. Sites come in pairs. A visit to site A is molded with a trace of its partner B, and the defended trace has the larger count at every burst. So A and B look alike to the attacker.

What I keep: the half-duplex bursts and the molding rule, burst by burst, with the larger count.

What I simplify:

- I have no timestamps, so I do not set the time between bursts. I only mold the burst sizes.
- The decoy is one random trace of the partner site, drawn again at every visit.
- **Pairing rule.** Each site gets three numbers from its training traces: the median number of bursts, the median length in cells and the median share of outgoing cells. I standardise them over the sites and match the closest pairs greedily. Sites with a similar burst structure need less padding. The paper pairs similar sites with its own cost model.
- In the open world, an unmonitored trace is molded with a random monitored training trace.
- The input traces are already cut at 5000 cells, and so are the defended traces.

Cost on our traces: bandwidth overhead {{df.wt.bw}} before the cut at 5000 cells and {{df.wt.bw.cut}} after it. The latency proxy is the number of molded bursts over the number of real bursts: {{df.wt.lat}}. Each burst is one round trip, so this is a proxy and not a time in seconds. {{df.wt.cut}} of the defended traces are cut at 5000 cells.

## 5. Two attackers

- **Adaptive.** DF is trained on defended traces, with the same recipe as for undefended traces (Adamax, learning rate 0.002, batch 128, same number of epochs). The attacker knows the defense.
- **Naive.** The undefended closed-world model of the same seed is applied to defended test traces. It is not retrained. The attacker does not know the defense.

The split is the 8:1:1 split of the seed, so the test traces are the same sites and visits as in the undefended run.

## 6. Closed world

I use the code of the undefended study: the same bootstrap (1000 stratified samples), the same null value and the same bound chain.

| Defense and attacker | Accuracy | Fano | Cross-entropy | Plug-in | log2(M x accuracy) | Maximal leakage | Null leakage |
|---|---|---|---|---|---|---|---|
| No defense | {{df.undef.acc}} | {{df.undef.fano}} | {{df.undef.ce}} | {{df.undef.plugin}} | {{df.undef.accbound}} | {{df.undef.cm}} | {{df.undef.null}} |
| WTF-PAD approximation, adaptive | {{df.wtfpad.ad.acc}} | {{df.wtfpad.ad.fano}} | {{df.wtfpad.ad.ce}} | {{df.wtfpad.ad.plugin}} | {{df.wtfpad.ad.accbound}} | {{df.wtfpad.ad.cm}} | {{df.wtfpad.ad.null}} |
| WTF-PAD approximation, naive | {{df.wtfpad.na.acc}} | {{df.wtfpad.na.fano}} | {{df.wtfpad.na.ce}} | {{df.wtfpad.na.plugin}} | {{df.wtfpad.na.accbound}} | {{df.wtfpad.na.cm}} | {{df.wtfpad.na.null}} |
| Walkie-Talkie, adaptive | {{df.wt.ad.acc}} | {{df.wt.ad.fano}} | {{df.wt.ad.ce}} | {{df.wt.ad.plugin}} | {{df.wt.ad.accbound}} | {{df.wt.ad.cm}} | {{df.wt.ad.null}} |
| Walkie-Talkie, naive | {{df.wt.na.acc}} | {{df.wt.na.fano}} | {{df.wt.na.ce}} | {{df.wt.na.plugin}} | {{df.wt.na.accbound}} | {{df.wt.na.cm}} | {{df.wt.na.null}} |

The most that can leak is log2 M = {{df.log2M}} bits.

![Accuracy by defense and attacker](figures/figd1_accuracy.png)

*Figure D1. Closed-world accuracy. WTF-PAD is our approximation.*

![Bound chain by defense and attacker](figures/figd2_leakage_chain.png)

*Figure D2. The bound chain in bits. The dashed line is log2 M.*

**Against the DF paper.** The paper reports about {{df.wtfpad.paper}} for the adaptive attacker against WTF-PAD, and about {{df.wt.paper}} against Walkie-Talkie. My adaptive attacker gets {{df.wtfpad.ad.acc}} against the approximation, which is {{df.wtfpad.gap}} points from the paper. It gets {{df.wt.ad.acc}} against my simulator, which is {{df.wt.gap}} points from the paper. I do not expect an exact match. The WTF-PAD traces are not the real ones, my Walkie-Talkie has no timing and my pairing is simple. The dataset is also not the same: the paper uses 95 sites and I use the 100 sites of AWF.

The undefended accuracy is {{df.undef.acc}}. The adaptive attacker loses {{df.wtfpad.ad.drop}} points against the WTF-PAD approximation and {{df.wt.ad.drop}} points against Walkie-Talkie. The naive attacker loses {{df.wtfpad.na.drop}} and {{df.wt.na.drop}} points.

## 7. Leakage against overhead

| Defense | Bandwidth overhead | After the cut at 5000 cells | Latency proxy | Maximal leakage, adaptive | Maximal leakage, naive |
|---|---|---|---|---|---|
| No defense | 0% | 0% | 1.00 | {{df.undef.cm}} | {{df.undef.cm}} |
| WTF-PAD approximation | {{df.wtfpad.bw}} | {{df.wtfpad.bw}} | {{df.wtfpad.lat}} | {{df.wtfpad.ad.cm}} | {{df.wtfpad.na.cm}} |
| Walkie-Talkie | {{df.wt.bw}} | {{df.wt.bw.cut}} | {{df.wt.lat}} | {{df.wt.ad.cm}} | {{df.wt.na.cm}} |

![Leakage against overhead](figures/figd3_leakage_vs_overhead.png)

*Figure D3. Leakage in bits against the bandwidth overhead of the defense.*

The overhead is the extra cells over the real cells. The table shows it before the cut at 5000 cells, which is the cost to the user, and after the cut, which is what the attacker sees. The latency proxy of WTF-PAD is 0 extra bursts by design, so I show it as 0.00 there.

## 8. Open world

I use the Standard model and the rule of the undefended study: strict scoring, and tau chosen for a validation false positive rate of at most 1%. The adaptive attacker chooses tau on defended validation traces. The naive attacker chooses tau on undefended validation traces, since it does not know the defense. So its false positive rate on defended traces can be far from 1%. If a cell says "not run", I did not run the open world.

| Defense and attacker | Strict true positive rate | Detection rate | False positive rate | Strict precision at 1:1 | at 100:1 | Maximal leakage |
|---|---|---|---|---|---|---|
| No defense | {{df.undef.open.tpr}} | {{df.undef.open.det}} | {{df.undef.open.fpr}} | {{df.undef.open.prec.1}} | {{df.undef.open.prec.100}} | {{df.undef.open.cm}} |
| WTF-PAD approximation, adaptive | {{df.wtfpad.ad.open.tpr}} | {{df.wtfpad.ad.open.det}} | {{df.wtfpad.ad.open.fpr}} | {{df.wtfpad.ad.open.prec.1}} | {{df.wtfpad.ad.open.prec.100}} | {{df.wtfpad.ad.open.cm}} |
| WTF-PAD approximation, naive | {{df.wtfpad.na.open.tpr}} | {{df.wtfpad.na.open.det}} | {{df.wtfpad.na.open.fpr}} | {{df.wtfpad.na.open.prec.1}} | {{df.wtfpad.na.open.prec.100}} | {{df.wtfpad.na.open.cm}} |
| Walkie-Talkie, adaptive | {{df.wt.ad.open.tpr}} | {{df.wt.ad.open.det}} | {{df.wt.ad.open.fpr}} | {{df.wt.ad.open.prec.1}} | {{df.wt.ad.open.prec.100}} | {{df.wt.ad.open.cm}} |
| Walkie-Talkie, naive | {{df.wt.na.open.tpr}} | {{df.wt.na.open.det}} | {{df.wt.na.open.fpr}} | {{df.wt.na.open.prec.1}} | {{df.wt.na.open.prec.100}} | {{df.wt.na.open.cm}} |

The mutual-information bounds in the open world depend on the prior. The file `defended.json` holds them at base rates 1:1 and 100:1, with intervals.

## 9. Limits

- WTF-PAD is an approximation with a made-up histogram shape. A real WTF-PAD dataset could give another accuracy.
- Walkie-Talkie has no timing here, and the pairing rule is mine. A better pairing could lower the accuracy more.
- Both defenses work on traces that are already cut at 5000 cells.
- Every leakage value is a lower bound from one guesser and a finite test set.
- The defended data is rebuilt from the seed in every stage. It is not stored, because the disk is small.
- Out of scope: truncation, training-set size, multi-tab and wrong base rates.
