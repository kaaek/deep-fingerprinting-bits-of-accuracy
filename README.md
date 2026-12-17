# df-open-world

This is my EECE 635 course project. I reproduce the Deep Fingerprinting (DF) attack in PyTorch, then test how much of its accuracy survives when I relax its test assumptions.

DF is a website fingerprinting attack (Sirinam, Imani, Juarez, Wright, CCS 2018). The attacker watches the encrypted Tor traffic of a user and guesses which website the user visited. A CNN does the guessing from the direction of each packet.

## The question

DF reports 98.3% accuracy in a friendly setting. Every test visit goes to a site the attacker trained on, and the test traffic comes from the same crawl as the training traffic. I remove each of these favours, one at a time, and measure again. I call each removal a **relaxation**.

1. **Open world.** The user also visits sites the attacker never saw. I use the paper's Standard model: 101 outputs, the 100 monitored sites and one "unmonitored" class. The paper's decision rule (Sec. 5.7) answers with the arg-max site if its probability is above a threshold tau, and with "unmonitored" otherwise. Plain arg-max is tau = 0.
2. **Time drift.** I test on traces collected 10 days to 6 weeks after the training crawl.
3. **Another crawl.** I test the closed-world models on the NetCLR Drift90 crawl, with no retraining.

The closed world stays as it was: 100 outputs, arg-max, same-crawl test traces.

![Bar chart of five measures in bits for four closed-world test settings: same crawl, 2 weeks, 6 weeks and Drift90 superior. The bars are near the 6.64-bit ceiling for the same crawl and fall after that.](docs/images/closed-world-bounds.png)

*On the same crawl, accuracy is 99.53% and the three bounds are 6.57, 6.61 and 6.64 of 6.64 bits. On the other crawl, accuracy is 2.53%, yet maximal leakage is still 3.69 bits, so accuracy alone misleads.*

## How I score the open world

The paper only asks whether a trace is monitored or not. I score the answer itself: the guesser names one of the 100 sites or says "unmonitored". A monitored trace gets the right site, a wrong site, or "unmonitored". An unmonitored trace is rejected or raises a false alarm (it gets any site). TPR is the share of monitored traces answered with the right site. FPR is the share of unmonitored traces answered with any site. I choose tau on validation traces as the smallest value with a validation FPR of at most 1%, which is the Neyman-Pearson idea of maximizing detection under a cap on false alarms. `docs/open-world.md` has the full method.

![Line chart of precision against the base rate from 1:1 to 1000:1. Strict and paper-style precision fall together from about 99% to under 10%.](docs/images/precision-base-rate.png)

*Strict precision is 98.84% at 1:1 and falls to 47.99% at 100:1, because unmonitored visits swamp the monitored ones.*

## Run everything: one command

The pipeline trains, scores and reports from the raw data into a new run root. I start it once and I can restart it after an interruption, because it skips every stage whose output exists.

```bash
uv sync
nohup uv run python -m df_repro.pipeline --root runs/v2 > runs/v2.nohup.log 2>&1 &    # the overnight run
```

The command reads the data from `data/` (see Data below), uses the GPU if torch finds one, and runs three seeds (0, 1, 2) with 30 epochs and the whole unmonitored pool. It runs the stages one after the other, so the single 4 GB GPU is never shared:

| Stage | What it does | Output (the last file is the done marker) |
|---|---|---|
| `train-closed-N` | closed-world DF, 100 outputs (`train.py`) | `seedN/df_awf100.pt`, `metrics.json`, `train_history.json` |
| `train-standard-N` | Standard model, 101 outputs (`standard.py`) | `seedN/standard/df_standard.pt`, `train_history.json` |
| `score-closed-N` | closed-world model on the test split, the four drift ages and the two Drift90 sets (`score.py`) | `seedN/scores/closed.npz` and `.json` |
| `score-standard-N` | Standard model on the validation and test traces and the drift ages (`score.py`) | `seedN/scores/standard.npz` and `.json` |
| `report` | offline: results, per-site analysis, leakage, the 14 figures, the filled docs (`regen.py`, `report.py`) | `results/*.json`, `report/` |

- **Resume.** Run the same command again. A finished stage is skipped. A stage that was cut off runs again from its start, so a training run that dies at epoch 20 starts again at epoch 1. The pipeline refuses to resume into a root that was started with other settings.
- **Logs.** `runs/v2/pipeline.log` has the stage starts, ends, durations and epoch lines. `runs/v2/logs/<stage>.log` has the full output of each stage.
- **Exit code.** It is 0 only when every stage is done and all 28 figure files (14 figures, PNG and PDF) exist. A failed stage gives 1, bad input gives 2, a missing figure or result file gives 3, and the message names the files.
- **Time.** The earlier closed-world runs took about 75 minutes each on my GPU. The Standard model trains on more traces, so it takes longer.
- **Offline step.** After the scores exist, `uv run python -m df_repro.regen --root runs/v2 --npz data/awf/tor_100w_2500tr.npz` rebuilds every result, figure and report page in minutes, with no GPU.

Run it on a new root. The old runs of the earlier method are not read or written.

## What I get

| Path under `runs/v2/` | Content |
|---|---|
| `seedN/scores/closed.npz`, `standard.npz` | per-trace scores, enough to recompute everything offline |
| `results/summary.json` | closed world, Standard model rates and curves, drift, Drift90 |
| `results/persite.json` | per-site error analysis (closed world and drift) |
| `results/leakage.json` | leakage of the closed-world model and of the Standard model |
| `report/figures/fig01_...` to `fig14_...` (`.png`, `.pdf`) | the 14 figures |
| `report/full-report.html`, `full-report.md`, `open-world.md`, `results.md`, `leakage.md` | the docs with the numbers filled in |

The 16 figures:

| Group | Figures |
|---|---|
| Closed world | 1 guessing curve, 2 error concentration |
| Open world, Standard model | 3 ROC curve, 4 precision against TPR, 5 precision against base rate, 6 outcomes, 7 tau tuning |
| Relaxations | 8 accuracy against age, 9 Standard model under drift, 10 Drift90 accuracy, 11 error share under drift |
| Leakage | 12 bound chain (closed world), 13 leakage against age, 14 open-world leakage, 15 bound chain in four settings |

## Docs

The files `docs/open-world.md`, `docs/results.md`, `docs/leakage.md` and `docs/full-report.md` are templates. Each number is a placeholder like `{{ow.strict_tpr}}`. The report stage fills them from the result files of a run and writes the copies to `runs/v2/report/`. In the repository the placeholders stay, so no number in the docs is older than a run. Their figures appear in the filled copies only.

- `docs/open-world.md`: the Standard model, the decision rule, the scoring, the choice of tau, precision, numerical care.
- `docs/results.md`: closed world, open world, drift, per-site errors, Drift90.
- `docs/leakage.md`: definitions and results of the leakage metrics, closed world and open world.
- `docs/full-report.md`: the consolidated report. `docs/full-report.html` is the same template as a page with the placeholders unfilled (`python -m df_repro.report --template-html`). The filled page is `runs/v2/report/full-report.html`.
- `docs/df-notes.md`: the DF paper and model, stage by stage.
- `docs/defenses.md`: the two defenses (WTF-PAD approximation, Walkie-Talkie), the attackers, the results and the costs. It is filled by the defended run, into `runs/v2/defended/report/`.

## Defenses (extra, run only when asked)

I added two defenses so that DF can be trained and tested on defended traces: Walkie-Talkie (my burst-level simulator, after Wang and Goldberg 2017) and **an approximation of WTF-PAD**. The DF authors' published WTF-PAD dataset is no longer online (their Google Drive link answers "not found"), so I could not use it. My WTF-PAD works on the direction sequence with the cell index as time. It is not the real defense, and the docs and figures say so. See `docs/defenses.md`.

The defended run is an add-on with its own entry point. The undefended pipeline, its stages and its completion check do not change. It reads a finished undefended root (`runs/v2` here) and writes under `runs/v2/defended/`:

```bash
uv run python -m df_repro.defended --root runs/v2                # closed world, both defenses, seeds 0 1 2, resumable
uv run python -m df_repro.defended --root runs/v2 --open-world   # also the Standard model (open world)
```

Two attackers are measured for each defense: DF trained on defended traces (adaptive), and the undefended model of the same seed applied to defended test traces (naive, never retrained). The defended traces are rebuilt from the seed in every stage and not stored.

![Bar chart of five measures in bits for no defense, WTF-PAD adaptive, Walkie-Talkie adaptive and Walkie-Talkie naive. WTF-PAD stays near the 6.64-bit ceiling and Walkie-Talkie adaptive stays near 5.6 bits.](docs/images/defended-bounds.png)

*My WTF-PAD approximation hides almost nothing. My Walkie-Talkie simulator hides at most 1.04 of 6.64 bits, since the cross-entropy bound is 5.60 bits. Both defenses are my approximations.*

## Module map

```mermaid
flowchart LR
    pipeline["pipeline.py<br/>one command"] --> train["train.py<br/>closed world"]
    pipeline --> standard["standard.py<br/>101 outputs"]
    pipeline --> score["score.py<br/>per-trace scores"]
    pipeline --> regen["regen.py<br/>offline"]
    data["data.py"] --> train
    data --> standard
    data --> score
    drift["drift.py"] --> score
    crossdata["crossdata.py"] --> score
    score --> runlog["runlog.py<br/>save and load scores"]
    regen --> results["results.py<br/>rates, drift, Drift90"]
    results --> openworld["openworld.py<br/>rule, scoring, tau"]
    regen --> persite["persite.py"]
    regen --> leakstudy["leakstudy.py"]
    leakstudy --> leakage["leakage.py<br/>metrics engine"]
    regen --> figures["figures.py<br/>14 figures"]
    regen --> report["report.py<br/>fill docs, HTML"]
```

An arrow means "calls". `synthetic.py` makes fake traces for the tests.

The defended run adds `defended.py` (the entry point and its stage list), `defstage.py` (one stage per process), `defenses.py` (the two defenses behind one interface), `walkietalkie.py`, `wtfpad_approx.py`, `defresults.py` (numbers, offline), `defense_figures.py` (4 figures) and `defreport.py` (results, figures, `docs/defenses.md`). They call the same engines as the undefended study (`leakage.py`, `leakstudy.py`, `openworld.py`, `figures.py`).

## Setup

I need [uv](https://docs.astral.sh/uv/) and, for real training, an NVIDIA GPU. I developed on an RTX 3050 Laptop with 4 GB. The versions are pinned in `pyproject.toml` and `uv.lock` (torch 2.5.1, numpy 2.1.3, matplotlib 3.10.9).

```bash
uv sync
PYTHONPATH=src uv run pytest      # no real data and no GPU needed
```

## Data

The `data/` folder is gitignored. The DF authors' own dataset is no longer available, so I use the public KU Leuven (AWF) data of Rimmer et al. from `https://tor-wf-dl.distrinet-research.be/files/`.

| File | What it is |
|---|---|
| `data/awf/tor_100w_2500tr.npz` | 100 monitored sites, 249,983 traces (about 2,500 each) |
| `data/awf/tor_open_400000w.npz` | 399,989 unmonitored traces, one per site |
| `data/awf/tor_time_test{10d,2w,4w,6w}_200w_100tr.npz` | 200 sites x 100 traces, crawled later (the 3d file is the training crawl and is not used) |
| `data/drift/Drift90.npz` | NetCLR crawl, MIT licence (download command in `docs/results.md`) |

Each `data` array holds packet directions: +1 outgoing, -1 incoming, 0 padding. Each trace is 5,000 cells wide. The label array of the AWF files is a pickle. `data.py` reads it with a whitelisting unpickler, so I never pass `allow_pickle=True`. The pipeline checks that all input files exist before it starts.

## Tests and smoke runs

`PYTHONPATH=src uv run pytest` runs the tests on synthetic data. They include a run of the whole pipeline on tiny fake data (1 epoch, CPU) and a test that fails if any of the 14 figures is not produced by the offline step.

I never start the real run from a test. To check the pipeline by hand on fake data:

```bash
uv run python -m df_repro.synthetic --out data/synthetic.npz --per-class 10 --out-open data/synthetic_open.npz --unmonitored 400
```

## Caveats

- The dataset differs from DF's, so my closed-world accuracy and the paper's 98.3% are not the same experiment.
- The unmonitored pool has one trace per site, which is friendlier than real browsing.
- Precision at base rates above 1 is computed from the measured rates. I do not build a test set at that mix.
- The cap of 1% on the validation FPR is my choice. The paper does not use it.
- Three seeds give rough standard deviations.
- The Drift90 test mixes real change with differences in crawler and processing, so I call it a cross-crawl test.
