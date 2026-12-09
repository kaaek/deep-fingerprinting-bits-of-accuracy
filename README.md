# df-open-world

This is my EECE 635 course project. I reproduce the Deep Fingerprinting (DF) attack in PyTorch, then test how much of its accuracy survives when I relax its test assumptions.

DF is a website fingerprinting attack (Sirinam, Imani, Juarez, Wright, CCS 2018). The attacker watches the encrypted Tor traffic of a user and guesses which website the user visited. A CNN does the guessing from the direction of each packet.

## The question

DF reports 98.3% accuracy. It gets that number in a friendly setting: every test visit is to a site the attacker trained on, and the test traffic comes from the same crawl as the training traffic. I ask how the number changes when I remove each of these favours, one at a time.

I call each removal a **relaxation**: I drop one assumption of the original evaluation and measure again. I have done three so far. I also looked at which sites carry the errors.

1. **Open world.** The user also visits sites the attacker never saw, and those visits are far more common than the monitored ones.
2. **Time drift.** I test on traces collected 10 days to 6 weeks after the training crawl.
3. **Cross-dataset.** I test the same models on a different Tor crawl (NetCLR Drift90), with no retraining.

The per-site error analysis is not a third relaxation. It reads the saved scores of the first two and asks which sites cause the errors.

## Status

Done:

- Closed-world reproduction: 99.52% test accuracy (mean of 3 seeds). The paper reports 98.3% on a different dataset, so the two numbers are close but not the same experiment.
- Open-world evaluation with a softmax threshold, on the full 400k-trace unmonitored pool, seeds 0, 1 and 2.
- DF's "Standard" model (an extra output class for unmonitored traffic), seeds 0, 1 and 2.
- Time drift for the same 3 seeds, with both methods.
- Cross-dataset test on the Drift90 crawl (57 shared sites), seeds 0, 1 and 2, no retraining.
- Per-trace scores are saved, so every table and figure rebuilds offline.
- Per-site error analysis (`persite.py`), offline from the saved scores. The errors are concentrated, and the weak sites are mostly not the same in every seed.
- Leakage metrics (`leakage.py`, `leakscores.py`, `leakstudy.py`): bits leaked by the closed-world models, in the closed world, under time drift and on Drift90, as bounds with bootstrap intervals. Offline from saved scores, one number set in `runs/leakage.json`, definitions and results in `docs/leakage.md`.
- `pytest` passes (73 tests, no GPU or dataset needed).

The headline result: the threshold method keeps a true positive rate of 92.8% at a false positive rate of 1.04%. That looks good, but precision falls to 47% when unmonitored visits outnumber monitored ones 100 to 1. After 6 weeks of drift, closed-world accuracy falls from 99.5% to 90.6%. On the Drift90 crawl, which is a different crawl years later, it falls to 2.3% (chance is 1%). This mixes real change with differences in crawler and processing, so I call it a cross-crawl test (see `docs/results.md`, section 7).

The per-site result: the worst 5 sites carry 35% of the closed-world errors (16% would be chance), and one pair does most of it. dictionary.com is called thesaurus.com in 22% of all errors. For the threshold method the worst 10 sites receive 72% of the false alarms, and abs-cbn.com alone receives 19%. Under drift, 80 of 100 sites stay above 90% recall at 6 weeks, and the sites that fall first differ from age to age. Details are in `docs/results.md`, section 5.

The leakage result: in the closed world the models leak 6.64 of the 6.64 bits that 100 sites allow (maximal leakage). After 6 weeks of drift the maximal leakage is 6.43 bits, while the cross-entropy bound falls from 6.61 to 5.71 bits. On Drift90 accuracy is near chance, yet maximal leakage is 3.70 bits (superior set), because the model's wrong answers still depend on the site. A low accuracy does not mean low leakage. Every value is a lower bound from a finite test set and one guesser (DF). See `docs/leakage.md`.

Two self-contained write-ups, each with its own `figures/` folder, are at the project root: [`results-persite/`](results-persite/README.md) (per-site error analysis) and [`results-drift90/`](results-drift90/README.md) (cross-dataset test on Drift90).

Open:

- The next relaxation is not chosen. Candidates are fewer training traces, imbalanced classes and shorter inputs. See [what to do next](#what-to-do-next).
- Only 3 seeds, so the standard deviations are rough.
- `docs/c4.html` is out of date (it describes commit `f50268a`, before seeds, Standard model and drift).

## Start here tomorrow

1. Read this README, then `docs/results.md` (all numbers in one place).
2. Run `uv sync` and `PYTHONPATH=src uv run pytest`. Expect 73 passed.
3. Open `docs/figures/open_world.png` and `docs/report.html` to see what the figures and the report look like.
4. Read `docs/open-world.md` sections 1 to 4. They explain base rate, threshold and precision.
5. Pick the next relaxation (see below). Time drift is already done, so the old note "time drift is the recommended next one" is out of date.

## What the pipeline does

```mermaid
flowchart LR
    A["tor_100w_2500tr.npz<br/>100 monitored sites"] --> B["data.py<br/>split 8:1:1 by seed"]
    B --> C["train.py<br/>DF, 100 outputs"]
    C --> W["df_awf100.pt<br/>closed-world weights"]
    P["tor_open_400000w.npz<br/>399,989 unmonitored traces"] --> U["split 20% valid<br/>80% test"]
    W --> O["openworld.py<br/>softmax threshold"]
    B --> O
    U --> O
    O --> R1["openworld/results.json<br/>TPR, FPR, precision"]
    B --> S["standard.py<br/>DF, 101 outputs"]
    U --> S
    S --> R2["standard/results.json"]
    T["tor_time_test*.npz<br/>10d, 2w, 4w, 6w"] --> D["drift.py"]
    W --> D
    S --> D
    D --> R3["drift.json"]
    W --> LS["leakscores.py<br/>full log-softmax"]
    S --> LS
    D --> LS
    CD --> LS
    LS --> LK["leakstudy.py + leakage.py<br/>bits leaked, bounds, CI"]
    O --> LK
    LK --> R5["leakage.json<br/>docs/leakage.md"]
    R5 --> RP
    X["Drift90.npz<br/>NetCLR crawl"] --> CD["crossdata.py"]
    W --> CD
    CD --> R4["crossdata.json"]
    R1 --> G["aggregate.py<br/>multiseed.json"]
    R1 --> RP["report.py<br/>docs/report.html"]
    R2 --> RP
    R3 --> RP
    R4 --> RP
    G --> RP
    O --> PS["persite.py<br/>per-site errors"]
    D --> PS
    PS --> RP
```

The two data files I use for the open world are the monitored crawl and the unmonitored pool. The time-drift files are small test sets from later crawls. `Drift90.npz` is a small test set from a different crawl.

## Module map

```mermaid
flowchart TB
    subgraph core["Core"]
        data["data.py<br/>load, split, labels"]
        model["model.py<br/>DF network"]
        train["train.py<br/>training loop"]
    end
    subgraph relax["Relaxations"]
        ow["openworld.py<br/>threshold, plot"]
        std["standard.py<br/>101-class model"]
        drift["drift.py<br/>later crawls"]
        cross["crossdata.py<br/>another crawl"]
    end
    subgraph leak["Leakage metrics"]
        lscores["leakscores.py<br/>full log-softmax, inference only"]
        lstudy["leakstudy.py<br/>apply, figures, docs/leakage.md"]
        lengine["leakage.py<br/>pure numpy metrics"]
    end
    subgraph out["Outputs and tooling"]
        runlog["runlog.py<br/>save per-trace scores"]
        agg["aggregate.py<br/>mean and std over seeds"]
        regen["regen.py<br/>rebuild from scores"]
        backfill["backfill.py<br/>score old runs"]
        report["report.py<br/>HTML report"]
        persite["persite.py<br/>per-site errors, offline"]
        synth["synthetic.py<br/>fake traces for tests"]
    end
    train --> data
    train --> model
    ow --> data
    ow --> model
    std --> ow
    drift --> data
    cross --> data
    cross --> drift
    ow --> runlog
    std --> runlog
    drift --> runlog
    cross --> runlog
    regen --> runlog
    regen --> agg
    regen --> report
    regen --> persite
    persite --> runlog
    persite --> ow
    persite --> drift
    backfill --> runlog
    lscores --> runlog
    lscores --> drift
    lscores --> cross
    lstudy --> lengine
    lstudy --> runlog
    regen --> lstudy
    report --> lstudy
```

An arrow means "imports". `synthetic.py` is only used by tests and smoke runs.

## Setup

I need [uv](https://docs.astral.sh/uv/) and, for real training, an NVIDIA GPU. I developed on an RTX 3050 Laptop with 4 GB. The versions are pinned in `pyproject.toml` and `uv.lock` (torch 2.5.1, numpy 2.1.3).

```bash
uv sync                  # about 3 GB of CUDA wheels
export PYTHONPATH=src    # or prefix each command with it
uv run pytest            # 73 tests, no real data needed
```

`matplotlib` is pinned in `pyproject.toml` and `uv.lock`, so `uv sync` installs it. All figures use the Agg backend, so no display is needed.

## Data

The `data/` folder is gitignored. The DF authors' own dataset is no longer downloadable, so I use the public KU Leuven (AWF) dataset of Rimmer et al. All files come from `https://tor-wf-dl.distrinet-research.be/files/`.

| File | What it is | Size |
|---|---|---|
| `tor_100w_2500tr.npz` | 100 monitored sites, 249,983 traces (about 2,500 each) | 70,754,999 bytes |
| `tor_open_400000w.npz` | 399,989 unmonitored traces, one per site | 105,724,222 bytes |
| `tor_time_test{3d,10d,2w,4w,6w}_200w_100tr.npz` | 200 sites x 100 traces, crawled later | 5.7 MB each |
| `drift/Drift90.npz` | NetCLR crawl, 93 sites (57 shared with the 100), int8 like AWF, MIT licence | 7,446,346 bytes |

Each `data` array holds packet directions: +1 outgoing, -1 incoming, 0 padding. Each trace is 5,000 cells wide.

```bash
mkdir -p data/awf
curl -fL -o data/awf/tor_100w_2500tr.npz \
  https://tor-wf-dl.distrinet-research.be/files/tor_100w_2500tr.npz
sha256sum data/awf/tor_100w_2500tr.npz   # 6b284576f2b482bc3676bd7d71b863bdd671c67bef611fac683f41a6d15bc750
uv run python -m df_repro.data           # prints dataset statistics
```

`Drift90.npz` comes from the NetCLR repository (download command in `docs/results.md`, section 7). It goes in `data/drift/`.

The label array of the AWF files is a pickle. `data.py` reads it with a whitelisting unpickler, so I never pass `allow_pickle=True`.

## Run

The seed drives everything random: the monitored split, the unmonitored split, the initial weights, the epoch shuffle and dropout. Each training run takes about 75 minutes on my GPU.

```bash
export PYTHONPATH=src
for s in 0 1 2; do
  uv run python -m df_repro.train     --seed $s --out-dir runs/seed$s
  uv run python -m df_repro.openworld --seed $s --weights runs/seed$s/df_awf100.pt \
        --out-dir runs/seed$s/openworld
  uv run python -m df_repro.standard  --seed $s --out-dir runs/seed$s/standard
done
uv run python -m df_repro.drift       # needs the tor_time_test files in data/awf
uv run python -m df_repro.crossdata   # needs data/drift/Drift90.npz
uv run python -m df_repro.leakscores --runs runs --seeds 0 1 2    # full log-softmax for the leakage metrics (inference only)
uv run python -m df_repro.aggregate --seeds 0 1 2    # writes runs/multiseed.json
uv run python -m df_repro.persite --runs runs --out runs/persite.json --npz data/awf/tor_100w_2500tr.npz   # offline
uv run python -m df_repro.leakstudy --runs runs --out runs/leakage.json --figures docs/figures \
      --doc docs/leakage.md --npz data/awf/tor_100w_2500tr.npz   # offline: bits leaked, figures, docs/leakage.md
uv run python -m df_repro.report --runs runs --out docs/report.html
```

This is the whole from-scratch rerun: training, the open world, drift, Drift90, the leakage scores, the leakage metrics and the report. `leakscores` reads the weights and the data. Every later step reads only saved files.

After the GPU stages, one command rebuilds every table, the leakage numbers, all figures, the report and `docs/leakage.md` from the saved scores, and prints any number that differs from the stored files:

```bash
uv run python -m df_repro.regen --runs runs --seeds 0 1 2 --report docs/report.html --npz data/awf/tor_100w_2500tr.npz
```

Runs made before `leakscores.py` existed have no `scores/leakage.npz`. I filled them in without retraining: `leakscores` runs inference once with the saved weights, as `backfill.py` does for the older score files. The Drift90 scores were also missing on the big partition, so I ran `crossdata.py` again. Its numbers equal the ones in `docs/results.md`. Each saved arg-max is compared with the guess saved by the earlier stage, and the number of differences is stored in the manifest (0 for all seeds and sets).

Smoke test with fake traces (the numbers mean nothing):

```bash
uv run python -m df_repro.synthetic --out data/synthetic.npz
uv run python -m df_repro.train --npz data/synthetic.npz --limit 2000 --epochs 1 \
  --device cpu --out-dir runs/smoke
```

## Where results live

`runs/` is gitignored. Large runs, with all per-trace scores, are on the big partition at `/home/khalil/Data/firstmate/projects/df-open-world/runs/` (the home disk has only a few GB free). The copy in this worktree has weights and JSON results, but not the `scores/` folders.

| Path | Content |
|---|---|
| `runs/seedN/metrics.json` | closed-world accuracy, per-epoch history, timing |
| `runs/seedN/openworld/results.json` | threshold method: tau, TPR, FPR, precision per base rate |
| `runs/seedN/standard/results.json` | Standard model results |
| `runs/seedN/scores/*.npz` | per-trace scores (big partition only) |
| `runs/multiseed.json` | mean and std over seeds 0 to 2 |
| `runs/drift.json` | time-drift results |
| `runs/persite.json` | per-site errors: closed world, threshold method, drift |
| `runs/crossdata.json` | cross-dataset results (Drift90) |
| `runs/seedN/scores/leakage.npz` | full log-softmax of both models on the closed-world test split, the drift sets and Drift90 (about 50 MB per seed, big partition only) |
| `runs/leakage.json` | leakage metrics: bits, bounds, bootstrap intervals, null values, per-site values, open-world base-rate note |
| `runs/check/` | seed 0 reproduction check on a 100k pool sample |
| `docs/figures/*.png`, `*.pdf` | every figure of the report, one file per figure (PNG to view, PDF for vector use) |
| `docs/report.html` | the generated report |

To rebuild every table and figure without a GPU, I run `uv run python -m df_repro.regen --runs <runs> --seeds 0 1 2 --report report.html`. It prints any number that differs from the stored files. The figures are drawn by `src/df_repro/figures.py`, which sets one academic style (Okabe-Ito colors, grid lines, titles and units on every axis). With `--report docs/report.html` the figures go to `docs/figures/` and the report shows those same files.

## Results in one table

All values are test-set means over seeds 0, 1 and 2. Full tables are in `docs/results.md`.

| Method | TPR | FPR | Precision 1:1 | 10:1 | 100:1 | 1000:1 |
|---|---|---|---|---|---|---|
| Threshold, tau chosen for 1% validation FPR | 92.8% | 1.04% | 98.9% | 89.9% | 47.1% | 8.2% |
| Standard, arg-max | 99.4% | 2.01% | 98.0% | 83.2% | 33.1% | 4.7% |
| Standard, tau chosen for 1% validation FPR | 99.1% | 1.03% | 99.0% | 90.5% | 49.0% | 8.8% |

Closed-world accuracy is 99.52% (std 0.09 points). Precision at 100:1 and 1000:1 is an estimate: I compute it from TPR and FPR, I do not build a test set with that mix.

## What to do next

Pick one relaxation and follow the pattern of the others. Each one adds a module, a test, a results file and a section in `docs/results.md`.

| Candidate | What changes | Cost |
|---|---|---|
| Fewer training traces | train on 50, 100, 200 traces per site | 3 short GPU runs per setting |
| Imbalanced classes | test on skewed site frequencies | evaluation only |
| Shorter inputs | cut traces at 500 to 2,000 cells | one run per length |

No GPU run is outstanding. The seed 0 reproduction check, the seeds 0 to 2, the Standard model and the drift run are all finished.

## Docs

- `docs/df-notes.md`: the DF paper and model, stage by stage.
- `docs/open-world.md`: base rate, threshold rule, Standard model, drift, overlap check, seeds.
- `docs/results.md`: every number, with its source file.
- `docs/leakage.md`: definitions of the leakage metrics and their results, written by `leakstudy.py` from `runs/leakage.json`.
- `docs/report.html`: the generated report (do not edit by hand; `report.py` writes it).
- `docs/c4.html`: an older map of the repo. It is out of date.

## Caveats

- The dataset differs from DF's, so 99.5% against 98.3% is not a reproduction check.
- The unmonitored pool has one trace per site, which is friendlier than real browsing.
- 92 of the 100 monitored sites also appear in the pool. This changes false alarms by 16 out of 844 in the 100k run, so I ignore it.
- The Standard model saw unmonitored traces in training; the threshold method did not.
- The cross-dataset result mixes several causes. The crawl is years older, the browser is Tor Browser 11 against 6.5, and cells are estimated from TLS record lengths. Only 57 of the 100 sites are shared. I can not separate these causes.
