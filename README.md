# df-open-world

PyTorch reproduction of the closed-world result of **Deep Fingerprinting** (Sirinam, Imani,
Juarez, Wright, CCS 2018), the first step of a course project (EECE 635) on how much of
DF's accuracy survives when its evaluation assumptions are relaxed.

Read `docs/df-notes.md` first (what each model stage does, DF's assumptions, ambiguities),
then `docs/results.md` (our numbers).

> **Dataset caveat.** DF's own dataset (95 sites x 1,000 traces) is no longer downloadable
> (the authors' Google Drive links are dead). We use the public KU Leuven / AWF dataset of
> Rimmer et al. instead (100 sites x ~2,500 traces). Our accuracy is therefore **only
> approximately comparable** to the paper's 98.3%; this is not an exact reproduction.

## Layout

```
src/df_repro/data.py       load the .npz, seeded stratified 8:1:1 split, dataset stats
src/df_repro/model.py      the DF CNN (paper Appendix A, Table 1)
src/df_repro/train.py      training loop, test evaluation, saves weights + metrics.json
src/df_repro/synthetic.py  SYNTHETIC stand-in data for tests/smoke runs (not real traces)
src/df_repro/aggregate.py  mean/std over seeds of the per-seed metrics
src/df_repro/openworld.py  open-world evaluation: softmax threshold, TPR/FPR, precision per base rate
tests/test_df.py           loader shape test + one-batch forward/train-step smoke test
tests/test_openworld.py    metric arithmetic on a hand-computed example, unmonitored loader
docs/df-notes.md           understanding aid          docs/results.md   results note
docs/open-world.md         open-world stage: base rates, threshold, design (run on real data, section 7)
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for real training, an NVIDIA GPU
(developed on an RTX 3050 Laptop, 4 GB). Dependencies are pinned in `pyproject.toml` /
`uv.lock` (torch 2.5.1 CUDA 12.4 build, numpy 2.1.3).

```bash
uv sync                      # ~3 GB of CUDA wheels
export PYTHONPATH=src        # or prefix each command below with it
```

## Data (never committed; `data/` is gitignored)

```bash
mkdir -p data/awf
curl -fL -o data/awf/tor_100w_2500tr.npz \
  https://tor-wf-dl.distrinet-research.be/files/tor_100w_2500tr.npz
sha256sum data/awf/tor_100w_2500tr.npz
```

| | |
|---|---|
| Source | https://tor-wf-dl.distrinet-research.be/files/tor_100w_2500tr.npz (hosted by the dataset's authors, linked from github.com/DistriNet/DLWF) |
| Size | 70,754,999 bytes |
| sha256 | `6b284576f2b482bc3676bd7d71b863bdd671c67bef611fac683f41a6d15bc750` |
| Contents | `data` int16 [249,983 x 5000] (directions +1/-1, 0 = padding); `labels` object [249,983] (100 site names) |
| Per site | 2,498-2,500 traces |

The label array is a pickle; `data.py` reads it with a whitelisting unpickler (it does not
use `allow_pickle=True`).

Print dataset statistics (also shows the checksum):

```bash
uv run python -m df_repro.data
```

Split (fixed seed 0, stratified per site, the DF paper's 8:1:1): train 199,983 /
valid 25,000 / test 25,000. Statistics from the real file: 100 classes, label range 0-99,
mean trace length 3,120 cells (26% of traces fill all 5,000 cells), 9.7% of cells outgoing.

## Run

```bash
uv run pytest                                   # light tests, no real data needed
uv run python -m df_repro.train                 # real run: 30 epochs, batch 128, Adamax lr 0.002
# outputs (gitignored): runs/awf100/df_awf100.pt  and  runs/awf100/metrics.json
```

Smoke runs without real data (SYNTHETIC traces, accuracy meaningless):

```bash
uv run python -m df_repro.synthetic --out data/synthetic.npz
uv run python -m df_repro.train --npz data/synthetic.npz --limit 2000 --epochs 1 --device cpu \
  --out-dir runs/smoke   # scratch dir: the default would overwrite runs/awf100
```

GPU memory: batch 128 in fp32 peaks at about 1.1 GB, well inside 4 GB, so the paper's batch
size was kept unchanged. `--device cpu` works for tiny runs only.

## Open world (stage 2; run on real data, results in docs/open-world.md section 7 and docs/results.md)

Read `docs/open-world.md`. It needs the closed-world weights above plus the unmonitored pool
(105,724,222 bytes, not downloaded yet; deflate-compressed, expect slow reading):

```bash
curl -fL -C - -o data/awf/tor_open_400000w.npz \
  https://tor-wf-dl.distrinet-research.be/files/tor_open_400000w.npz
uv pip install matplotlib      # optional, only for the plot (not in uv.lock)
uv run python -m df_repro.openworld          # whole pool, seed 0; table + runs/openworld/{results.json,table.md,open_world.png}
```

Smoke run without real data (SYNTHETIC traces and untrained random weights: numbers are meaningless):

```bash
uv run python -m df_repro.synthetic --out data/synthetic.npz --per-class 40 \
  --out-open data/synthetic_open.npz --unmonitored 600
uv run python -m df_repro.openworld --npz data/synthetic.npz --open-npz data/synthetic_open.npz \
  --weights <any 100-class DF state dict> --device cpu
```

Multi-seed runs: `--seed S` on both `train` and `openworld` (one seed drives the monitored split, the
unmonitored valid/test split, initial weights, epoch shuffling and dropout), then
`uv run python -m df_repro.aggregate --seeds 0 1 2`. Commands and details: `docs/open-world.md`, section 8a.
