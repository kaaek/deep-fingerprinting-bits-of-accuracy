"""Scoring stage: run the trained models once on every set and save per-trace scores. Everything after this stage is offline.

    python -m df_repro.score --run-dir runs/v2/seed0 --seed 0 --which both

The sets (all of them are used by the offline analysis in `results.py`, so nothing is scored twice):
    closed-world model (100 outputs), file scores/closed.npz, fields y and logp (full log-softmax, float32):
        closed            the closed-world test split of the seed
        10d 2w 4w 6w      the time-drift sets (traces that also occur in the training file are removed)
        drift90_superior, drift90_inferior   the Drift90 traces of the sites shared with the 100 monitored sites
    Standard model (101 outputs), file scores/standard.npz, fields of `runlog.standard_scores` and y:
        mon_valid, mon_test    the monitored validation and test splits of the seed
        unm_valid, unm_test    the unmonitored pool split (validation = 1/9 of the 20% part, test = the other 80%)
        drift_<age>            the time-drift sets
The Standard model is not run on Drift90 (not asked for). Both files have a .json manifest (seed, git commit, weights checksum).
The weights are only read here. A finished file is never rewritten by the pipeline, so a restart skips it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import runlog
from .crossdata import DEFAULT_FILE, URL, load_drift90
from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ, load_labels, load_splits, load_unmonitored
from .drift import load_drift_sets
from .model import DF
from .standard import N_SITES, UNM_CLASS, split_pool_for_standard


def class_names(npz):
    """Site names in class order (np.unique of the labels, the order every run uses)."""
    return np.unique(load_labels(npz))


def _load_model(path, n_classes, device):
    model = DF(n_classes=n_classes).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def score_closed(run_dir, seed, npz=DEFAULT_NPZ, time_dir="data/awf", drift90=DEFAULT_FILE, device="cpu", drift=None, d90=None):
    """Closed-world model on the closed test split, the drift ages and Drift90 -> scores/closed.npz. `drift` and `d90` are the
    loaded sets ((data, info) from `load_drift_sets` / `load_drift90`) and are read from the files when not given."""
    run = Path(run_dir)
    device = torch.device(device)
    classes = class_names(npz)
    drift = drift or load_drift_sets(npz, time_dir, classes)
    d90 = d90 or (load_drift90(drift90, classes) if Path(drift90).exists() else ({}, None))
    model = _load_model(run / "df_awf100.pt", N_SITES, device)
    sets = {"closed": load_splits(npz, seed=seed)["test"], **drift[0], **{f"drift90_{k}": v for k, v in d90[0].items()}}
    out = {}
    for name, (x, y) in sets.items():
        out[name] = {"y": y, "logp": runlog.logp_scores(model, x, device)}
        print(f"seed {seed} closed-world model: {name} {len(y)} traces, accuracy {(out[name]['logp'].argmax(1) == y).mean():.4f}", flush=True)
    metrics = json.loads((run / "metrics.json").read_text())
    return runlog.save_scores(run / "scores" / "closed.npz", out, seed=seed, weights_sha256=runlog.sha256_file(run / "df_awf100.pt"),
                              closed_test_accuracy_in_metrics_json=metrics["test_accuracy"], drift=drift[1],
                              drift90=None if d90[1] is None else {k: d90[1][k] for k in ("source", "n_sites_shared", "n_traces")},
                              drift90_url=URL)


def score_standard(run_dir, seed, npz=DEFAULT_NPZ, open_npz=DEFAULT_OPEN_NPZ, time_dir="data/awf", max_unmonitored=0,
                   device="cpu", drift=None):
    """Standard model on the monitored and unmonitored validation and test traces and on the drift ages -> scores/standard.npz."""
    run = Path(run_dir)
    device = torch.device(device)
    classes = class_names(npz)
    drift = drift or load_drift_sets(npz, time_dir, classes)
    model = _load_model(run / "standard" / "df_standard.pt", N_SITES + 1, device)
    splits = load_splits(npz, seed=seed)
    pool = load_unmonitored(open_npz, max_traces=max_unmonitored, seed=seed)
    i_tr, i_va, i_te = split_pool_for_standard(len(pool), seed)
    sets = {"mon_valid": splits["valid"], "mon_test": splits["test"],
            "unm_valid": (pool[i_va], np.full(len(i_va), UNM_CLASS, dtype=np.int64)),
            "unm_test": (pool[i_te], np.full(len(i_te), UNM_CLASS, dtype=np.int64)),
            **{f"drift_{k}": v for k, v in drift[0].items()}}
    out = {name: runlog.standard_scores(model, x, device, y=y) for name, (x, y) in sets.items()}
    for name, (_, y) in sets.items():
        out[name]["y"] = y
    out["unm_valid"]["pool_index"], out["unm_test"]["pool_index"] = i_va, i_te       # row numbers into the loaded pool
    hist = json.loads((run / "standard" / "train_history.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    return runlog.save_scores(run / "scores" / "standard.npz", out, seed=seed,
                              weights_sha256=runlog.sha256_file(run / "standard" / "df_standard.pt"),
                              n_train_monitored=int(metrics["n_train"]), n_train_unmonitored=int(len(i_tr)),
                              n_pool=int(len(pool)), max_unmonitored=int(max_unmonitored),
                              best_epoch=hist.get("best_epoch"), best_valid_acc=hist.get("best_valid_acc"))


def main():
    ap = argparse.ArgumentParser(description="score the trained models of one seed and save the per-trace scores")
    ap.add_argument("--run-dir", required=True, help="e.g. runs/v2/seed0")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--which", choices=("closed", "standard", "both"), default="both")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--time-dir", default="data/awf")
    ap.add_argument("--drift90", default=DEFAULT_FILE)
    ap.add_argument("--max-unmonitored", type=int, default=0, help="0 = whole pool (must match the training stage)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.which in ("closed", "both"):
        score_closed(a.run_dir, a.seed, a.npz, a.time_dir, a.drift90, a.device)
    if a.which in ("standard", "both"):
        score_standard(a.run_dir, a.seed, a.npz, a.open_npz, a.time_dir, a.max_unmonitored, a.device)


if __name__ == "__main__":
    main()
