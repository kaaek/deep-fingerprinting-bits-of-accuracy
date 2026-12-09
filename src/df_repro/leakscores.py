"""Save the full log-softmax of the trained models, which the leakage metrics need (top-k, rank, cross-entropy).

    python -m df_repro.leakscores --runs runs --seeds 0 1 2        # writes runs/seedN/scores/leakage.npz (+ .json)

The older score files keep only the top-1 guess and its confidence, so they cannot give a cross-entropy or a rank. This
stage runs inference once, with the saved weights, on the same traces as the other stages:
    closed            the closed-world test split of the seed (25,000 traces)
    10d 2w 4w 6w      the time-drift sets, with the traces that also occur in the training file removed (as drift.py does)
    drift90_superior, drift90_inferior   the 57 shared sites of the Drift90 crawl (as crossdata.py does)
Models: `threshold` = the closed-world model (100 outputs), `standard` = the 101-output model (not run on Drift90, as in
crossdata.py). It is the backfill path for runs made before this file existed: no retraining, only inference.
Each stored arg-max is compared with the pred saved by the earlier stage; the number of differences is printed and kept in
the manifest (GPU float noise can flip an exact tie).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import runlog
from .crossdata import DEFAULT_FILE, SETS as DRIFT90_SETS, load_drift90
from .data import DEFAULT_NPZ, load_labels, load_splits
from .drift import AGES, FILE, drop_seen, load_time_file, row_hashes
from .standard import N_SITES

DRIFT_TAGS = tuple(t for t in AGES if t != "3d")      # 3d is the training crawl itself (see docs/results.md section 4)


def drift_data(npz, time_dir, classes):
    """The time-drift sets exactly as drift.main builds them: {tag: (x, y)}."""
    from .data import load_npz
    seen = row_hashes(load_npz(npz)[0])
    out = {}
    for t in AGES:
        x, y = load_time_file(Path(time_dir) / FILE.format(tag=t), classes)
        x, y, _ = drop_seen(x, y, seen)
        if len(y):
            out[t] = (x, y)
    return out


def compare_pred(logp, pred_saved):
    """Number of traces whose arg-max differs from the pred saved earlier."""
    return int((logp.argmax(1) != np.asarray(pred_saved)).sum())


def main():
    from .model import DF
    ap = argparse.ArgumentParser(description="save full log-softmax scores for the leakage metrics")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--time-dir", default="data/awf")
    ap.add_argument("--drift90", default=DEFAULT_FILE)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    classes = np.unique(load_labels(a.npz))
    drift = drift_data(a.npz, a.time_dir, classes)
    d90, d90_info = load_drift90(a.drift90, classes) if Path(a.drift90).exists() else ({}, None)
    for s in a.seeds:
        run = Path(a.runs) / f"seed{s}"
        thr = DF(n_classes=N_SITES).to(device)
        thr.load_state_dict(torch.load(run / "df_awf100.pt", map_location=device, weights_only=True))
        std = None
        if (run / "standard" / "df_standard.pt").exists():
            std = DF(n_classes=N_SITES + 1).to(device)
            std.load_state_dict(torch.load(run / "standard" / "df_standard.pt", map_location=device, weights_only=True))
        sets = {"closed": load_splits(a.npz, seed=s)["test"], **drift, **{f"drift90_{k}": d90[k] for k in d90}}
        out, diffs = {}, {}
        old_thr, old_drift = runlog.load_scores(run / "scores" / "threshold.npz"), None
        if (run / "scores" / "drift.npz").exists():
            old_drift = runlog.load_scores(run / "scores" / "drift.npz")
        old_cross = runlog.load_scores(run / "scores" / "crossdata.npz") if (run / "scores" / "crossdata.npz").exists() else None
        for name, (x, y) in sets.items():
            rec = {"y": y, "threshold_logp": runlog.logp_scores(thr, x, device)}
            if std is not None and not name.startswith("drift90"):
                rec["standard_logp"] = runlog.logp_scores(std, x, device)
            out[name] = rec
            if name == "closed":
                ref, key = old_thr["mon_test"], None
            elif name.startswith("drift90_"):
                ref = old_cross[name.split("_", 1)[1]] if old_cross else None
            else:
                ref = old_drift[name + "__threshold"] if old_drift else None
            if ref is not None:
                if len(ref["y"]) != len(y) or (np.asarray(ref["y"]) != y).any():
                    raise SystemExit(f"{name}: the labels differ from the saved scores, so the traces are not the same")
                diffs[name] = compare_pred(rec["threshold_logp"], ref["pred"])
        print(f"seed {s}: arg-max differs from the saved pred on", diffs)
        runlog.save_scores(run / "scores" / "leakage.npz", out, seed=s, argmax_differences=diffs,
                           weights_sha256=runlog.sha256_file(run / "df_awf100.pt"),
                           drift90=None if d90_info is None else {k: d90_info[k] for k in ("source", "n_sites_shared", "n_traces")})


if __name__ == "__main__":
    main()
