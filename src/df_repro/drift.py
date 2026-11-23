"""Time drift: test the trained closed-world models on traces collected days or weeks later.

Files (Rimmer et al., https://tor-wf-dl.distrinet-research.be/files/): tor_time_test{3d,10d,2w,4w,6w}_200w_100tr.npz,
each `data` int16 [20000, 5000] and `labels` (200 sites x 100 traces). Only the sites that are also among the
100 monitored sites of the training file are kept. The age is counted from the training crawl (see docs).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import DEFAULT_NPZ, INPUT_LEN, _read_header, fix_length, load_labels, normalize_site
import zipfile

AGES = {"3d": 3, "10d": 10, "2w": 14, "4w": 28, "6w": 42}   # age in days
FILE = "tor_time_test{tag}_200w_100tr.npz"


def load_time_file(path, class_names, chunk=5000):
    """-> (X int8 [m, 5000], y int64 [m]) for the traces whose site is one of `class_names` (y = index into it)."""
    index = {normalize_site(n): i for i, n in enumerate(class_names)}
    names = load_labels(path)
    y_all = np.array([index.get(normalize_site(n), -1) for n in names])
    keep = np.flatnonzero(y_all >= 0)
    x = np.empty((len(keep), INPUT_LEN), dtype=np.int8)
    with zipfile.ZipFile(path) as z, z.open("data.npy") as fh:
        shape, fortran, dtype = _read_header(fh)
        if fortran or len(shape) != 2 or shape[0] != len(names):
            raise ValueError(f"unexpected data array {shape}")
        done = 0
        for i in range(0, shape[0], chunk):
            m = min(chunk, shape[0] - i)
            buf = np.frombuffer(fh.read(m * shape[1] * dtype.itemsize), dtype=dtype).reshape(m, shape[1])
            rows = keep[(keep >= i) & (keep < i + m)] - i
            x[done:done + len(rows)] = fix_length(buf[rows])
            done += len(rows)
    return x, y_all[keep]


def row_hashes(x):
    """Set of md5 digests of the rows of an int8 matrix (to spot traces that are identical to training traces)."""
    return {hashlib.md5(r.tobytes()).digest() for r in x}


def drop_seen(x, y, seen):
    """Remove the traces whose exact bytes occur in `seen` (they are not new data). -> (x, y, n_removed)."""
    fresh = np.array([hashlib.md5(r.tobytes()).digest() not in seen for r in x], dtype=bool)
    return x[fresh], y[fresh], int((~fresh).sum())


def drift_row(conf, pred, y, tau):
    """Accuracy of the closed-world answer, and the share answered with the right site at threshold tau."""
    return {"closed_accuracy": float((pred == y).mean()),
            "site_recall_at_tau": float(((conf >= tau) & (pred == y)).mean()), "n": int(len(y))}


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "values": v.tolist()}


def seed_record(drift_scores, tau, baseline, tags, n_sites=100):
    """One seed's drift numbers from saved per-trace scores: drift_scores[tag]["threshold"|"standard"] -> field arrays
    (+ `y`). Used by the live command and by regen, so both give identical numbers."""
    rec = {"baseline_test_accuracy": baseline, "tau": tau, "closed": {}, "standard": {}}
    for t in tags:
        c = drift_scores[t]["threshold"]
        rec["closed"][t] = drift_row(c["conf"], c["pred"], c["y"], tau)
        if "standard" in drift_scores[t]:
            s = drift_scores[t]["standard"]
            rec["standard"][t] = {"site_recall_argmax": float((s["pred"] == s["y"]).mean()),
                                  "closed_accuracy": float((s["site_pred"] == s["y"]).mean()),
                                  "called_unmonitored": float((s["pred"] == n_sites).mean())}
    return rec


def summarize_drift(per_seed, tags):
    summ = {}
    for kind, keys in (("closed", ("closed_accuracy", "site_recall_at_tau")),
                       ("standard", ("site_recall_argmax", "closed_accuracy", "called_unmonitored"))):
        for t in tags:
            for k in keys:
                vals = [r[kind][t][k] for r in per_seed.values() if t in r[kind]]
                if vals:
                    summ.setdefault(kind, {}).setdefault(t, {})[k] = mean_std(vals)
    return summ


def main():
    from .model import DF
    from .data import load_npz
    from . import runlog
    from .standard import N_SITES
    ap = argparse.ArgumentParser(description="evaluate seeds on the time-drift files")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--time-dir", default="data/awf")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/drift.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    classes = np.unique(load_labels(a.npz))   # same order as load_npz (np.unique of the names)
    seen = row_hashes(load_npz(a.npz)[0])        # every trace of the training file (train, valid and test parts)
    data, removed, n_file = {}, {}, {}
    for t in AGES:
        x, y = load_time_file(Path(a.time_dir) / FILE.format(tag=t), classes)
        n_file[t] = len(y)
        x, y, removed[t] = drop_seen(x, y, seen)
        if len(y):
            data[t] = (x, y)
    print({t: (n_file[t], removed[t]) for t in AGES})
    result = {"ages_days": {t: AGES[t] for t in data}, "n_traces": {t: len(v[1]) for t, v in data.items()},
              "n_in_file_known_sites": n_file, "n_removed_seen_in_training_file": removed, "per_seed": {}}
    for s in a.seeds:
        d = Path(a.runs) / f"seed{s}"
        ow = json.loads((d / "openworld" / "results.json").read_text())
        tau = ow["tau_selected"]
        m = json.loads((d / "metrics.json").read_text())
        model = DF(n_classes=100).to(device)
        model.load_state_dict(torch.load(d / "df_awf100.pt", map_location=device, weights_only=True))
        sc = {t: {"threshold": runlog.threshold_scores(model, x, device)} for t, (x, y) in data.items()}
        for t, (x, y) in data.items():
            sc[t]["threshold"]["y"] = y
        sp = d / "standard" / "df_standard.pt"
        if sp.exists():
            sm = DF(n_classes=N_SITES + 1).to(device)
            sm.load_state_dict(torch.load(sp, map_location=device, weights_only=True))
            for t, (x, y) in data.items():
                sc[t]["standard"] = runlog.standard_scores(sm, x, device, N_SITES)
                sc[t]["standard"]["y"] = y
        flat = {f"{t}__{kind}": f for t, kinds in sc.items() for kind, f in kinds.items()}
        runlog.save_scores(d / "scores" / "drift.npz", flat, seed=s, ages_days={t: AGES[t] for t in data},
                           n_in_file_known_sites=n_file, n_removed_seen_in_training_file=removed,
                           weights_sha256=runlog.sha256_file(d / "df_awf100.pt"))
        result["per_seed"][str(s)] = seed_record(sc, tau, m["test_accuracy"], list(data))
    summ = summarize_drift(result["per_seed"], list(data))
    result["summary"] = summ
    Path(a.out).write_text(json.dumps(result, indent=2))
    for t in data:
        print(t, {k: round(v["mean"], 4) for k, v in summ["closed"][t].items()})


if __name__ == "__main__":
    main()
