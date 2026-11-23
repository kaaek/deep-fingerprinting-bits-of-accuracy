"""Time drift: test the trained closed-world models on traces collected days or weeks later.

Files (Rimmer et al., https://tor-wf-dl.distrinet-research.be/files/): tor_time_test{3d,10d,2w,4w,6w}_200w_100tr.npz,
each `data` int16 [20000, 5000] and `labels` (200 sites x 100 traces). Only the sites that are also among the
100 monitored sites of the training file are kept. The age is counted from the training crawl (see docs).
"""
import argparse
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


def drift_row(conf, pred, y, tau):
    """Accuracy of the closed-world answer, and the share answered with the right site at threshold tau."""
    return {"closed_accuracy": float((pred == y).mean()),
            "site_recall_at_tau": float(((conf >= tau) & (pred == y)).mean()), "n": int(len(y))}


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "values": v.tolist()}


def main():
    from .model import DF
    from .openworld import softmax_scores
    from .standard import N_SITES, probs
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
    data = {t: load_time_file(Path(a.time_dir) / FILE.format(tag=t), classes) for t in AGES}
    print({t: len(v[1]) for t, v in data.items()})
    result = {"ages_days": AGES, "n_traces": {t: len(v[1]) for t, v in data.items()}, "per_seed": {}}
    for s in a.seeds:
        d = Path(a.runs) / f"seed{s}"
        ow = json.loads((d / "openworld" / "results.json").read_text())
        tau = ow["tau_selected"]
        m = json.loads((d / "metrics.json").read_text())
        model = DF(n_classes=100).to(device)
        model.load_state_dict(torch.load(d / "df_awf100.pt", map_location=device, weights_only=True))
        rec = {"baseline_test_accuracy": m["test_accuracy"], "tau": tau, "closed": {}, "standard": {}}
        for t, (x, y) in data.items():
            conf, pred = softmax_scores(model, x, device)
            rec["closed"][t] = drift_row(conf, pred, y, tau)
        sp = d / "standard" / "df_standard.pt"
        if sp.exists():
            sm = DF(n_classes=N_SITES + 1).to(device)
            sm.load_state_dict(torch.load(sp, map_location=device, weights_only=True))
            for t, (x, y) in data.items():
                p = probs(sm, x, device)
                rec["standard"][t] = {"site_recall_argmax": float((p.argmax(1) == y).mean()),
                                      "closed_accuracy": float((p[:, :N_SITES].argmax(1) == y).mean()),
                                      "called_unmonitored": float((p.argmax(1) == N_SITES).mean())}
        result["per_seed"][str(s)] = rec
    summ = {}
    for kind, keys in (("closed", ("closed_accuracy", "site_recall_at_tau")),
                       ("standard", ("site_recall_argmax", "closed_accuracy", "called_unmonitored"))):
        for t in AGES:
            for k in keys:
                vals = [r[kind][t][k] for r in result["per_seed"].values() if t in r[kind]]
                if vals:
                    summ.setdefault(kind, {}).setdefault(t, {})[k] = mean_std(vals)
    result["summary"] = summ
    Path(a.out).write_text(json.dumps(result, indent=2))
    for t in AGES:
        print(t, {k: round(v["mean"], 4) for k, v in summ["closed"][t].items()})


if __name__ == "__main__":
    main()
