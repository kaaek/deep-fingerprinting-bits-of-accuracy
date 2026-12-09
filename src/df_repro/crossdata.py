"""Cross-dataset test: the trained closed-world models on a different Tor crawl, with no retraining and no fitting.

File: the NetCLR "Drift90" crawl (Bahramali, Bozorgi, Houmansadr, CCS 2023), MIT licence, 7.4 MB:
https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/artifacts/datasets/drift/Drift90.npz
It holds `urls` (site names), `X_superior` / `y_superior` and `X_inferior` / `y_inferior`. X is int8 [n, 5000] with +1
outgoing, -1 incoming and 0 padding, the same layout as the AWF file. Each y indexes into `urls`.

Only the sites that are also among the 100 monitored AWF sites are kept (57 of 93), matched with `normalize_site`.
"Superior" and "inferior" are the two test sets of the crawl; I keep them apart. Per-trace scores are saved with
`runlog` so `regen.py` rebuilds every number offline. See docs/results.md for the caveats.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import DEFAULT_NPZ, fix_length, load_labels, normalize_site
from .drift import drift_row, mean_std

SETS = ("superior", "inferior")
DEFAULT_FILE = "data/drift/Drift90.npz"
URL = ("https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/"
       "artifacts/datasets/drift/Drift90.npz")


def load_drift90(path, class_names):
    """-> (data, info). data[set] = (X int8 [m, 5000], y int64 [m]) with y an index into `class_names`; only traces
    of sites that are in `class_names` are kept. info: the numbers needed to describe the test (counts, shared sites)."""
    index = {normalize_site(n): i for i, n in enumerate(class_names)}
    d = np.load(path, allow_pickle=False)
    urls = d["urls"]
    to_class = np.array([index.get(normalize_site(str(u)), -1) for u in urls], dtype=np.int64)
    data, n_file, used = {}, {}, set()
    for s in SETS:
        y_all = to_class[d[f"y_{s}"]]
        keep = y_all >= 0
        data[s] = (fix_length(d[f"X_{s}"][keep]), y_all[keep])
        n_file[s] = int(len(y_all))
        used |= set(np.unique(d[f"y_{s}"]).tolist())
    shared = sorted({int(c) for s in SETS for c in np.unique(data[s][1])})
    info = {"source": Path(path).name, "n_sites_drift90": len(used), "n_sites_shared": len(shared),
            "shared": shared, "shared_names": [str(class_names[c]) for c in shared],
            "n_in_file": n_file, "n_traces": {s: int(len(data[s][1])) for s in SETS}}
    return data, info


@torch.no_grad()
def shared_predictions(model, x, device, shared, batch_size=256):
    """Arg-max over the logits of the `shared` classes only (the others are ignored). -> AWF class index per trace."""
    from .runlog import to_input
    model.eval()
    idx = torch.as_tensor(shared, dtype=torch.long, device=device)
    out = []
    for i in range(0, len(x), batch_size):
        logits = model(to_input(torch.from_numpy(x[i:i + batch_size]), device))
        out.append(idx[logits[:, idx].argmax(1)].cpu().numpy())
    return np.concatenate(out)


def set_row(sc, tau, shared):
    """Numbers for one test set from saved scores (fields conf, pred, pred_shared, y)."""
    conf, pred, y = sc["conf"], sc["pred"], sc["y"]
    row = drift_row(conf, pred, y, tau)
    row["accuracy_shared_logits"] = float((sc["pred_shared"] == y).mean())
    row["pred_outside_drift90"] = float((~np.isin(pred, shared)).mean())
    row["mean_max_softmax"] = float(conf.astype(np.float64).mean())
    row["per_site"] = [{"n": int((y == c).sum()), "accuracy": float((pred[y == c] == c).mean())} for c in shared]
    return row


def seed_record(scores, tau, baseline, shared):
    """One seed: scores[set] -> field arrays. Used by the live command and by regen, so both give identical numbers."""
    return {"baseline_test_accuracy": baseline, "tau": tau, "sets": {s: set_row(scores[s], tau, shared) for s in scores}}


SCALARS = ("closed_accuracy", "accuracy_shared_logits", "pred_outside_drift90", "mean_max_softmax", "site_recall_at_tau")


def summarize(per_seed, sets=SETS):
    """Mean and std over seeds of every scalar, and of the accuracy of each shared site."""
    summ = {"sets": {}, "per_site": {}}
    for s in sets:
        recs = [r["sets"][s] for r in per_seed.values()]
        summ["sets"][s] = {k: mean_std([r[k] for r in recs]) for k in SCALARS}
        summ["per_site"][s] = [{"n": recs[0]["per_site"][j]["n"],
                                "accuracy": mean_std([r["per_site"][j]["accuracy"] for r in recs])}
                               for j in range(len(recs[0]["per_site"]))]
    return summ


def build_result(info, per_seed):
    """The whole results file (runs/crossdata.json) from the info dict and the per-seed records."""
    keys = ("source", "n_sites_drift90", "n_sites_shared", "shared_names", "n_in_file", "n_traces")
    return {**{k: info[k] for k in keys}, "per_seed": per_seed, "summary": summarize(per_seed)}


def main():
    from .model import DF
    from . import runlog
    ap = argparse.ArgumentParser(description="evaluate seeds on the Drift90 crawl (no retraining)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--drift90", default=DEFAULT_FILE)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/crossdata.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    classes = np.unique(load_labels(a.npz))          # same order as load_npz
    data, info = load_drift90(a.drift90, classes)
    print({k: info[k] for k in ("n_sites_drift90", "n_sites_shared", "n_in_file", "n_traces")})
    shared = info["shared"]
    per_seed = {}
    for s in a.seeds:
        d = Path(a.runs) / f"seed{s}"
        tau = json.loads((d / "openworld" / "results.json").read_text())["tau_selected"]
        base = json.loads((d / "metrics.json").read_text())["test_accuracy"]
        model = DF(n_classes=100).to(device)
        model.load_state_dict(torch.load(d / "df_awf100.pt", map_location=device, weights_only=True))
        sc = {}
        for name, (x, y) in data.items():
            sc[name] = runlog.threshold_scores(model, x, device)
            sc[name]["pred_shared"] = shared_predictions(model, x, device, shared)
            sc[name]["y"] = y
        runlog.save_scores(d / "scores" / "crossdata.npz", sc, seed=s, weights_sha256=runlog.sha256_file(d / "df_awf100.pt"),
                           drift90_sha256=runlog.sha256_file(a.drift90), drift90_url=URL, **info)
        per_seed[str(s)] = seed_record(sc, tau, base, shared)
    result = build_result(info, per_seed)
    Path(a.out).write_text(json.dumps(result, indent=2))
    for name in SETS:
        print(name, {k: round(v["mean"], 4) for k, v in result["summary"]["sets"][name].items()})


if __name__ == "__main__":
    main()
