"""Run logs: everything a stage computes is saved so tables, figures and the report can be rebuilt offline.

Layout of one run directory (runs/seedN/, all gitignored):

    metrics.json, df_awf100.pt          closed-world training (train.py)
    train_history.json                  per-epoch loss, accuracies, learning rate, epoch time
    openworld/results.json              threshold method: tau grid rows with counts (openworld.py)
    standard/results.json, df_standard.pt, train_history.json
    scores/threshold.npz (+ .json)      per-trace outputs of the closed-world model, per split
    scores/standard.npz  (+ .json)      per-trace outputs of the Standard model, per split
    scores/drift.npz     (+ .json)      both models on every time-drift file
    scores/crossdata.npz (+ .json)      closed-world model on the Drift90 crawl (superior, inferior)
    scores/leakage.npz   (+ .json)      full log-softmax for the leakage metrics (leakscores.py): closed-world test, drift ages,
                                        Drift90 sets; fields <model>_logp (model = threshold or standard) and y
    regen/                              output of `python -m df_repro.regen` (never overwrites the above)

The .npz keys are `<split>__<field>`. Splits: mon_valid, mon_test, unm_valid, unm_test (drift: <age>__<model>__<field>).
Scores are stored so that every threshold metric can be recomputed *exactly*:
  * `conf` is the live float32 max-softmax the threshold is compared with; `lse_gap` = log(sum of the other 99 softmax
    terms / top term) in float64 is stored as float32 and carries the resolution lost to rounding near 1.
  * Standard model: `site_score` is the live float32 sum of the 100 site probabilities, `p_unm` the unmonitored class
    probability, `logit_gap` = logit(unmonitored) - logsumexp(site logits).
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch



def to_input(xb, device):
    """int8 [b, 5000] -> float [b, 1, 5000] (same as train.to_input; copied to avoid a circular import)."""
    return xb.to(device).float().unsqueeze(1)

THRESHOLD_FIELDS = ("conf", "pred", "margin", "lse_gap")
STANDARD_FIELDS = ("pred", "site_pred", "p_unm", "site_score", "p_max", "logit_gap")
DTYPES = {"conf": np.float32, "margin": np.float32, "lse_gap": np.float32, "p_unm": np.float32,
          "site_score": np.float32, "p_max": np.float32, "logit_gap": np.float32,
          "pred": np.int16, "pred_shared": np.int16, "site_pred": np.int16, "y": np.int16, "pool_index": np.int32}


@torch.no_grad()
def threshold_scores(model, x, device, batch_size=256):
    """One forward pass of the closed-world model -> dict of arrays (see module doc).
    `conf`/`pred` are computed exactly as `openworld.softmax_scores` does."""
    model.eval()
    out = {k: [] for k in THRESHOLD_FIELDS}
    for i in range(0, len(x), batch_size):
        logits = model(to_input(torch.from_numpy(x[i:i + batch_size]), device))
        c, k = logits.softmax(1).max(1)
        top2 = logits.topk(2, dim=1).values.double()
        lg = logits.double()
        rest = torch.logsumexp(lg, 1) - top2[:, 0]                 # log(1 + sum_{j!=top} e^{l_j - l_top})
        out["conf"].append(c.cpu().numpy())
        out["pred"].append(k.cpu().numpy())
        out["margin"].append((top2[:, 0] - top2[:, 1]).float().cpu().numpy())
        out["lse_gap"].append(torch.log(torch.expm1(rest).clamp_min(1e-300)).float().cpu().numpy())
    return _cast({k: np.concatenate(v) for k, v in out.items()})


@torch.no_grad()
def standard_scores(model, x, device, n_sites=100, batch_size=256):
    """One forward pass of the Standard model (n_sites + 1 outputs) -> dict of arrays (see module doc)."""
    model.eval()
    out = {k: [] for k in STANDARD_FIELDS}
    for i in range(0, len(x), batch_size):
        logits = model(to_input(torch.from_numpy(x[i:i + batch_size]), device))
        p = logits.softmax(1).cpu().numpy()
        lg = logits.double()
        out["pred"].append(p.argmax(1))
        out["site_pred"].append(p[:, :n_sites].argmax(1))
        out["p_unm"].append(p[:, n_sites])
        out["site_score"].append(p[:, :n_sites].sum(1))
        out["p_max"].append(p.max(1))
        out["logit_gap"].append((lg[:, n_sites] - torch.logsumexp(lg[:, :n_sites], 1)).float().cpu().numpy())
    return _cast({k: np.concatenate(v) for k, v in out.items()})


@torch.no_grad()
def logp_scores(model, x, device, batch_size=256):
    """Full log-softmax of a model on traces -> float32 [n, outputs] (natural log). Needed by the leakage metrics, which use
    the whole posterior (top-k, rank, cross-entropy) and not only the top-1 guess saved by `threshold_scores`."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        logits = model(to_input(torch.from_numpy(x[i:i + batch_size]), device))
        out.append(torch.log_softmax(logits.double(), 1).float().cpu().numpy())
    return np.concatenate(out)


def _cast(d):
    return {k: np.ascontiguousarray(v, dtype=DTYPES[k]) for k, v in d.items()}


def flatten(splits: dict) -> dict:
    """{split: {field: array}} -> {"split__field": array} with the storage dtypes."""
    return {f"{s}__{k}": np.ascontiguousarray(v, dtype=DTYPES.get(k, v.dtype))
            for s, fields in splits.items() for k, v in fields.items()}


def unflatten(arrays) -> dict:
    out = {}
    for key in arrays:
        s, k = key.rsplit("__", 1)
        out.setdefault(s, {})[k] = np.asarray(arrays[key])
    return out


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_info() -> dict:
    here = Path(__file__).resolve().parent
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", str(here)))}
    except Exception:
        return {"commit": None, "dirty": None}


def save_scores(path, splits: dict, **info) -> dict:
    """Write `path` (.npz, compressed) and `path`.json (manifest: shapes, dtypes, seed, git commit, weights checksum,
    date, command line, plus `info`). Returns the manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = flatten(splits)
    np.savez_compressed(path, **arrays)
    manifest = {"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
                "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command": " ".join(sys.argv), "git": git_info(),
                "torch": torch.__version__, "numpy": np.__version__, **info}
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_scores(path) -> dict:
    with np.load(path) as z:
        return unflatten({k: z[k] for k in z.files})


def write_history(path, history, **meta):
    """Per-epoch history (list of dicts) + metadata as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({**meta, "history": history}, indent=2))
