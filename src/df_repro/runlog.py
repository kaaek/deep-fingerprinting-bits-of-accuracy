"""Run logs: everything a stage computes is saved so tables, figures and the report can be rebuilt offline.

Layout of one run root (runs/v2/ for example, all gitignored), one folder per seed:

    seedN/df_awf100.pt, metrics.json, train_history.json     closed-world training (train.py, unchanged)
    seedN/standard/df_standard.pt, train_history.json        Standard model training (standard.py)
    seedN/scores/closed.npz   (+ .json)   closed-world model: full log-softmax on the closed-world test split, the
                                          drift ages and the Drift90 sets (splits closed, 10d, 2w, 4w, 6w, drift90_superior,
                                          drift90_inferior; fields y, logp)
    seedN/scores/standard.npz (+ .json)   Standard model: monitored and unmonitored validation and test traces
                                          (splits mon_valid, mon_test, unm_valid, unm_test) and the drift ages (drift_<age>)
    results/*.json, figures/*.png|pdf     derived offline from the scores by regen.py (never read a weight file)

The .npz keys are `<split>__<field>`. Fields:
  * closed model: `y`, `logp` = full log-softmax over the 100 sites (float32, natural log).
  * Standard model: `pred` = arg-max over the 101 outputs (100 = unmonitored), `p_max` = its softmax probability as
    float32, `z` = log(p_max / (1 - p_max)) computed in float64 from the logits. The decision rule compares `z` with
    logit(tau), because a float32 p_max cannot tell apart values that are closer to 1 than 6e-8 (see docs/open-world.md).
    `lp_sites` = log of the summed probability of the 100 sites, `lp_unm` = log probability of "unmonitored",
    `lp_true` = log probability of the true output. These three give the cross-entropy bound of the open-world leakage
    at any prior without storing the 101-column matrix.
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

STANDARD_FIELDS = ("pred", "p_max", "z", "lp_sites", "lp_unm")
DTYPES = {"p_max": np.float32, "z": np.float64, "logp": np.float32, "lp_sites": np.float64, "lp_unm": np.float64,
          "lp_true": np.float64, "pred": np.int16, "y": np.int16, "pool_index": np.int32}


@torch.no_grad()
def standard_scores(model, x, device, y=None, batch_size=256):
    """One forward pass of the Standard model (n_sites + 1 outputs) -> dict of arrays (see the module doc).
    Everything is computed in float64 from the logits, except `p_max` (the float32 softmax maximum, kept only to measure what
    float32 would change). With the true labels `y` it also returns `lp_true`, the log-probability of the true output."""
    model.eval()
    out = {k: [] for k in STANDARD_FIELDS + (("lp_true",) if y is not None else ())}
    for i in range(0, len(x), batch_size):
        logits = model(to_input(torch.from_numpy(x[i:i + batch_size]), device))
        lg = logits.double()
        n_out = lg.shape[1]
        top, k = lg.max(1)
        others = lg.scatter(1, k[:, None], float("-inf"))   # drop the top output, keep the rest
        r = torch.logsumexp(others, 1) - top                # log R, R = sum_{j != k} e^{l_j - l_top}; exact in float64
        lp = torch.log_softmax(lg, 1)
        out["pred"].append(k.cpu().numpy())
        out["p_max"].append(logits.softmax(1).max(1).values.cpu().numpy())
        out["z"].append((-r).cpu().numpy())
        out["lp_sites"].append(torch.logsumexp(lp[:, :n_out - 1], 1).cpu().numpy())
        out["lp_unm"].append(lp[:, n_out - 1].cpu().numpy())
        if y is not None:
            yb = torch.from_numpy(np.asarray(y[i:i + batch_size], dtype=np.int64)).to(device)
            out["lp_true"].append(lp.gather(1, yb[:, None])[:, 0].cpu().numpy())
    return _cast({k: np.concatenate(v) for k, v in out.items()})


@torch.no_grad()
def logp_scores(model, x, device, batch_size=256):
    """Full log-softmax of a model on traces -> float32 [n, outputs] (natural log). The leakage metrics, the guessing curve and
    the per-site analysis use the whole posterior, not only the top-1 guess."""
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
