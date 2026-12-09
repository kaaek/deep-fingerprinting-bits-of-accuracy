"""SYNTHETIC saved scores with the real layout (runs/<root>/seedN/scores/*.npz + manifests + metrics.json).
Invented numbers, no model, no data: they only exercise the offline code (results, persite, leakstudy, figures, report)."""
import json

import numpy as np

from df_repro import runlog

N = 100


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def closed_set(y, sharp, rng, n_out=N):
    z = rng.normal(size=(len(y), n_out))
    z[np.arange(len(y)), y] += sharp
    return {"y": y.astype(np.int16), "logp": _log_softmax(z).astype(np.float32)}


def standard_set(y, sharp, rng, is_unm=False, scale=1.0):
    """Standard-model scores of traces with true output y (100 = unmonitored), computed in float64 like runlog.standard_scores."""
    z = rng.normal(size=(len(y), N + 1)) * scale
    z[np.arange(len(y)), y] += sharp
    lp = _log_softmax(z)
    k = z.argmax(1)
    top = z.max(1)
    others = z.copy()
    others[np.arange(len(y)), k] = -np.inf
    r = np.log(np.exp(others - top[:, None]).sum(1))
    p = np.exp(lp)
    return {"pred": k.astype(np.int16), "p_max": np.exp(lp.max(1)).astype(np.float32), "z": -r,
            "lp_sites": np.log(p[:, :N].sum(1)), "lp_unm": lp[:, N], "lp_true": lp[np.arange(len(y)), y], "y": y.astype(np.int16)}


def make_run_root(root, seeds=(0, 1), per_site=6, n_unm_valid=1500, n_unm_test=3000):
    """Write the score files of every seed under `root`. Returns the root."""
    for s in seeds:
        rng = np.random.default_rng(100 + s)
        run = root / f"seed{s}"
        y_site = np.repeat(np.arange(N), per_site)
        sets = {"closed": closed_set(y_site, 5.0, rng)}
        for a, sharp in (("10d", 4.0), ("2w", 3.4), ("4w", 2.8), ("6w", 2.2)):
            sets[a] = closed_set(np.repeat(np.arange(N), 4), sharp, rng)
        present = np.arange(57)
        for name, sharp in (("drift90_superior", 0.8), ("drift90_inferior", 0.5)):
            sets[name] = closed_set(np.repeat(present, 3), sharp, rng)
        runlog.save_scores(run / "scores" / "closed.npz", sets, seed=s, weights_sha256="synthetic")
        std = {"mon_valid": standard_set(y_site, 6.0, rng, False, 2.0), "mon_test": standard_set(y_site, 6.0, rng, False, 2.0),
               "unm_valid": standard_set(np.full(n_unm_valid, N), 2.0, rng, True, 2.0),
               "unm_test": standard_set(np.full(n_unm_test, N), 2.0, rng, True, 2.0)}
        for a, sharp in (("10d", 4.0), ("2w", 3.4), ("4w", 2.8), ("6w", 2.2)):
            std[f"drift_{a}"] = standard_set(np.repeat(np.arange(N), 4), sharp, rng)
        runlog.save_scores(run / "scores" / "standard.npz", std, seed=s, weights_sha256="synthetic",
                           n_train_monitored=N * 40, n_train_unmonitored=2000, best_epoch=3)
        acc = float((sets["closed"]["logp"].argmax(1) == sets["closed"]["y"]).mean())
        (run / "metrics.json").write_text(json.dumps({"seed": s, "test_accuracy": acc, "n_train": N * 40}))
    return root
