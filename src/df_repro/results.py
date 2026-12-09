"""Derive every number from the saved scores, offline: no model, no weights, no GPU, no dataset.

    python -m df_repro.results --runs runs/v2 --out runs/v2/results/summary.json

Reads runs/seedN/scores/closed.npz and standard.npz (made by `score.py`), plus metrics.json of each seed. Writes one JSON with
  closed      closed-world accuracy of the test split of each seed
  openworld   the Standard model with the paper's decision rule (openworld.py): tau chosen on the validation traces, the
              rates on the test traces at that tau and at tau = 0 (the plain arg-max), precision at each base rate, the ROC and
              tau-tuning curves, and the float32 check
  drift       the closed-world accuracy by age, and the Standard model at the fixed tau (right site, wrong site, called
              unmonitored) by age
  crossdata   the closed-world accuracy on the two Drift90 sets (100-class accuracy)
Each stat is given per seed and as mean and sample standard deviation over the seeds (3 seeds, so the standard deviation is rough).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import openworld as ow
from . import runlog
from .crossdata import SETS as DRIFT90_SETS
from .drift import AGES, DRIFT_AGES, mean_std

OP_KEYS = ("tau", "one_minus_tau", "strict_tpr", "detection", "misidentified", "called_unmonitored", "fpr", "rejected")
SHARE_KEYS = ("right", "wrong", "called_unmonitored")


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def closed_seed(sc, metrics=None):
    """Closed-world accuracy of the test split from the saved log-softmax."""
    s = sc["closed"]
    acc = float((s["logp"].argmax(1) == s["y"]).mean())
    return {"accuracy": acc, "n_test": int(len(s["y"])), "accuracy_in_metrics_json": None if metrics is None else metrics["test_accuracy"]}


def drift_seed(closed_sc, std_sc, t):
    """Per age: closed-world accuracy and the Standard model's shares at the fixed threshold t. Age "same" is the same-crawl
    monitored test split (age 0)."""
    out = {"closed": {}, "standard": {}}
    c = closed_sc["closed"]
    out["closed"]["same"] = {"accuracy": float((c["logp"].argmax(1) == c["y"]).mean()), "n": int(len(c["y"]))}
    m = std_sc["mon_test"]
    out["standard"]["same"] = ow.shares(m["pred"], m["z"], m["y"], t)
    for a in DRIFT_AGES:
        if a in closed_sc:
            d = closed_sc[a]
            out["closed"][a] = {"accuracy": float((d["logp"].argmax(1) == d["y"]).mean()), "n": int(len(d["y"]))}
        if f"drift_{a}" in std_sc:
            d = std_sc[f"drift_{a}"]
            out["standard"][a] = ow.shares(d["pred"], d["z"], d["y"], t)
    return out


def crossdata_seed(closed_sc):
    out = {}
    for s in DRIFT90_SETS:
        d = closed_sc.get(f"drift90_{s}")
        if d is not None:
            out[s] = {"accuracy": float((d["logp"].argmax(1) == d["y"]).mean()), "n": int(len(d["y"])),
                      "n_sites_present": int(len(np.unique(d["y"])))}
    return out


def seed_results(run_dir):
    """Everything for one seed from its saved scores. -> dict."""
    run = Path(run_dir)
    closed_sc = runlog.load_scores(run / "scores" / "closed.npz")
    std_path = run / "scores" / "standard.npz"
    std_sc, info = runlog.load_scores(std_path), _read(std_path.with_suffix(".json"))
    open_ = ow.seed_result(std_sc)
    t = open_["t"] if open_["t"] is not None else ow.NEG       # None means tau = 0 (t = -inf)
    return {"closed": closed_seed(closed_sc, _read(run / "metrics.json")), "openworld": open_,
            "drift": drift_seed(closed_sc, std_sc, t), "crossdata": crossdata_seed(closed_sc),
            "n_train": {"monitored": info.get("n_train_monitored"), "unmonitored": info.get("n_train_unmonitored")},
            "standard_best_epoch": info.get("best_epoch")}


def _ms(values):
    return mean_std(values)


def summarize(per_seed):
    """Mean and std over seeds. per_seed: {seed: seed_results}."""
    seeds = list(per_seed)
    recs = [per_seed[s] for s in seeds]
    out = {"closed": {"accuracy": _ms([r["closed"]["accuracy"] for r in recs])}, "openworld": {}, "drift": {"closed": {}, "standard": {}},
           "crossdata": {}}
    for name in ("operating_point", "argmax"):
        rows = [r["openworld"][name] for r in recs]
        e = {k: _ms([x[k] for x in rows]) for k in OP_KEYS}
        e["counts"] = {k: _ms([x["counts"][k] for x in rows]) for k in rows[0]["counts"]}
        e["precision"] = {kind: {q: _ms([x["precision"][kind][q] for x in rows]) for q in rows[0]["precision"][kind]}
                          for kind in ("strict", "detection")}
        out["openworld"][name] = e
    out["openworld"]["valid_at_operating_point"] = {k: _ms([r["openworld"]["valid"][k] for r in recs]) for k in ("strict_tpr", "detection", "fpr")}
    out["openworld"]["float32_check"] = {
        "changes_results_in_any_seed": any(r["openworld"]["float32_check"]["changes_results"] for r in recs),
        "answers_changed": [sum(v for k, v in r["openworld"]["float32_check"].items() if k.startswith("answers_changed")) for r in recs],
        "p_max_equals_1_unmonitored_test": _ms([r["openworld"]["float32_check"]["p_max_equals_1_unmonitored_test"] for r in recs]),
        "tau_float32": [r["openworld"]["float32_check"]["tau_float32"] for r in recs],
        "tau_float64": [r["openworld"]["float32_check"]["tau_float64"] for r in recs]}
    for kind, keys in (("closed", ("accuracy",)), ("standard", SHARE_KEYS)):
        ages = [a for a in ("same",) + DRIFT_AGES if all(a in r["drift"][kind] for r in recs)]
        for a in ages:
            out["drift"][kind][a] = {k: _ms([r["drift"][kind][a][k] for r in recs]) for k in keys}
    for s in DRIFT90_SETS:
        if all(s in r["crossdata"] for r in recs):
            out["crossdata"][s] = {"accuracy": _ms([r["crossdata"][s]["accuracy"] for r in recs]),
                                   "n": recs[0]["crossdata"][s]["n"], "n_sites_present": recs[0]["crossdata"][s]["n_sites_present"]}
    return out


def derive(runs, seeds):
    """The full results dict for the seeds under `runs`."""
    runs = Path(runs)
    per_seed = {str(s): seed_results(runs / f"seed{s}") for s in seeds}
    return {"seeds": list(seeds), "target_fpr": ow.TARGET_FPR, "ratios": list(ow.RATIOS), "ages_days": {a: AGES[a] for a in DRIFT_AGES},
            "per_seed": per_seed, "summary": summarize(per_seed)}


def main():
    ap = argparse.ArgumentParser(description="derive the results from the saved scores")
    ap.add_argument("--runs", default="runs/v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/v2/results/summary.json")
    a = ap.parse_args()
    res = derive(a.runs, a.seeds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, allow_nan=True))
    print(ow.table_markdown({s: r["openworld"] for s, r in res["per_seed"].items()}))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
