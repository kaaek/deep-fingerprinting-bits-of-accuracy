"""Apply the leakage engine to the saved scores: the closed-world model in six test settings, and the Standard model in the open world.

    python -m df_repro.leakstudy --runs runs/v2 --out runs/v2/results/leakage.json

Reads runs/seedN/scores/closed.npz and standard.npz (made by `score.py`). No model, no dataset.

Closed world (the 100-output model, X uniform over the sites that occur in the test set):
    closed, 10d, 2w, 4w, 6w   the closed-world test split and the four time-drift ages (100 sites each)
    drift90_superior, drift90_inferior   the Drift90 traces. Only the sites present in the set can occur, so M is the number of
                              shared sites (`leakage.prepare` restricts the columns to them and renormalises).
Open world (the Standard model with the paper's decision rule at the tau chosen on the validation traces): X is the 100 sites
plus "unmonitored", and so is the answer. Maximal leakage needs only the support of the prior. The mutual-information bounds are
shown at base rates 1:1 and 100:1 with a prior that is uniform among the monitored sites (`leakage.open_prior`). These numbers are
not comparable with the closed-world ones: the answer set has 101 values and the prior is not uniform.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import leakage as lk
from . import openworld as ow

AGE_DAYS = {"10d": 10, "2w": 14, "4w": 28, "6w": 42}
LABEL = {"closed": "Closed world, same crawl", "10d": "Drift, 10 days", "2w": "Drift, 2 weeks", "4w": "Drift, 4 weeks",
         "6w": "Drift, 6 weeks", "drift90_superior": "Drift90 superior", "drift90_inferior": "Drift90 inferior"}
SHORT = {"closed": "Same crawl", "10d": "10 days", "2w": "2 weeks", "4w": "4 weeks", "6w": "6 weeks",
         "drift90_superior": "Drift90 superior", "drift90_inferior": "Drift90 inferior"}
ORDER = ("closed", "10d", "2w", "4w", "6w", "drift90_superior", "drift90_inferior")
BITS = ("leakage_cm", "leakage_acc", "mi_fano", "mi_ce", "mi_plugin")
OPEN_RATIOS = (1, 100)           # base rates (unmonitored : monitored visits) at which the mutual-information bounds are shown
OPEN_BOOT = 200
# base rates of the leakage-against-base-rate curve (fig16): ten per decade from 1:1 to 1000:1, so 1, 10, 100 and 1000 are on it
CURVE_RATIOS = tuple(int(10 ** (k / 10)) if k % 10 == 0 else round(10 ** (k / 10), 4) for k in range(31))


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _stat(values):
    """{mean, std (sample, over seeds), values}; the same layout as drift.mean_std, kept here so the report needs no torch."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "values": v.tolist()}


def _mean_ci(cis):
    return [float(np.mean([c[0] for c in cis])), float(np.mean([c[1] for c in cis]))]


# ---------------------------------------------------------------- closed world
def summarize_setting(per_seed):
    """Mean and std over seeds of every statistic; the interval limits and the null are averaged over seeds too."""
    recs = list(per_seed.values())
    M = {r["M"] for r in recs}
    if len(M) != 1:
        raise ValueError(f"M differs between seeds: {M}")
    out = {"M": recs[0]["M"], "log2M": recs[0]["log2M"], "n": recs[0]["n"], "n_per_site": recs[0]["n_per_site"],
           "point": {k: _stat([r["point"][k] for r in recs]) for k in lk.SCALARS},
           "ci": {k: _mean_ci([r["ci"][k] for r in recs]) for k in lk.SCALARS},
           "null": {k: float(np.mean([r["null"][k] for r in recs])) for k in recs[0]["null"]},
           "accuracy_all_outputs": _stat([r["accuracy_all_outputs"] for r in recs]),
           "topk": np.mean([r["topk"] for r in recs], axis=0).tolist(),
           "blind_guessing_entropy": (recs[0]["M"] + 1) / 2,
           "orders_hold_in_all_seeds": {k: all(r["checks"][k] for r in recs) for k in recs[0]["checks"]}}
    out["fraction_of_log2M"] = {k: _stat([r["point"][k] / r["log2M"] for r in recs]) for k in BITS}
    return out


def closed_settings(z_by_seed, seeds, n_boot, n_perm):
    """{setting: summary} for the closed-world model, from closed.npz of every seed."""
    out = {}
    for setting in ORDER:
        if not all(setting in z for z in z_by_seed.values()):
            continue
        per_seed = {}
        for s in seeds:
            y, lp = z_by_seed[s][setting]["y"].astype(np.int64), z_by_seed[s][setting]["logp"].astype(np.float64)
            r = lk.evaluate(y, lp, n_boot=n_boot, n_perm=n_perm, seed=s, sites=False)
            r["accuracy_all_outputs"] = float((lp.argmax(1) == y).mean())
            per_seed[str(s)] = r
        entry = summarize_setting(per_seed)
        entry["per_seed"] = {k: {a: b for a, b in v.items() if a not in ("per_site", "classes", "topk")} for k, v in per_seed.items()}
        out[setting] = entry
    return out


# ---------------------------------------------------------------- open world
def open_world_seed(sc, info, ratios=OPEN_RATIOS, n_boot=OPEN_BOOT, seed=0):
    """Open-world leakage of one seed. sc: the splits of standard.npz; info: its manifest (n_train_monitored, n_train_unmonitored)."""
    t = ow.pick_threshold(sc["unm_valid"]["pred"], sc["unm_valid"]["z"])
    r = lk.evaluate_open(sc["mon_test"], sc["unm_test"], t, info["n_train_monitored"], info["n_train_unmonitored"],
                         ratios=ratios, n_boot=n_boot, seed=seed)
    r["tau"] = ow.tau_of(t)
    return r


def summarize_open(per_seed, ratios=OPEN_RATIOS):
    recs = list(per_seed.values())
    out = {"K": recs[0]["K"], "log2K": recs[0]["log2K"], "ratios": list(ratios), "tau": _stat([r["tau"] for r in recs]),
           "n_monitored": recs[0]["n_monitored"], "n_unmonitored": recs[0]["n_unmonitored"],
           "max_leakage": {"point": _stat([r["max_leakage"]["point"] for r in recs]),
                           "ci": _mean_ci([r["max_leakage"]["ci"] for r in recs]),
                           "null": float(np.mean([r["max_leakage"]["null"] for r in recs]))},
           "by_ratio": {}, "orders_hold_in_all_seeds": {}}
    for q in map(str, ratios):
        e = {"entropy": recs[0]["by_ratio"][q]["entropy"], "accuracy": _stat([r["by_ratio"][q]["accuracy"] for r in recs])}
        for k in ("mi_fano", "mi_ce", "mi_plugin"):
            e[k] = {"point": _stat([r["by_ratio"][q][k]["point"] for r in recs]),
                    "ci": _mean_ci([r["by_ratio"][q][k]["ci"] for r in recs])}
        out["by_ratio"][q] = e
        out["orders_hold_in_all_seeds"][q] = {k: all(r["checks"][q][k] for r in recs) for k in recs[0]["checks"][q]}
    out["per_seed"] = per_seed
    return out


# ---------------------------------------------------------------- the whole study
def analyze(runs, seeds, names=None, n_boot=1000, n_perm=20, open_boot=OPEN_BOOT):
    from . import runlog
    runs = Path(runs)
    z = {s: runlog.load_scores(runs / f"seed{s}" / "scores" / "closed.npz") for s in seeds}
    res = {"seeds": list(seeds), "n_boot": n_boot, "n_perm": n_perm, "open_n_boot": open_boot,
           "settings": closed_settings(z, seeds, n_boot, n_perm), "open_world": None, "open_curve": None}
    if all((runs / f"seed{s}" / "scores" / "standard.npz").exists() for s in seeds):
        per_seed = {}
        for s in seeds:
            p = runs / f"seed{s}" / "scores" / "standard.npz"
            per_seed[str(s)] = open_world_seed(runlog.load_scores(p), _read(p.with_suffix(".json")), n_boot=open_boot, seed=s)
        res["open_world"] = summarize_open(per_seed)
        # the same bounds on a dense grid of base rates (same code, same saved scores), for the curve of fig16
        curve = {str(s): open_world_seed(runlog.load_scores(runs / f"seed{s}" / "scores" / "standard.npz"),
                                         _read(runs / f"seed{s}" / "scores" / "standard.json"), ratios=CURVE_RATIOS, n_boot=open_boot, seed=s)
                 for s in seeds}
        res["open_curve"] = summarize_open(curve, CURVE_RATIOS)
    return res


def verify(res, runs):
    """Compare accuracies with metrics.json and look at the exact orderings. -> list of mismatches (empty if equal)."""
    runs, bad = Path(runs), []
    for key, e in res["settings"].items():
        for s in res["seeds"]:
            m = _read(runs / f"seed{s}" / "metrics.json")
            if key == "closed" and m and abs(e["per_seed"][str(s)]["accuracy_all_outputs"] - m["test_accuracy"]) > 1e-12:
                bad.append(f"seed {s} closed accuracy {e['per_seed'][str(s)]['accuracy_all_outputs']!r} vs metrics.json {m['test_accuracy']!r}")
        for name, ok in e["orders_hold_in_all_seeds"].items():
            if not ok:
                bad.append(f"{key}: exact ordering {name} fails")
    ow_ = res.get("open_world")
    if ow_:
        for q, checks in ow_["orders_hold_in_all_seeds"].items():
            bad += [f"open world {q}:1: ordering {n} fails" for n, ok in checks.items() if not ok]
    return bad


def main():
    ap = argparse.ArgumentParser(description="leakage metrics from the saved scores")
    ap.add_argument("--runs", default="runs/v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/v2/results/leakage.json")
    a = ap.parse_args()
    res = analyze(a.runs, a.seeds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    bad = verify(res, a.runs)
    print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "leakage checks pass")
    for k, e in res["settings"].items():
        print(f"{k:18s} M={e['M']:3d} max leakage {e['point']['leakage_cm']['mean']:.2f} of {e['log2M']:.2f} bits")
    if res["open_world"]:
        o = res["open_world"]
        print(f"open world: max leakage {o['max_leakage']['point']['mean']:.2f} of {o['log2K']:.2f} bits")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
