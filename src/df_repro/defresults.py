"""Numbers of the defended experiment, offline from the saved scores. No model, no GPU, no dataset.

    python -m df_repro.defresults --root runs/v2 --out runs/v2/defended/results/defended.json

Reads <root>/seed<s>/scores/closed.npz (and standard.npz) of the undefended run, and under <root>/defended/<defense>/seed<s>/ the
defense_stats.json, scores/closed.npz, metrics.json (and scores/standard_adaptive.npz, standard_naive.npz). Two attackers:
    adaptive   DF trained on defended traces (the attacker knows the defense)
    naive      the undefended model of the same seed, applied to defended test traces (the attacker does not know it)
For each (defense, attacker) it gives, with the code of the undefended study (`leakage.py`, `leakstudy.py`, `openworld.py`):
    closed world   accuracy, the bound chain (Fano, cross-entropy, plug-in, log2(M x accuracy), maximal leakage), the null value,
                   with the same stratified bootstrap
    open world     (only if the Standard-model scores exist) strict scoring at tau for a validation false positive rate of 1%,
                   precision under base rates, and the open-world leakage. The adaptive attacker picks tau on defended validation
                   traces. The naive attacker picks tau on UNDEFENDED validation traces (it does not know about the defense), so its
                   false positive rate on defended traces can be far from 1%.
    overhead       bandwidth overhead and latency proxy of the defense (`defense_stats.json`), mean and std over seeds
The undefended reference is the same code on the undefended scores of the same seeds.
"""
import argparse
import json
from pathlib import Path

from . import leakage as lk
from . import leakstudy
from . import openworld as ow
from . import runlog
from .defenses import LABEL, NAMES, PAPER_ACCURACY

OPEN_RATES = ("strict_tpr", "detection", "misidentified", "fpr")


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _stat(v):
    return leakstudy._stat(v)


def closed_condition(sets_by_seed, seeds, n_boot, n_perm):
    """Closed-world leakage summary (leakstudy.summarize_setting layout) of one condition. sets_by_seed: {seed: {"y", "logp"}}."""
    return leakstudy.closed_settings({s: {"closed": sets_by_seed[s]} for s in seeds}, seeds, n_boot, n_perm)["closed"]


def open_seed(sc, info, t, seed, n_boot):
    """Open-world result of one seed at threshold t: leakage (leakage.evaluate_open) and strict rates and precision (openworld)."""
    r = lk.evaluate_open(sc["mon_test"], sc["unm_test"], t, info["n_train_monitored"], info["n_train_unmonitored"],
                         ratios=leakstudy.OPEN_RATIOS, n_boot=n_boot, seed=seed)
    r["tau"] = ow.tau_of(t)
    rt = ow.rates(sc["mon_test"], sc["unm_test"], t)
    return r, {k: rt[k] for k in OPEN_RATES}, ow.precision_table(rt)


def open_condition(per_seed):
    """per_seed: {seed: (leak result, rates, precision table)} -> {"leakage": summarize_open, "rates": {k: stat}, "precision": {...}}."""
    recs = list(per_seed.values())
    return {"leakage": leakstudy.summarize_open({s: v[0] for s, v in per_seed.items()}),
            "rates": {k: _stat([v[1][k] for v in recs]) for k in OPEN_RATES},
            "precision": {kind: {q: _stat([v[2][kind][q] for v in recs]) for q in recs[0][2][kind]} for kind in ("strict", "detection")}}


def overhead(stats_by_seed):
    keys = ("bandwidth_overhead", "bandwidth_overhead_after_cut", "latency_proxy", "share_cut_at_5000", "mean_real_cells", "mean_defended_cells")
    return {k: _stat([e["stats"][k] for e in stats_by_seed.values()]) for k in keys}


def derive(root, defenses=NAMES, seeds=(0, 1, 2), open_world=False, n_boot=1000, n_perm=20, open_boot=leakstudy.OPEN_BOOT):
    """The results dict of the defended experiment. `open_world` asks for the Standard-model part (its files must exist)."""
    root = Path(root)
    und = {s: runlog.load_scores(root / f"seed{s}" / "scores" / "closed.npz")["closed"] for s in seeds}
    res = {"seeds": list(seeds), "defenses": list(defenses), "labels": {d: LABEL[d] for d in defenses},
           "paper_accuracy": {d: PAPER_ACCURACY[d] for d in defenses}, "n_boot": n_boot, "open_world": bool(open_world),
           "undefended": {"closed": closed_condition(und, seeds, n_boot, n_perm), "open": None}, "by_defense": {}}
    std_u, t_u = {}, {}
    if open_world:
        for s in seeds:
            p = root / f"seed{s}" / "scores" / "standard.npz"
            std_u[s] = (runlog.load_scores(p), _read(p.with_suffix(".json")))
            t_u[s] = ow.pick_threshold(std_u[s][0]["unm_valid"]["pred"], std_u[s][0]["unm_valid"]["z"])
        res["undefended"]["open"] = open_condition({str(s): open_seed(*std_u[s], t_u[s], s, open_boot) for s in seeds})
    for d in defenses:
        base = root / "defended" / d
        stats = {s: _read(base / f"seed{s}" / "defense_stats.json") for s in seeds}
        zs = {s: runlog.load_scores(base / f"seed{s}" / "scores" / "closed.npz") for s in seeds}
        e = {"label": LABEL[d], "is_approximation": d == "wtfpad", "overhead": overhead(stats),
             "closed": {att: closed_condition({s: zs[s][att] for s in seeds}, seeds, n_boot, n_perm) for att in ("adaptive", "naive")},
             "adaptive_test_accuracy_in_metrics_json": {str(s): _read(base / f"seed{s}" / "metrics.json")["test_accuracy"] for s in seeds},
             "open": None}
        if open_world:
            e["open"] = {}
            for att in ("adaptive", "naive"):
                per = {}
                for s in seeds:
                    p = base / f"seed{s}" / "scores" / f"standard_{att}.npz"
                    sc, info = runlog.load_scores(p), _read(p.with_suffix(".json"))
                    t = ow.pick_threshold(sc["unm_valid"]["pred"], sc["unm_valid"]["z"]) if att == "adaptive" else t_u[s]
                    per[str(s)] = open_seed(sc, info, t, s, open_boot)
                e["open"][att] = open_condition(per)
        res["by_defense"][d] = e
    return res


def verify(res):
    """Exact checks: the adaptive accuracy from the scores equals the test accuracy of metrics.json, and the orders that always hold."""
    bad = []
    for d, e in res["by_defense"].items():
        for s in res["seeds"]:
            a = e["closed"]["adaptive"]["per_seed"][str(s)]["accuracy_all_outputs"]
            m = e["adaptive_test_accuracy_in_metrics_json"][str(s)]
            if abs(a - m) > 1e-6:
                bad.append(f"{d} seed {s}: adaptive accuracy {a!r} from the scores vs metrics.json {m!r}")
        for att, c in e["closed"].items():
            bad += [f"{d} {att}: exact ordering {k} fails" for k, ok in c["orders_hold_in_all_seeds"].items() if not ok]
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="numbers of the defended experiment from the saved scores")
    ap.add_argument("--root", default="runs/v2")
    ap.add_argument("--defenses", nargs="+", choices=NAMES, default=list(NAMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--open-world", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = derive(a.root, a.defenses, a.seeds, a.open_world, n_boot=a.n_boot)
    out = Path(a.out or Path(a.root) / "defended" / "results" / "defended.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=True))
    bad = verify(res)
    print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "defended checks pass")
    print("wrote", out)


if __name__ == "__main__":
    main()
