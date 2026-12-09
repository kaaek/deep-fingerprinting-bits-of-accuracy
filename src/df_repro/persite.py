"""Per-site error analysis, computed offline from the saved per-trace scores (no GPU, no model, no dataset).

    python -m df_repro.persite --runs runs --out runs/persite.json              # seeds 0 1 2
    python -m df_repro.persite --runs runs --npz data/awf/tor_100w_2500tr.npz   # also put site names in the output

The question is whether the DF decoder is about equally accurate on all 100 monitored sites, or whether a few sites
carry most of the errors. Three views, each read from runs/seedN/scores/*.npz:

  closed   threshold.npz, mon_test, no threshold: recall, precision and F1 per site, the confusion matrix, the most
           confused site pairs, and the share of all errors that comes from the worst 5 and worst 10 sites.
  open     threshold.npz at the selected tau: which sites are missed (a monitored trace is rejected) and which sites
           receive the false alarms (an unmonitored trace is accepted and called site s).
  drift    drift.npz: per-site recall at each age of the test traces, and which sites fall first.

"Worst" sites are the ones with the most errors in that seed. Because errors are rare, even a perfectly even decoder
puts more than 5% of them in its worst 5 sites by chance, so every share is printed next to that even-spread baseline
(a Monte Carlo draw with a fixed seed). Seed stability is measured with the overlap of the worst-10 sets and with the
Spearman correlation of the per-site error counts between each pair of seeds.
"""
import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

from . import openworld as ow
from . import runlog
from .drift import AGES

N_SITES = 100
WEAK = 0.90            # a site "falls" when its recall at an age is below this
PRECISION_RATIO = 100  # unmonitored : monitored visits for the per-site precision in the open world
ALL = [0, 1, 2]
CURVE_KS = (1, 2, 3, 5, 10, 20, 50, 100)   # "the worst k sites" for the cumulative error-share curves


# ---------------------------------------------------------------- building blocks
def confusion(y, pred, n=N_SITES):
    """Confusion matrix cm[true, predicted] (int64) over n sites."""
    y, pred = np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def prf(cm):
    """Per-site recall, precision and F1 from a confusion matrix. A site with no test traces has recall nan;
    a site never predicted has precision nan; F1 is nan if either is nan and 0 if both are 0."""
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1).astype(float), cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec, prec = tp / support, tp / predicted
        f1 = np.where(rec + prec > 0, 2 * rec * prec / (rec + prec), 0.0)
    f1 = np.where(np.isnan(rec) | np.isnan(prec), np.nan, f1)
    return rec, prec, f1


def top_confused(cm, k=10):
    """The k largest off-diagonal cells as (true, predicted, count), largest first (ties: lower site index first)."""
    off = cm.astype(np.int64).copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off.ravel(), kind="stable")[:k]
    return [(int(i // cm.shape[1]), int(i % cm.shape[1]), int(off.ravel()[i])) for i in flat if off.ravel()[i] > 0]


def worst_sites(errors, k):
    """Indices of the k sites with the most errors, worst first (ties: lower site index first)."""
    return [int(i) for i in np.argsort(-np.asarray(errors), kind="stable")[:k]]


def top_share(errors, k):
    """Share of all errors that comes from the k worst sites. nan if there are no errors."""
    e = np.asarray(errors, dtype=float)
    return float(np.sort(e)[::-1][:k].sum() / e.sum()) if e.sum() > 0 else float("nan")


def even_share(total, k, probs, draws=2000, rng_seed=0):
    """The same share if `total` errors fell on the sites at random with probabilities `probs` (a decoder with
    no weak sites). Monte Carlo mean over `draws` draws, fixed random seed."""
    p = np.asarray(probs, dtype=float)
    if total <= 0:
        return float("nan")
    e = np.random.default_rng(rng_seed).multinomial(int(total), p / p.sum(), size=draws)
    return float((np.sort(e, axis=1)[:, ::-1][:, :k].sum(1) / total).mean())


def share_curve(errors, probs, ks=CURVE_KS):
    """Share of errors from the worst k sites for each k in ks, averaged over seeds, next to the share if the same
    number of errors fell evenly. errors, probs: {seed: per-site vector}."""
    seeds = list(errors)
    return {"k": list(ks),
            "share": [float(np.nanmean([top_share(errors[s], k) for s in seeds])) for k in ks],
            "even": [float(np.nanmean([even_share(errors[s].sum(), k, probs[s]) for s in seeds])) for k in ks]}


def rank(a):
    """Ranks with ties averaged (1 = smallest)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    """Spearman rank correlation; nan if one side is constant."""
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def mean_std(values):
    """{mean, std (sample), values}; nan-aware; std is nan for one value."""
    v = np.asarray(values, dtype=float)
    ok = v[~np.isnan(v)]
    return {"mean": float(ok.mean()) if len(ok) else float("nan"),
            "std": float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"), "values": v.tolist()}


def stack_ms(arrays):
    """Per-site mean and std over seeds. arrays: list of equal-length vectors (one per seed)."""
    a = np.vstack(arrays)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # all-nan columns (a site never predicted) give nan, not a warning
        mean = np.nanmean(a, axis=0)
        std = np.nanstd(a, axis=0, ddof=1) if len(a) > 1 else np.full(a.shape[1], np.nan)
    return {"mean": mean.tolist(), "std": std.tolist()}


def stability(per_seed_errors, k=10):
    """Do the weak sites repeat from seed to seed? per_seed_errors: {seed: per-site error counts}.
    Reports the worst-k overlap and the Spearman correlation for each pair of seeds, the sites that are in the
    worst-k of every seed, and the overlap expected by chance (k*k/n)."""
    seeds = list(per_seed_errors)
    sets = {s: set(worst_sites(per_seed_errors[s], k)) for s in seeds}
    n = len(next(iter(per_seed_errors.values())))
    pairs = [{"seeds": [a, b], "overlap": len(sets[a] & sets[b]), "spearman": spearman(per_seed_errors[a], per_seed_errors[b])}
             for a, b in combinations(seeds, 2)]
    return {"k": k, "pairs": pairs, "in_all_seeds": sorted(set.intersection(*sets.values())) if sets else [],
            "chance_overlap": k * k / n}


def _site_table(idx, names, **cols):
    """Rows for the sites in `idx`: {site, name, <col>: value}."""
    return [{"site": i, "name": names[i] if names else None, **{c: v[i] for c, v in cols.items()}} for i in idx]


def _clean(o):
    """JSON-safe copy: numpy to python, nan to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if o != o else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ---------------------------------------------------------------- closed world
def closed_world(mon_by_seed, names=None, n=N_SITES, k_pairs=10):
    """mon_by_seed: {seed: {"y", "pred"}} (the monitored test split, no threshold)."""
    cms, rec, prec, f1, errs, per_seed = {}, [], [], [], {}, {}
    for s, m in mon_by_seed.items():
        cm = confusion(m["y"], m["pred"], n)
        r, p, f = prf(cm)
        e = cm.sum(1) - np.diag(cm)                      # errors by true site: the trace was given another site
        cms[s], errs[s] = cm, e
        rec.append(r)
        prec.append(p)
        f1.append(f)
        total, support = int(e.sum()), cm.sum(1)
        per_seed[s] = {"n_test": int(cm.sum()), "errors": total, "accuracy": 1 - total / cm.sum(),
                       "top5_share": top_share(e, 5), "top10_share": top_share(e, 10),
                       "even_top5": even_share(total, 5, support), "even_top10": even_share(total, 10, support),
                       "sites_with_errors": int((e > 0).sum()), "worst10": worst_sites(e, 10)}
    seeds = list(mon_by_seed)
    mean_cm = np.mean([cms[s] for s in seeds], axis=0)
    err_mean = np.mean([errs[s] for s in seeds], axis=0)
    r_ms, p_ms, f_ms = stack_ms(rec), stack_ms(prec), stack_ms(f1)
    order = worst_sites(err_mean, 10)
    pairs = [{"true": a, "pred": b, "true_name": names[a] if names else None, "pred_name": names[b] if names else None,
              "mean_count": c, "seeds_present": int(sum(cms[s][a, b] > 0 for s in seeds)),
              "counts": [int(cms[s][a, b]) for s in seeds]} for a, b, c in top_confused(mean_cm, k_pairs)]
    summ = {k: mean_std([per_seed[s][k] for s in seeds])
            for k in ("accuracy", "errors", "top5_share", "top10_share", "even_top5", "even_top10", "sites_with_errors")}
    return {"per_seed": per_seed,
            "sites": {"recall": r_ms, "precision": p_ms, "f1": f_ms, "errors": {"mean": err_mean.tolist()}},
            "summary": summ,
            "worst": _site_table(order, names, recall=r_ms["mean"], recall_std=r_ms["std"], precision=p_ms["mean"],
                                 f1=f_ms["mean"], errors=err_mean),
            "pairs": pairs, "pair_share_of_errors": float(sum(p["mean_count"] for p in pairs) / err_mean.sum()) if err_mean.sum() else float("nan"),
            "stability": stability(errs), "curve": share_curve(errs, {s: cms[s].sum(1) for s in seeds}),
            "confusion_mean": mean_cm}


# ---------------------------------------------------------------- open world
def open_site_counts(mon, unm, tau, n=N_SITES):
    """Per-site counts at threshold tau. mon: y, pred, conf (monitored test); unm: pred, conf (unmonitored test).
    ok: flagged with the right site. missed: rejected (conf < tau). wrong: flagged with another site.
    false_alarms: unmonitored traces flagged and called this site."""
    y = np.asarray(mon["y"], dtype=np.int64)
    flagged = np.asarray(mon["conf"]) >= tau
    right = np.asarray(mon["pred"]) == y
    count = lambda mask, v: np.bincount(v[mask], minlength=n)
    fa = np.bincount(np.asarray(unm["pred"], dtype=np.int64)[np.asarray(unm["conf"]) >= tau], minlength=n)
    return {"support": np.bincount(y, minlength=n), "ok": count(flagged & right, y), "missed": count(~flagged, y),
            "wrong": count(flagged & ~right, y), "false_alarms": fa, "n_unmonitored": int(len(unm["conf"]))}


def open_world(sc_by_seed, taus, names=None, n=N_SITES, ratio=PRECISION_RATIO):
    """sc_by_seed: {seed: {"mon_test": {...}, "unm_test": {...}}}, taus: {seed: selected tau}."""
    per_seed, rows = {}, {k: [] for k in ("recall", "miss_rate", "wrong_rate", "false_alarm_rate", "precision")}
    miss_e, fa_e, support = {}, {}, {}
    for s, sc in sc_by_seed.items():
        c = open_site_counts(sc["mon_test"], sc["unm_test"], taus[s], n)
        sup = np.maximum(c["support"], 1)
        tp_rate, fpr_s = c["ok"] / sup, c["false_alarms"] / c["n_unmonitored"]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(tp_rate + n * ratio * fpr_s > 0, tp_rate / (tp_rate + n * ratio * fpr_s), np.nan)
        for key, v in ("recall", tp_rate), ("miss_rate", c["missed"] / sup), ("wrong_rate", c["wrong"] / sup), ("false_alarm_rate", fpr_s), ("precision", p):
            rows[key].append(v)
        miss_e[s], fa_e[s], support[s] = c["missed"], c["false_alarms"], c["support"]
        m, f = int(c["missed"].sum()), int(c["false_alarms"].sum())
        per_seed[s] = {"tau": taus[s], "site_ok": int(c["ok"].sum()), "missed": m, "wrong_site": int(c["wrong"].sum()), "false_alarms": f,
                       "miss_top5_share": top_share(c["missed"], 5), "miss_top10_share": top_share(c["missed"], 10),
                       "miss_even_top5": even_share(m, 5, c["support"]), "miss_even_top10": even_share(m, 10, c["support"]),
                       "fa_top5_share": top_share(c["false_alarms"], 5), "fa_top10_share": top_share(c["false_alarms"], 10),
                       "fa_even_top5": even_share(f, 5, np.ones(n)), "fa_even_top10": even_share(f, 10, np.ones(n)),
                       "sites_with_false_alarms": int((c["false_alarms"] > 0).sum())}
    seeds = list(sc_by_seed)
    ms_ = {k: stack_ms(v) for k, v in rows.items()}
    miss_mean, fa_mean = np.mean([miss_e[s] for s in seeds], axis=0), np.mean([fa_e[s] for s in seeds], axis=0)
    summ = {k: mean_std([per_seed[s][k] for s in seeds]) for k in per_seed[seeds[0]] if k != "tau"}
    cols = dict(recall=ms_["recall"]["mean"], miss_rate=ms_["miss_rate"]["mean"], precision=ms_["precision"]["mean"])
    return {"per_seed": per_seed, "ratio": ratio, "sites": ms_, "summary": summ,
            "worst_missed": _site_table(worst_sites(miss_mean, 10), names, missed=miss_mean, **cols),
            "worst_false_alarms": _site_table(worst_sites(fa_mean, 10), names, false_alarms=fa_mean,
                                              false_alarm_rate=ms_["false_alarm_rate"]["mean"], **cols),
            "stability_missed": stability(miss_e), "stability_false_alarms": stability(fa_e),
            "curve_missed": share_curve(miss_e, support), "curve_false_alarms": share_curve(fa_e, {s: np.ones(n) for s in seeds})}


# ---------------------------------------------------------------- time drift
def drift_ages(drift_by_seed, baseline_recall, names=None, n=N_SITES, weak=WEAK):
    """drift_by_seed: {seed: {age: {"y", "pred"}}} for the closed-world model; baseline_recall: {seed: per-site
    recall on the ordinary test split}. Returns per-age tables, the age each site first falls below `weak`
    (using the mean over seeds), and how stable the weak sites are between the first and the last age."""
    seeds = list(drift_by_seed)
    ages = [a for a in AGES if all(a in drift_by_seed[s] for s in seeds)]
    base = stack_ms([baseline_recall[s] for s in seeds])["mean"]
    out, rec_mean, errs_age = {}, {}, {}
    for a in ages:
        rec, errs, per_seed = [], {}, {}
        for s in seeds:
            d = drift_by_seed[s][a]
            cm = confusion(d["y"], d["pred"], n)
            r, _, _ = prf(cm)
            e = cm.sum(1) - np.diag(cm)
            errs[s] = e
            rec.append(r)
            total = int(e.sum())
            per_seed[s] = {"n": int(cm.sum()), "errors": total, "accuracy": 1 - total / cm.sum(),
                           "top5_share": top_share(e, 5), "top10_share": top_share(e, 10),
                           "even_top5": even_share(total, 5, cm.sum(1)), "even_top10": even_share(total, 10, cm.sum(1)),
                           "sites_below_weak": int((r < weak).sum())}
        r_ms = stack_ms(rec)
        rec_mean[a], errs_age[a] = np.array(r_ms["mean"]), errs
        err_mean = np.mean([errs[s] for s in seeds], axis=0)
        drop = np.array(base) - np.array(r_ms["mean"])
        summ = {k: mean_std([per_seed[s][k] for s in seeds]) for k in per_seed[seeds[0]] if k != "n"}
        out[a] = {"age_days": AGES[a], "per_seed": per_seed, "summary": summ, "recall": r_ms, "drop": drop.tolist(),
                  "worst": _site_table(np.argsort(-drop, kind="stable")[:10], names, recall=r_ms["mean"],
                                       recall_std=r_ms["std"], baseline=base, drop=drop),
                  "stability": stability(errs), "errors_mean": err_mean.tolist()}
    first = {}
    for i in range(n):
        first[i] = next((a for a in ages if rec_mean[a][i] < weak), None)
    by_age = {a: [i for i in range(n) if first[i] == a] for a in ages}
    link = {}
    if len(ages) > 1:
        a0, a1 = ages[0], ages[-1]
        d0, d1 = np.array(out[a0]["drop"]), np.array(out[a1]["drop"])
        link = {"from": a0, "to": a1, "spearman_drop": spearman(d0, d1),
                "overlap_worst10": len(set(worst_sites(d0, 10)) & set(worst_sites(d1, 10))), "chance_overlap": 100 / n}
    return {"ages": ages, "weak": weak, "baseline_recall": base, "by_age": out,
            "first_below_weak": {"sites_by_age": by_age, "never": [i for i in range(n) if first[i] is None]},
            "first_vs_last": link}


# ---------------------------------------------------------------- loading and the full analysis
def load_names(npz):
    """Site names in class order (np.unique of the labels, the order every run uses), or None if unreadable."""
    try:
        from .data import load_labels
        return [str(x) for x in np.unique(load_labels(npz))]
    except Exception:
        return None


def analyze(runs, seeds=ALL, names=None):
    """The full analysis from runs/seedN/scores/{threshold,drift}.npz (+ .json for the target FPR)."""
    runs = Path(runs)
    sc, taus, drift_sc, baseline = {}, {}, {}, {}
    for s in seeds:
        d = runs / f"seed{s}" / "scores"
        thr = runlog.load_scores(d / "threshold.npz")
        info = json.loads((d / "threshold.json").read_text())
        sc[s] = thr
        taus[s] = ow.pick_tau(thr["mon_valid"]["conf"], thr["unm_valid"]["conf"], info["target_fpr"])
        if (d / "drift.npz").exists():
            raw = runlog.load_scores(d / "drift.npz")
            drift_sc[s] = {a: {"y": v["y"], "pred": v["pred"]} for a, v in
                           ((a, raw[f"{a}__threshold"]) for a in AGES if f"{a}__threshold" in raw)}
    closed = closed_world({s: {"y": sc[s]["mon_test"]["y"], "pred": sc[s]["mon_test"]["pred"]} for s in seeds}, names)
    for s in seeds:
        baseline[s] = prf(confusion(sc[s]["mon_test"]["y"], sc[s]["mon_test"]["pred"]))[0]
    res = {"seeds": list(seeds), "n_sites": N_SITES, "names": names, "closed": closed,
           "open": open_world({s: {"mon_test": sc[s]["mon_test"], "unm_test": sc[s]["unm_test"]} for s in seeds}, taus, names)}
    if len(drift_sc) == len(seeds):
        res["drift"] = drift_ages(drift_sc, baseline, names)
    return res


def verify(res, runs):
    """Compare the headline numbers with the stored files of the earlier stages. -> list of mismatches (empty if equal):
    closed-world accuracy with metrics.json, tau, misses, false alarms and right-site count with
    openworld/results.json, and the closed-world accuracy at each age with drift.json."""
    runs, bad = Path(runs), []
    read = lambda p: json.loads(p.read_text()) if p.exists() else None
    for s in res["seeds"]:
        m, o = read(runs / f"seed{s}" / "metrics.json"), read(runs / f"seed{s}" / "openworld" / "results.json")
        if m and abs(m["test_accuracy"] - res["closed"]["per_seed"][s]["accuracy"]) > 1e-9:
            bad.append(f"seed {s}: closed accuracy {res['closed']['per_seed'][s]['accuracy']} vs metrics.json {m['test_accuracy']}")
        if o:
            mine = res["open"]["per_seed"][s]
            row = next((r for r in o["rows"] if r["tau"] == o["tau_selected"]), None)
            if mine["tau"] != o["tau_selected"]:
                bad.append(f"seed {s}: tau {mine['tau']} vs stored {o['tau_selected']}")
            if row:
                for key, stored in (("missed", row["counts"]["fn"]), ("false_alarms", row["counts"]["fp"]),
                                    ("site_ok", row["counts"]["site_ok"])):
                    if mine[key] != stored:
                        bad.append(f"seed {s}: {key} {mine[key]} vs openworld/results.json {stored}")
    stored = read(runs / "drift.json")
    if stored and "drift" in res:
        for s in res["seeds"]:
            for a, rec in res["drift"]["by_age"].items():
                old = stored["per_seed"].get(str(s), {}).get("closed", {}).get(a)
                if old and abs(old["closed_accuracy"] - rec["per_seed"][s]["accuracy"]) > 1e-9:
                    bad.append(f"seed {s}, age {a}: accuracy {rec['per_seed'][s]['accuracy']} vs drift.json {old['closed_accuracy']}")
    return bad


def write(res, path, confusion_path=None):
    """JSON without the confusion matrix (it is large); the mean matrix goes to `confusion_path` (.npy) if given."""
    cm = res["closed"].get("confusion_mean")
    res = {**res, "closed": {k: v for k, v in res["closed"].items() if k != "confusion_mean"}}
    Path(path).write_text(json.dumps(_clean(res), indent=2))
    if confusion_path is not None and cm is not None:
        np.save(confusion_path, cm)


def main():
    ap = argparse.ArgumentParser(description="per-site error analysis from saved scores")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=ALL)
    ap.add_argument("--out", default="runs/persite.json")
    ap.add_argument("--confusion", help="also save the seed-mean confusion matrix here (.npy)")
    ap.add_argument("--npz", help="the closed-world dataset, only to read the site names")
    a = ap.parse_args()
    res = analyze(a.runs, a.seeds, load_names(a.npz) if a.npz else None)
    write(res, a.out, a.confusion)
    bad = verify(res, a.runs)
    print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "headline numbers equal the stored files")
    c, o = res["closed"]["summary"], res["open"]["summary"]
    print(f"closed: accuracy {c['accuracy']['mean']:.4f}, worst-5 share {c['top5_share']['mean']:.3f} "
          f"(even {c['even_top5']['mean']:.3f}), worst-10 share {c['top10_share']['mean']:.3f} (even {c['even_top10']['mean']:.3f})")
    print(f"open: false-alarm worst-10 share {o['fa_top10_share']['mean']:.3f} (even {o['fa_even_top10']['mean']:.3f}); "
          f"miss worst-10 share {o['miss_top10_share']['mean']:.3f} (even {o['miss_even_top10']['mean']:.3f})")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
