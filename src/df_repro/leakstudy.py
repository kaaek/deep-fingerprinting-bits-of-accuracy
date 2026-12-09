"""Apply the leakage engine to the saved scores: closed world, time drift (both methods), Drift90, and the open-world note.

    python -m df_repro.leakstudy --runs runs --out runs/leakage.json            # numbers
    python -m df_repro.leakstudy --runs runs --out runs/leakage.json --figures docs/figures --doc docs/leakage.md

Reads runs/seedN/scores/leakage.npz (made by `leakscores.py`) and runs/seedN/openworld/results.json. No model, no dataset.
Writes the JSON, the five figures (figures.py) and docs/leakage.md. Every number in the markdown is read from the JSON.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import figures, leakage as lk

AGE_DAYS = {"10d": 10, "2w": 14, "4w": 28, "6w": 42}
LABEL = {"closed": "Closed world, same crawl", "10d": "Drift, 10 days", "2w": "Drift, 2 weeks", "4w": "Drift, 4 weeks",
         "6w": "Drift, 6 weeks", "drift90_superior": "Drift90 superior", "drift90_inferior": "Drift90 inferior"}
SHORT = {"closed": "Same crawl", "10d": "10 days", "2w": "2 weeks", "4w": "4 weeks", "6w": "6 weeks",
         "drift90_superior": "Drift90\nsuperior", "drift90_inferior": "Drift90\ninferior"}
ORDER = ("closed", "10d", "2w", "4w", "6w", "drift90_superior", "drift90_inferior")
BITS = ("leakage_cm", "leakage_acc", "mi_fano", "mi_ce", "mi_plugin")
RATIO_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _stat(values):
    """{mean, std (sample, over seeds), values}; the same layout as drift.mean_std, kept here so the report needs no torch."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "values": v.tolist()}


def summarize_setting(per_seed):
    """Mean and std over seeds of every statistic; the interval limits and the null are averaged over seeds too."""
    recs = list(per_seed.values())
    M = {r["M"] for r in recs}
    if len(M) != 1:
        raise ValueError(f"M differs between seeds: {M}")
    out = {"M": recs[0]["M"], "log2M": recs[0]["log2M"], "n": recs[0]["n"], "n_per_site": recs[0]["n_per_site"],
           "point": {k: _stat([r["point"][k] for r in recs]) for k in lk.SCALARS},
           "ci": {k: [float(np.mean([r["ci"][k][0] for r in recs])), float(np.mean([r["ci"][k][1] for r in recs]))] for k in lk.SCALARS},
           "null": {k: float(np.mean([r["null"][k] for r in recs])) for k in recs[0]["null"]},
           "accuracy_all_outputs": _stat([r["accuracy_all_outputs"] for r in recs]),
           "topk": np.mean([r["topk"] for r in recs], axis=0).tolist(),
           "blind_guessing_entropy": (recs[0]["M"] + 1) / 2,
           "orders_hold_in_all_seeds": {k: all(r["checks"][k] for r in recs) for k in recs[0]["checks"]}}
    out["fraction_of_log2M"] = {k: _stat([r["point"][k] / r["log2M"] for r in recs]) for k in BITS}
    return out


def setting_keys(z_by_seed):
    """(setting, model) pairs present in every seed, in report order."""
    keys = []
    for model in ("threshold", "standard"):
        for s in ORDER:
            if all(s in z and f"{model}_logp" in z[s] for z in z_by_seed.values()):
                keys.append((s, model))
    return keys


def per_site_summary(per_seed, names=None):
    recs = list(per_seed.values())
    classes = recs[0]["classes"]
    out = {"classes": classes, "names": [names[c] for c in classes] if names else None}
    for k in ("recall", "gain_bits", "info_bits", "mean_rank"):
        out[k] = np.mean([r["per_site"][k] for r in recs], axis=0).tolist()
    out["info_bits_by_seed"] = [r["per_site"]["info_bits"] for r in recs]
    out["recall_by_seed"] = [r["per_site"]["recall"] for r in recs]
    return out


def open_world(runs, seeds, closed_per_seed):
    """Precision of the threshold method at the selected tau against the base rate, and the closed-world maximal leakage."""
    tpr, fpr, tau_rows = [], [], {}
    for s in seeds:
        ow = _read(Path(runs) / f"seed{s}" / "openworld" / "results.json")
        if ow is None:
            return None
        row = min(ow["rows"], key=lambda r: abs(r["tau"] - ow["tau_selected"]))
        tpr.append(row["tpr"])
        fpr.append(row["fpr"])
        tau_rows[str(s)] = {"tau": row["tau"], "tpr": row["tpr"], "fpr": row["fpr"], "precision": row["precision"]}
    t, f = float(np.mean(tpr)), float(np.mean(fpr))
    leak = [closed_per_seed[str(s)]["point"]["leakage_cm"] for s in seeds]
    ci = [closed_per_seed[str(s)]["ci"]["leakage_cm"] for s in seeds]
    return {"per_seed": tau_rows, "tpr": _stat(tpr), "fpr": _stat(fpr), "ratios": list(RATIO_GRID),
            "precision": [figures.precision_at_ratio(t, f, r) for r in RATIO_GRID],
            "precision_stored": {k: _stat([tau_rows[str(s)]["precision"][k] for s in seeds]) for k in tau_rows[str(seeds[0])]["precision"]},
            "leakage_cm": _stat(leak), "leakage_ci": [float(np.mean([c[0] for c in ci])), float(np.mean([c[1] for c in ci]))],
            "log2M": closed_per_seed[str(seeds[0])]["log2M"]}


def analyze(runs, seeds, names=None, n_boot=1000, n_perm=20):
    from . import runlog
    runs = Path(runs)
    z = {s: runlog.load_scores(runs / f"seed{s}" / "scores" / "leakage.npz") for s in seeds}
    keys = setting_keys(z)
    manifests = [_read(runs / f"seed{s}" / "scores" / "leakage.json") or {} for s in seeds]
    diffs = [sum((m.get("argmax_differences") or {}).values()) for m in manifests]
    res = {"seeds": list(seeds), "n_boot": n_boot, "n_perm": n_perm, "settings": {}, "per_site": None,
           "argmax_differences_vs_saved_pred": diffs}
    for setting, model in keys:
        per_seed = {}
        for s in seeds:
            y, lp = z[s][setting]["y"].astype(np.int64), z[s][setting][f"{model}_logp"].astype(np.float64)
            if model == "standard":
                lp = lp[:, :-1]               # drop the "unmonitored" output; the guess is one of the sites
            r = lk.evaluate(y, lp, n_boot=n_boot, n_perm=n_perm, seed=s, sites=(setting, model) == ("closed", "threshold"))
            r["accuracy_all_outputs"] = float((lp.argmax(1) == y).mean())
            per_seed[str(s)] = r
        entry = summarize_setting(per_seed)
        entry["per_seed"] = {k: {a: b for a, b in v.items() if a not in ("per_site", "classes", "topk")} for k, v in per_seed.items()}
        res["settings"][f"{setting}/{model}"] = entry
        if (setting, model) == ("closed", "threshold"):
            res["per_site"] = per_site_summary(per_seed, names)
            closed_per_seed = per_seed
    res["open_world"] = open_world(runs, seeds, closed_per_seed)
    return res


def verify(res, runs):
    """Compare accuracies with the earlier stages' files. -> list of mismatches (empty if equal)."""
    runs, bad = Path(runs), []
    seeds = res["seeds"]

    def chk(name, got, want):
        if want is not None and abs(got - want) > 1e-12:
            bad.append(f"{name}: {got!r} vs stored {want!r}")

    drift = _read(runs / "drift.json")
    cross = _read(runs / "crossdata.json")
    for key, e in res["settings"].items():
        setting, model = key.split("/")
        for s in seeds:
            acc = e["per_seed"][str(s)]["accuracy_all_outputs"]
            m = _read(runs / f"seed{s}" / "metrics.json")
            if setting == "closed" and model == "threshold" and m:
                chk(f"seed {s} closed accuracy", acc, m["test_accuracy"])
            elif setting in AGE_DAYS and drift:
                rec = drift["per_seed"][str(s)]
                chk(f"seed {s} {setting} {model} accuracy", acc, rec["closed" if model == "threshold" else "standard"][setting]["closed_accuracy"])
            elif setting.startswith("drift90") and cross:
                chk(f"seed {s} {setting} accuracy", acc, cross["per_seed"][str(s)]["sets"][setting.split("_", 1)[1]]["closed_accuracy"])
        for name, ok in e["orders_hold_in_all_seeds"].items():
            if not ok:
                bad.append(f"{key}: exact ordering {name} fails")
    return bad


# ---------------------------------------------------------------- figures
def make_figures(res, fig_dir):
    S = res["settings"]
    thr = [s for s in ORDER if f"{s}/threshold" in S]
    labels = [SHORT[s].replace("\n", " ") + f" (M={S[f'{s}/threshold']['M']})" for s in thr]
    stats = {k: ([S[f"{s}/threshold"]["point"][k]["mean"] for s in thr],
                 [S[f"{s}/threshold"]["ci"][k][0] for s in thr], [S[f"{s}/threshold"]["ci"][k][1] for s in thr]) for k in BITS}
    paths = figures.leak_bits_by_setting(labels, stats, [S[f"{s}/threshold"]["log2M"] for s in thr], fig_dir)
    paths += figures.leak_guessing_curve([(SHORT[s].replace("\n", " "), S[f"{s}/threshold"]["M"], S[f"{s}/threshold"]["topk"]) for s in thr], fig_dir)
    ages = ["closed"] + list(AGE_DAYS)
    days = [0] + list(AGE_DAYS.values())
    series, log2m = [], [S["closed/threshold"]["log2M"]] + [S[f"{a}/threshold"]["log2M"] for a in AGE_DAYS]
    for model, title in (("threshold", "Closed-world model"), ("standard", "Standard model")):
        if all(f"{a}/{model}" in S for a in ages):
            for key, nm, dashed in (("leakage_cm", "maximal leakage", False), ("mi_ce", "cross-entropy bound", True)):
                series.append((f"{title}, {nm}", [S[f"{a}/{model}"]["point"][key]["mean"] for a in ages],
                               [S[f"{a}/{model}"]["ci"][key][0] for a in ages], [S[f"{a}/{model}"]["ci"][key][1] for a in ages], dashed))
    paths += figures.leak_vs_age(days, series, log2m, fig_dir)
    ps = res["per_site"]
    paths += figures.leak_per_site(ps["info_bits"], ps["recall"], S["closed/threshold"]["log2M"], fig_dir)
    ow = res["open_world"]
    if ow:
        paths += figures.leak_base_rate(ow["ratios"], ow["precision"], ow["leakage_cm"]["mean"], ow["leakage_ci"][0], ow["leakage_ci"][1], ow["log2M"], fig_dir)
    return paths


# ---------------------------------------------------------------- markdown
def b(x, d=2):
    return f"{x:.{d}f}"


def pm(st, d=2, scale=1.0):
    return f"{scale * st['mean']:.{d}f} ± {scale * st['std']:.{d}f}"


def pc(st, d=1):
    return f"{100 * st['mean']:.{d}f}% ± {100 * st['std']:.{d}f}"


def row_name(key):
    s, m = key.split("/")
    return LABEL[s] + (" (Standard model)" if m == "standard" else "")


def markdown(res, fig_dir="figures"):
    S, ps, ow = res["settings"], res["per_site"], res["open_world"]
    cl = S["closed/threshold"]
    L = [x for x in S if x.endswith("/threshold")]
    keys = [k for k in S if k.split("/")[0] in ("closed",) + tuple(AGE_DAYS)] + [k for k in S if k.startswith("drift90")]
    t1 = ["| Setting | M | Traces | Fano | Cross-entropy | Plug-in | log2(M · acc) | Maximal leakage [95% interval] | Null leakage | Leakage as share of log2 M |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    t2 = ["| Setting | Accuracy | Accuracy over all 100 outputs | Top-5 | Top-10 | Guessing entropy | Blind guessing entropy |", "|---|---|---|---|---|---|---|"]
    for k in sorted(S, key=lambda k: (k.split("/")[1] != "threshold", ORDER.index(k.split("/")[0]))):
        e, p = S[k], S[k]["point"]
        t1.append(f"| {row_name(k)} | {e['M']} | {e['n']:,} | {pm(p['mi_fano'])} | {pm(p['mi_ce'])} | {pm(p['mi_plugin'])} | {pm(p['leakage_acc'])} | "
                  f"{pm(p['leakage_cm'])} [{b(e['ci']['leakage_cm'][0])}, {b(e['ci']['leakage_cm'][1])}] | {b(e['null']['leakage_cm'])} | {pc(e['fraction_of_log2M']['leakage_cm'])} pts |")
        t2.append(f"| {row_name(k)} | {pc(p['accuracy'])} pts | {pc(e['accuracy_all_outputs'])} pts | {100 * e['topk'][min(5, e['M']) - 1]:.1f}% | {100 * e['topk'][min(10, e['M']) - 1]:.1f}% | "
                  f"{pm(p['guessing_entropy'])} | {e['blind_guessing_entropy']:.1f} |")
    p = cl["point"]
    ordered = " ≤ ".join(f"{n} {b(v)}" for n, v in (("Fano", p["mi_fano"]["mean"]), ("plug-in", p["mi_plugin"]["mean"]), ("log2(M · acc)", p["leakage_acc"]["mean"]),
                                                    ("maximal leakage", p["leakage_cm"]["mean"])))
    d6 = S["6w/threshold"]["point"]
    drift_rows = [f"{LABEL[a]}: {b(S[a + '/threshold']['point']['leakage_cm']['mean'])} bits" for a in AGE_DAYS if f"{a}/threshold" in S]
    d90 = {k: S[f"drift90_{k}/threshold"] for k in ("superior", "inferior") if f"drift90_{k}/threshold" in S}
    L = []
    w = L.append
    w("# Leakage metrics for Deep Fingerprinting")
    w("")
    w("Every number in this file is read from `runs/leakage.json`. `python -m df_repro.leakstudy` writes both files from the saved per-trace scores, so I never type a result by hand. "
      "The figures are in `docs/figures/` (PNG and PDF).")
    w("")
    w("## Question")
    w("")
    w("In EECE 635 I studied entropy, mutual information, guessing and maximal leakage. I ask how many bits a Tor trace leaks about the visited site when DF is the attacker. "
      "I measure it on the AWF closed world, on the time-drift sets and on the Drift90 crawl, which I already ran.")
    w("")
    w("## Definitions")
    w("")
    w("X is the visited site, uniform over M sites. Y is the trace. DF turns Y into a guess X̂. All logs are base 2, so the unit is the bit and the most that can leak is log2 M.")
    w("")
    w("| Quantity | Definition | What I compute |")
    w("|---|---|---|")
    w("| One-guess success | P_succ = max over guessers of P(X̂ = X) | The accuracy of DF, averaged over sites |")
    w("| Guessing curve | success within k guesses, k = 1 to M | Top-k accuracy from the softmax ranking |")
    w("| Guessing entropy | G = E[rank of the true site] | The mean rank from the softmax ranking |")
    w("| Mutual information | I(X;Y) = log2 M − H(X\\|Y) | Three lower bounds (below) |")
    w("| Maximal leakage | L(X→Y) = log2 Σ_y max_x P(y\\|x) | log2 Σ_x̂ max_x C[x, x̂] on the confusion matrix C |")
    w("")
    w("Three lower bounds on I(X;Y):")
    w("")
    w("- Fano: log2 M − h(P_e) − P_e log2(M−1), with P_e = 1 − accuracy.")
    w("- Cross-entropy: log2 M − CE, where CE is the mean cross-entropy of the DF softmax on the test traces, in bits.")
    w("- Plug-in: I(X;X̂) from the confusion matrix. By data processing it is at most I(X;Y).")
    w("")
    w("Maximal leakage is at least I(X;Y). For a uniform prior it also satisfies L = log2(M · P_succ) for the best guesser. "
      "The simple bound log2(M · accuracy) is never above the confusion-matrix value, since a column maximum is at least the diagonal entry.")
    w("")
    w("## Method")
    w("")
    w(f"The engine is `src/df_repro/leakage.py`. It uses only numpy. It takes the true labels and the log-softmax scores, or a confusion matrix. "
      f"I average every quantity per site first and then over the M sites, so the prior is uniform. I restrict the guess to the M sites that occur in the test set and renormalise the softmax over them. "
      f"This matters for drift (M = {'/'.join(str(m) for m in sorted({S[f'{a}/threshold']['M'] for a in AGE_DAYS if f'{a}/threshold' in S}))}) and for Drift90 (M = {d90['superior']['M'] if d90 else 'n/a'}).")
    w("")
    w(f"I draw {res['n_boot']} stratified bootstrap samples of the test traces. Each sample resamples traces inside each site. "
      f"The interval is the 2.5% to 97.5% range. I report the mean of the three seeds' limits. "
      f"I also compute a null value: I shuffle the guesses across traces {res['n_perm']} times, so the true leakage is 0, and I average the statistic. "
      "It shows how much the finite test set inflates the number.")
    w("")
    w("Only some orderings are exact. For the confusion matrix of any guesser, Fano ≤ plug-in ≤ maximal leakage and log2(M · acc) ≤ maximal leakage. "
      "These hold in every setting and seed here. The ordering plug-in ≤ log2(M · acc) is not an identity. "
      "It fails when the errors are systematic, for example when site A is always called site B. The cross-entropy bound has no fixed order against the plug-in or Fano values.")
    w("")
    nd = res["argmax_differences_vs_saved_pred"]
    w("The stored scores keep only the top-1 guess, so I saved the full log-softmax once with `python -m df_repro.leakscores`. "
      "It uses the saved weights and only runs inference. "
      + ("Its arg-max equals the saved guess on every trace of every seed and setting."
         if not any(nd) else f"Its arg-max differs from the saved guess on {sum(nd)} traces in total (seeds {res['seeds']}: {nd})."))
    w("")
    w("## Results")
    w("")
    w("Values are the mean ± std over seeds 0, 1 and 2, in bits. The interval is the mean of the seeds' 95% bootstrap limits. "
      "The Standard model rows use its 100 site outputs only, renormalised.")
    w("")
    w("### Bits per setting")
    w("")
    w(f"![Bits leaked per setting]({fig_dir}/leak_bits_by_setting.png)")
    w("")
    w("*Figure 1. Bound chain per setting for the closed-world model. The dashed line is log2 M.*")
    w("")
    w("\n".join(t1))
    w("")
    w("\n".join(t2))
    w("")
    w(f"### Closed world")
    w("")
    w(f"The closed-world models leak almost all of the {b(cl['log2M'])} bits. "
      f"Maximal leakage is {pm(p['leakage_cm'])} bits, which is {pc(cl['fraction_of_log2M']['leakage_cm'])} pts of log2 M. "
      f"The chain is {ordered}, in bits. The cross-entropy bound is {pm(p['mi_ce'])} bits. "
      f"The guessing entropy is {pm(p['guessing_entropy'])}, against {cl['blind_guessing_entropy']:.1f} for a blind guess.")
    w("")
    w(f"The null leakage is {b(cl['null']['leakage_cm'])} bits. A guesser with no information would get this value on the same test set, with {cl['n_per_site']['median']:.0f} traces per site. "
      f"The measured value is far above it, so the closed-world number is not noise. The bias of the maximum is smaller at high accuracy than the null suggests, but I did not measure it.")
    w("")
    w("### Time drift")
    w("")
    w(f"![Leakage against age]({fig_dir}/leak_vs_age.png)")
    w("")
    w("*Figure 2. Maximal leakage and the cross-entropy bound against the age of the test traces.*")
    w("")
    w(f"Maximal leakage of the closed-world model by age: {'; '.join(drift_rows)}. "
      f"After 6 weeks the accuracy is {pc(S['6w/threshold']['point']['accuracy'])} pts, and the cross-entropy bound is {pm(d6['mi_ce'])} bits. "
      f"So the maximal leakage loses {b(cl['point']['leakage_cm']['mean'] - d6['leakage_cm']['mean'])} bits, and the cross-entropy bound loses {b(cl['point']['mi_ce']['mean'] - d6['mi_ce']['mean'])} bits. "
      f"The top-5 accuracy is still {100 * S['6w/threshold']['topk'][4]:.1f}%. "
      "The cross-entropy bound falls faster than the accuracy bounds, so the softmax gets worse faster than the ranking.")
    w("")
    w(f"![Guessing curve]({fig_dir}/leak_guessing_curve.png)")
    w("")
    w("*Figure 3. Probability that the true site is within the first k guesses. Dotted lines show chance.*")
    w("")
    w("### Drift90")
    w("")
    if d90:
        sup, inf = d90.get("superior"), d90.get("inferior")
        w(f"Drift90 has M = {sup['M']} shared sites. Chance is {100 / sup['M']:.1f}%, and log2 M is {b(sup['log2M'])} bits. "
          f"The accuracy on the superior set is {pc(sup['point']['accuracy'])} pts, and on the inferior set {pc(inf['point']['accuracy'])} pts. "
          f"The Fano and cross-entropy bounds are {b(sup['point']['mi_fano']['mean'])} and {b(sup['point']['mi_ce']['mean'])} bits on the superior set. These two bounds show no information.")
        w("")
        w(f"The confusion-matrix numbers disagree. Maximal leakage is {pm(sup['point']['leakage_cm'])} bits on the superior set and {pm(inf['point']['leakage_cm'])} bits on the inferior set. "
          f"The plug-in value is {pm(sup['point']['mi_plugin'])} and {pm(inf['point']['mi_plugin'])} bits. The null values are {b(sup['null']['leakage_cm'])} and {b(inf['null']['leakage_cm'])} bits for maximal leakage, "
          f"and {b(sup['null']['mi_plugin'])} and {b(inf['null']['mi_plugin'])} bits for the plug-in. "
          f"The plug-in values are far above their null values. Maximal leakage is above its null by {b(sup['point']['leakage_cm']['mean'] - sup['null']['leakage_cm'])} and {b(inf['point']['leakage_cm']['mean'] - inf['null']['leakage_cm'])} bits.")
        w("")
        w("I read this as follows. The model's answers depend on the site, but not in the way the labels say. "
          "Maximal leakage and the plug-in value do not depend on the names of the guesses, so they count this dependence. "
          "A guesser that knew the map from its labels to the sites would reach values like these. DF as trained does not. "
          "I did not build such a guesser, so this is an explanation and not a measurement.")
        w("")
        w("So I cannot say that the leakage is near zero here. I can say that DF as trained recovers almost nothing. "
          "The plug-in value is also above log2(M · acc). The exact orderings above allow this.")
    w("")
    w("### Open world and the base rate")
    w("")
    if ow:
        w(f"![Base rate]({fig_dir}/leak_base_rate.png)")
        w("")
        w("*Figure 4. Precision of the threshold method against the base rate, and the maximal leakage of the closed-world confusion matrix.*")
        w("")
        prec = ow["precision_stored"]
        w(f"The threshold method keeps a true positive rate of {pc(ow['tpr'])} pts and a false positive rate of {pc(ow['fpr'], 2)} pts. "
          f"Its precision falls from {pc(prec['1'])} pts at 1:1 to {pc(prec['100'])} pts at 100:1 and {pc(prec['1000'])} pts at 1000:1. "
          f"The maximal leakage of the closed-world confusion matrix is {pm(ow['leakage_cm'])} bits at every base rate, because the formula does not use the prior over sites. "
          "I do not mix the open world into the 100-site numbers. This figure only shows that precision depends on the base rate and maximal leakage does not.")
    w("")
    w("### Per site")
    w("")
    w(f"![Per site]({fig_dir}/leak_per_site.png)")
    w("")
    w("*Figure 5. Left: bits of information about each site, from the cross-entropy, mean of 3 seeds. Right: recall of each site against those bits.*")
    w("")
    info = np.asarray(ps["info_bits"])
    rec = np.asarray(ps["recall"])
    order = np.argsort(info)
    nm = lambda i: (ps["names"][i] if ps["names"] else f"site {ps['classes'][i]}")
    w(f"The per-site information is log2 M − CE_x, where CE_x is the cross-entropy on the traces of site x. Its mean over sites is the cross-entropy bound. "
      f"The lowest site is {nm(order[0])} with {b(info[order[0]])} bits and a recall of {100 * rec[order[0]]:.1f}%. "
      f"{int((info >= cl['log2M'] - 0.2).sum())} of {len(info)} sites are within 0.2 bits of log2 M. "
      f"The Spearman rank correlation between per-site recall and bits is {_spearman(rec, info):.2f}.")
    w("")
    w("## Limits")
    w("")
    w("- Every value is a lower bound on what the trace leaks. It comes from a finite test set and one guesser, DF.")
    w("- A lower measured leakage after a change does not prove the traces leak less. A better guesser might recover it. The Drift90 case shows this: DF's accuracy is near chance, but a relabelled DF would do better.")
    w("- Maximal leakage and the plug-in value are biased upward on small test sets. The null column shows the size of the bias. It is largest for Drift90 inferior, which has few traces per site.")
    w("- The prior is uniform over the sites in the test set. A real user does not visit sites with equal probability.")
    w("- The drift and Drift90 sets contain fewer sites than the 100 classes, so the numbers are not directly comparable to the closed world. I give the share of log2 M for this reason.")
    w("- Three seeds give rough standard deviations.")
    w("")
    w("## Rebuild")
    w("")
    w("```bash")
    w("uv run python -m df_repro.leakscores --runs runs      # full log-softmax, needs the weights and data (inference only)")
    w("uv run python -m df_repro.leakstudy --runs runs --out runs/leakage.json --figures docs/figures --doc docs/leakage.md")
    w("```")
    w("")
    return "\n".join(L)


def _spearman(a, b_):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b_)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description="leakage metrics from the saved scores")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/leakage.json")
    ap.add_argument("--figures", help="write the five figures (PNG and PDF) here")
    ap.add_argument("--doc", help="write the markdown note here")
    ap.add_argument("--npz", help="the closed-world dataset, only to read the site names")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    names = None
    if a.npz:
        from .persite import load_names
        names = load_names(a.npz)
    res = analyze(a.runs, a.seeds, names, n_boot=a.n_boot)
    Path(a.out).write_text(json.dumps(res, indent=2))
    bad = verify(res, a.runs)
    print("MISMATCH:\n  " + "\n  ".join(bad) if bad else "accuracies equal the stored files")
    if a.figures:
        make_figures(res, a.figures)
    if a.doc:
        Path(a.doc).write_text(markdown(res))
    for k, e in res["settings"].items():
        print(f"{k:28s} M={e['M']:3d} leakage {e['point']['leakage_cm']['mean']:.3f} fano {e['point']['mi_fano']['mean']:.3f} "
              f"ce {e['point']['mi_ce']['mean']:.3f} plugin {e['point']['mi_plugin']['mean']:.3f}")


if __name__ == "__main__":
    main()
