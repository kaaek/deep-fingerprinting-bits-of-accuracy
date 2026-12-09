"""Open world with the DF "Standard" model: the paper's decision rule and a strict three-outcome score. Pure numpy.

The Standard model has 101 outputs: the 100 monitored sites and one "unmonitored" class (label 100). It is trained with
unmonitored traces as that extra class (standard.py).

Decision rule (DF paper, section 5.7). Let k be the arg-max over all 101 outputs and p_k its softmax probability.
If k is a site and p_k > tau, the guesser answers site k. Otherwise it answers "unmonitored".
tau = 0 is the plain arg-max rule, not a second method.

Scoring (my departure from the paper, which only asks "monitored or not"). The answer set is the 100 sites plus
"unmonitored". A monitored trace has three outcomes: right site, wrong site (misidentified), called unmonitored.
An unmonitored trace has two: rejected, or false alarm (answered with any site).
    strict TPR       share of monitored traces answered with the right site
    detection rate   share of monitored traces answered with any site (the paper's TPR)
    misidentified    share of monitored traces answered with a wrong site
    FPR              share of unmonitored traces that got any site answer
tau is chosen on the validation traces: the smallest tau whose validation FPR is at most 1% (FPR and strict TPR both fall
as tau rises). Precision at base rate r (r = unmonitored visits per monitored visit), from the measured rates:
    strict precision    = strict TPR / (detection rate + r * FPR)
    detection precision = detection rate / (detection rate + r * FPR)      (the paper-style one)

Numerics. tau lies very close to 1, where a float32 probability saturates. So the comparison p_k > tau is done on
z = log(p_k / (1 - p_k)), computed in float64 from the logits (runlog.standard_scores): p_k > tau  <=>  z > logit(tau).
`float32_check` measures what the plain float32 comparison would have changed.
"""
import numpy as np

N_SITES = 100
UNM = N_SITES                       # answer label "unmonitored"
RATIOS = (1, 10, 100, 1000)         # unmonitored : monitored visits
TARGET_FPR = 0.01                   # the cap on the validation FPR (my choice, not the paper's)
NEG = float("-inf")


# ------------------------------------------------------------------ tau and z
def tau_of(t):
    """Probability tau from the log-odds threshold t = logit(tau). t = -inf gives 0, t = +inf gives 1."""
    return float(1.0 / (1.0 + np.exp(-t))) if np.isfinite(t) else (0.0 if t < 0 else 1.0)


def one_minus_tau(t):
    """1 - tau, exact for tau near 1 (computed from t, not by subtracting from 1)."""
    return float(1.0 / (1.0 + np.exp(t))) if np.isfinite(t) else (1.0 if t < 0 else 0.0)


def t_of(tau):
    """Log-odds threshold of a probability tau (tau = 0 gives -inf)."""
    tau = float(tau)
    if tau <= 0:
        return NEG
    if tau >= 1:
        return float("inf")
    return float(np.log(tau) - np.log1p(-tau))


def site_score(pred, z, n_sites=N_SITES):
    """The log-odds of the winning site, or -inf if the arg-max is "unmonitored" (that trace never gets a site answer)."""
    return np.where(np.asarray(pred) < n_sites, np.asarray(z, dtype=np.float64), NEG)


def answers(pred, z, t, n_sites=N_SITES):
    """The guesser's answer per trace: site k if k is a site and z_k > t, else UNM."""
    pred = np.asarray(pred).astype(np.int64)
    return np.where(site_score(pred, z, n_sites) > t, pred, n_sites)


def pick_threshold(pred_u, z_u, target=TARGET_FPR, n_sites=N_SITES):
    """Smallest t (smallest tau) whose FPR on the validation unmonitored traces is at most `target`. -> t (may be -inf).

    FPR(t) = share of traces with site score > t. The smallest t with FPR(t) <= target is the (allowed + 1)-th largest score,
    where allowed = floor(target * n). Equal scores are handled by the strict ">"."""
    s = np.sort(site_score(pred_u, z_u, n_sites))[::-1]
    allowed = int(np.floor(target * len(s) + 1e-9))
    return float(s[allowed]) if allowed < len(s) else NEG


# ------------------------------------------------------------------ rates
def rates(mon, unm, t, n_sites=N_SITES):
    """All shares at threshold t. mon: pred, z, y (monitored traces). unm: pred, z (unmonitored traces)."""
    am = answers(mon["pred"], mon["z"], t, n_sites)
    au = answers(unm["pred"], unm["z"], t, n_sites)
    y = np.asarray(mon["y"]).astype(np.int64)
    right, called = am == y, am == n_sites
    wrong = ~right & ~called
    n_m, n_u = len(am), len(au)
    fa = int((au < n_sites).sum())
    return {"strict_tpr": float(right.mean()), "detection": float((~called).mean()), "misidentified": float(wrong.mean()),
            "called_unmonitored": float(called.mean()), "fpr": fa / n_u, "rejected": 1 - fa / n_u,
            "counts": {"n_monitored": n_m, "n_unmonitored": n_u, "right": int(right.sum()), "wrong": int(wrong.sum()),
                       "called_unmonitored": int(called.sum()), "false_alarms": fa}}


def shares(pred, z, y, t, n_sites=N_SITES):
    """Right / wrong / called-unmonitored shares of monitored-only traces (drift sets)."""
    am = answers(pred, z, t, n_sites)
    y = np.asarray(y).astype(np.int64)
    right, called = am == y, am == n_sites
    return {"right": float(right.mean()), "wrong": float((~right & ~called).mean()), "called_unmonitored": float(called.mean()),
            "n": int(len(am))}


def strict_precision(strict_tpr, detection, fpr, ratio):
    """strict TPR / (detection rate + ratio * FPR); nan if the guesser never answers a site."""
    d = detection + ratio * fpr
    return strict_tpr / d if d > 0 else float("nan")


def detection_precision(detection, fpr, ratio):
    """detection rate / (detection rate + ratio * FPR): the paper-style precision."""
    d = detection + ratio * fpr
    return detection / d if d > 0 else float("nan")


def precision_table(r, ratios=RATIOS):
    """{"strict": {ratio: value}, "detection": {ratio: value}} from a `rates` dict."""
    return {"strict": {str(k): strict_precision(r["strict_tpr"], r["detection"], r["fpr"], k) for k in ratios},
            "detection": {str(k): detection_precision(r["detection"], r["fpr"], k) for k in ratios}}


# ------------------------------------------------------------------ curves
def sweep(mon, unm, ts, n_sites=N_SITES):
    """Strict TPR, detection rate and FPR at each threshold in `ts` (array, may hold -inf and +inf). -> dict of arrays."""
    ts = np.asarray(ts, dtype=np.float64)
    s_m = site_score(mon["pred"], mon["z"], n_sites)
    right = np.asarray(mon["pred"]).astype(np.int64) == np.asarray(mon["y"]).astype(np.int64)
    s_r, s_all, s_u = np.sort(s_m[right]), np.sort(s_m), np.sort(site_score(unm["pred"], unm["z"], n_sites))
    above = lambda srt, n: (len(srt) - np.searchsorted(srt, ts, side="right")) / n
    return {"t": ts, "strict_tpr": above(s_r, len(s_m)), "detection": above(s_all, len(s_m)), "fpr": above(s_u, len(s_u))}


def threshold_grid(unm, n_points=500, n_sites=N_SITES):
    """Thresholds that step the FPR through its whole range: the (k+1)-th largest unmonitored site score for k on a log-spaced
    grid, plus -inf (arg-max, tau = 0) and +inf (never answers a site). Descending order of FPR is not needed."""
    s = np.sort(site_score(unm["pred"], unm["z"], n_sites))[::-1]
    n_fin = int(np.isfinite(s).sum())
    ks = np.unique(np.concatenate([[0], np.round(np.logspace(0, np.log10(max(n_fin, 2)), n_points)).astype(int) - 1]))
    ks = ks[(ks >= 0) & (ks < n_fin)]
    return np.concatenate([[float("inf")], s[ks], [NEG]])


def curve(mon, unm, n_points=500, n_sites=N_SITES):
    """The ROC / tau sweep as JSON-ready lists: tau, 1 - tau, FPR, strict TPR, detection rate (one entry per threshold)."""
    ts = threshold_grid(unm, n_points, n_sites)
    sw = sweep(mon, unm, ts, n_sites)
    return {"tau": [tau_of(t) for t in ts], "one_minus_tau": [one_minus_tau(t) for t in ts],
            "fpr": sw["fpr"].tolist(), "strict_tpr": sw["strict_tpr"].tolist(), "detection": sw["detection"].tolist()}


# ------------------------------------------------------------------ one seed
def float32_check(sc, t, n_sites=N_SITES):
    """What the plain float32 comparison "p_max > tau32" would have changed against the float64 log-odds rule.
    Picks tau32 by the same validation rule on the float32 p_max, then compares the test answers trace by trace.
    sc: the four splits of standard.npz (fields pred, z, p_max, y)."""
    def p32(split):
        return {"pred": split["pred"], "z": split["p_max"].astype(np.float64), "y": split.get("y")}
    unm_v, mon_t, unm_t = p32(sc["unm_valid"]), p32(sc["mon_test"]), p32(sc["unm_test"])
    t32 = pick_threshold(unm_v["pred"], unm_v["z"])
    out = {"p_max_equals_1_unmonitored_test": float((sc["unm_test"]["p_max"] == 1.0).mean()),
           "p_max_equals_1_monitored_test": float((sc["mon_test"]["p_max"] == 1.0).mean()),
           "tau_float32": float(t32) if np.isfinite(t32) else 0.0, "tau_float64": tau_of(t)}
    diff = 0
    for name, split32, split64 in (("monitored_test", mon_t, sc["mon_test"]), ("unmonitored_test", unm_t, sc["unm_test"])):
        a32, a64 = answers(split32["pred"], split32["z"], t32, n_sites), answers(split64["pred"], split64["z"], t, n_sites)
        out[f"answers_changed_{name}"] = int((a32 != a64).sum())
        diff += out[f"answers_changed_{name}"]
    r32 = rates({"pred": mon_t["pred"], "z": mon_t["z"], "y": sc["mon_test"]["y"]}, unm_t, t32, n_sites)
    out["fpr_float32"], out["strict_tpr_float32"] = r32["fpr"], r32["strict_tpr"]
    out["changes_results"] = bool(diff > 0)
    return out


def seed_result(sc, target=TARGET_FPR, ratios=RATIOS, n_points=500):
    """Everything for one seed from the four splits of standard.npz (mon_valid, unm_valid, mon_test, unm_test)."""
    t = pick_threshold(sc["unm_valid"]["pred"], sc["unm_valid"]["z"], target)
    rows = {}
    for name, tt in (("operating_point", t), ("argmax", NEG)):
        r = rates(sc["mon_test"], sc["unm_test"], tt)
        rows[name] = {"tau": tau_of(tt), "one_minus_tau": one_minus_tau(tt), **r, "precision": precision_table(r, ratios)}
    valid = rates(sc["mon_valid"], sc["unm_valid"], t)
    return {"target_fpr": target, "tau": tau_of(t), "one_minus_tau": one_minus_tau(t), "t": t if np.isfinite(t) else None,
            "n_valid_unmonitored": len(sc["unm_valid"]["pred"]), "valid": valid,
            **rows, "roc": curve(sc["mon_test"], sc["unm_test"], n_points),
            "tuning": curve(sc["mon_valid"], sc["unm_valid"], n_points),
            "float32_check": float32_check(sc, t)}


def precision_curve(rows_tpr, ratio):
    """Helper for figures: strict precision at `ratio` for arrays of strict TPR, detection and FPR (dict from `curve`)."""
    s, d, f = (np.asarray(rows_tpr[k], dtype=float) for k in ("strict_tpr", "detection", "fpr"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / (d + ratio * f)


def table_markdown(res_by_seed, ratios=RATIOS):
    """Markdown table of the operating point and arg-max per seed, for logs."""
    head = "| seed | tau | 1 - tau | strict TPR | detection | misidentified | called unmonitored | FPR | " + " | ".join(f"strict prec {k}:1" for k in ratios) + " |"
    lines = [head, "|" + "---|" * (8 + len(ratios))]
    for s, r in res_by_seed.items():
        for name in ("argmax", "operating_point"):
            x = r[name]
            lines.append(f"| {s} {name} | {x['tau']:.10g} | {x['one_minus_tau']:.3e} | {x['strict_tpr']:.4f} | {x['detection']:.4f} | "
                         f"{x['misidentified']:.4f} | {x['called_unmonitored']:.4f} | {x['fpr']:.5f} | "
                         + " | ".join(f"{x['precision']['strict'][str(k)]:.3f}" for k in ratios) + " |")
    return "\n".join(lines)
