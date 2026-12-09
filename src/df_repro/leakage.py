"""Information-leakage metrics for a site-fingerprinting guesser. Pure numpy, no torch, no files.

Setting (see docs/leakage.md). X is the visited site, uniform over M sites. Y is the trace. The guesser (DF) turns Y into
a guess X_hat. All logs are base 2, so every number is in bits and the most that can leak is log2(M).

Inputs: true labels `y` and an [n, K] matrix of log-probabilities `logp` (a softmax in log form), or a confusion matrix.
`prepare` restricts the columns to the M sites that can occur and renormalises, so the guesser only names a site of the
prior's support. Every average below is taken per site first and then over the M sites. This is the uniform prior, even if
the test set holds a different number of traces for each site.

Metrics (point values, all in bits unless noted):
    accuracy                      one-guess success P_succ, the mean per-site recall
    topk                          top-k accuracy for k = 1..K (the guessing curve)
    guessing_entropy              G, the expected rank of the true site (in guesses, not bits)
    leakage_cm                    maximal leakage of X -> X_hat: log2 sum_xhat max_x C[x, xhat]
    leakage_acc                   log2(M * accuracy), the simple lower bound on leakage_cm
    mi_fano                       log2 M - h(Pe) - Pe log2(M-1), Pe = 1 - accuracy
    mi_ce                         log2 M - CE, CE the mean cross-entropy of the posterior q(x|y) in bits
    mi_plugin                     I(X; X_hat) computed from the confusion matrix

What is exact and what is not (checked by `order_checks` and the unit tests):
    exact for the confusion matrix C of any guesser:   mi_fano <= mi_plugin <= leakage_cm   and   leakage_acc <= leakage_cm
    not exact:  mi_plugin <= leakage_acc (false when the errors are systematic, e.g. site A always called B),
                mi_ce against mi_plugin or mi_fano (CE uses the whole posterior, plugin and Fano use the arg-max only).
All values are estimates from a finite test set. leakage_cm takes a maximum over sites of noisy entries, so it is biased
upward, and mi_plugin is biased upward for the same reason. `evaluate` adds a stratified bootstrap interval and a
permutation null (the same statistic when the guesses are shuffled, so the truth is 0 bits) to show the size of that bias.
"""
import numpy as np

LN2 = np.log(2.0)
TOL = 1e-9
SCALARS = ("accuracy", "accuracy_sample", "guessing_entropy", "leakage_cm", "leakage_acc", "mi_fano", "mi_ce", "mi_plugin")


def h2(p):
    """Binary entropy in bits (0 at p = 0 and p = 1)."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.nan_to_num(out)


def fano_bound(acc, M):
    """Lower bound on I(X;Y) in bits from the accuracy of any guesser (Fano). Clipped at 0."""
    pe = 1.0 - acc
    return float(max(0.0, np.log2(M) - h2(pe) - pe * np.log2(M - 1)))


def leakage_acc_bound(acc, M):
    """log2(M * accuracy), clipped at 0 (an accuracy below chance gives no gain over a blind guess)."""
    return float(max(0.0, np.log2(M * acc))) if acc > 0 else 0.0


def conditional(C):
    """Row-normalise counts: P(x_hat | x). Rows without any trace stay zero."""
    C = np.asarray(C, dtype=float)
    n = C.sum(1, keepdims=True)
    return np.divide(C, n, out=np.zeros_like(C), where=n > 0)


def leakage_from_conditional(P):
    """Maximal leakage log2 sum_xhat max_x P[x, xhat] of a channel (rows = inputs)."""
    return float(np.log2(np.asarray(P).max(0).sum()))


def plugin_mi(P):
    """I(X; X_hat) in bits for a uniform X and the channel P[x, xhat] = P(xhat | x)."""
    P = np.asarray(P, dtype=float)
    M = P.shape[0]
    J = P / M
    px = J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = J * np.log2(J / (px / M))
    return float(np.nansum(np.where(J > 0, t, 0.0)))


def confusion_metrics(C):
    """Metrics that need only the confusion matrix C[x, xhat] of counts (square, M x M). -> dict of floats.
    Uniform prior over the rows that hold at least one trace."""
    C = np.asarray(C, dtype=float)
    used = C.sum(1) > 0
    C = C[used][:, used] if C.shape[0] == C.shape[1] else C[used]
    M = C.shape[0]
    P = conditional(C)
    acc = float(np.trace(P) / M) if P.shape[0] == P.shape[1] else float("nan")
    return {"M": M, "accuracy": acc, "leakage_cm": leakage_from_conditional(P), "leakage_acc": leakage_acc_bound(acc, M),
            "mi_fano": fano_bound(acc, M), "mi_plugin": plugin_mi(P)}


def order_checks(m, tol=TOL):
    """The orderings that hold exactly for a confusion matrix (dict name -> bool). `m` has the keys of `confusion_metrics`."""
    return {"fano<=plugin": bool(m["mi_fano"] <= m["mi_plugin"] + tol),
            "plugin<=leakage_cm": bool(m["mi_plugin"] <= m["leakage_cm"] + tol),
            "leakage_acc<=leakage_cm": bool(m["leakage_acc"] <= m["leakage_cm"] + tol),
            "leakage_cm<=log2M": bool(m["leakage_cm"] <= np.log2(m["M"]) + tol)}


# ------------------------------------------------------------------ from scores
def log_softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def prepare(y, logp, classes=None):
    """Restrict the score matrix to the sites that can occur and renormalise. -> (y_idx [n], logp [n, M], classes [M]).
    `classes` defaults to the sites present in `y`. Column j of the result is site classes[j]."""
    y = np.asarray(y)
    classes = np.unique(y) if classes is None else np.asarray(classes)
    lp = np.asarray(logp, dtype=np.float64)[:, classes]
    lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
    pos = np.full(int(max(classes.max(), y.max())) + 1, -1, dtype=np.int64)
    pos[classes] = np.arange(len(classes))
    y_idx = pos[y]
    if (y_idx < 0).any():
        raise ValueError("a true label is not in `classes`")
    return y_idx, lp, classes


def trace_stats(y_idx, lp):
    """Per-trace numbers used by every metric: arg-max guess, rank of the true site (1 = best) and cross-entropy in bits."""
    n = len(y_idx)
    true = lp[np.arange(n), y_idx]
    return {"pred": lp.argmax(1), "rank": 1 + (lp > true[:, None]).sum(1), "ce": -true / LN2}


def _class_mean(y_idx, values, M, n_class):
    return np.bincount(y_idx, weights=values, minlength=M) / np.maximum(n_class, 1)


def stats_from_traces(y_idx, pred, rank, ce, M, n_class=None):
    """Scalar metrics of one (re)sample of traces. `n_class` = traces per site in that sample (default: counted)."""
    n_class = np.bincount(y_idx, minlength=M) if n_class is None else n_class
    C = np.bincount(y_idx * M + pred, minlength=M * M).reshape(M, M).astype(float)
    cm = confusion_metrics(C)
    out = {k: cm[k] for k in ("accuracy", "leakage_cm", "leakage_acc", "mi_fano", "mi_plugin")}
    out["accuracy_sample"] = float((y_idx == pred).mean())
    out["guessing_entropy"] = float(_class_mean(y_idx, rank, M, n_class).mean())
    out["mi_ce"] = float(max(0.0, np.log2(M) - _class_mean(y_idx, ce, M, n_class).mean()))
    return out


def topk_curve(y_idx, rank, M, K):
    """Top-k accuracy for k = 1..K, uniform over sites. -> array [K]."""
    n_class = np.bincount(y_idx, minlength=M)
    out = np.empty(K)
    for k in range(1, K + 1):
        out[k - 1] = _class_mean(y_idx, (rank <= k).astype(float), M, n_class).mean()
    return out


def per_site(y_idx, pred, rank, ce, M):
    """Per-site versions. recall = P(guess = x | x). gain_bits = max(0, log2(M * recall)): the per-site analogue of
    leakage_acc. info_bits = log2 M - CE_x (can be below 0 when the posterior is badly wrong). mean_rank = per-site G."""
    n = np.bincount(y_idx, minlength=M)
    recall = _class_mean(y_idx, (y_idx == pred).astype(float), M, n)
    with np.errstate(divide="ignore"):
        gain = np.maximum(0.0, np.log2(M * recall))
    return {"n": n.tolist(), "recall": recall.tolist(), "gain_bits": gain.tolist(),
            "info_bits": (np.log2(M) - _class_mean(y_idx, ce, M, n)).tolist(),
            "mean_rank": _class_mean(y_idx, rank, M, n).tolist()}


def _stratified_index(y_idx, M, rng):
    """Resample the traces inside each site (the number per site stays fixed). -> index array [n]."""
    order = np.argsort(y_idx, kind="stable")
    ys = y_idx[order]
    n = np.bincount(y_idx, minlength=M)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    pick = start[ys] + np.floor(rng.random(len(ys)) * n[ys]).astype(np.int64)
    return order[pick]


def bootstrap(y_idx, pred, rank, ce, M, B=1000, seed=0, alpha=0.05):
    """Stratified bootstrap over the test traces. -> ({stat: [lo, hi]}, {stat: mean over replicates})."""
    rng = np.random.default_rng(seed)
    n_class = np.bincount(y_idx, minlength=M)
    draws = {k: np.empty(B) for k in SCALARS}
    for b in range(B):
        i = _stratified_index(y_idx, M, rng)
        s = stats_from_traces(y_idx[i], pred[i], rank[i], ce[i], M, n_class)
        for k in SCALARS:
            draws[k][b] = s[k]
    ci = {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))] for k, v in draws.items()}
    return ci, {k: float(v.mean()) for k, v in draws.items()}


def permutation_null(y_idx, pred, rank, M, n_perm=20, seed=0):
    """The same statistics when the guesses carry no information about the site (guesses and ranks are shuffled across
    traces, and the cross-entropy is that of a uniform posterior). The true leakage is 0, so whatever this gives
    is finite-sample bias. -> {stat: mean over permutations}."""
    rng = np.random.default_rng(seed)
    n_class = np.bincount(y_idx, minlength=M)
    acc = {k: [] for k in ("leakage_cm", "mi_plugin", "mi_fano", "leakage_acc", "accuracy")}
    for _ in range(n_perm):
        j = rng.permutation(len(y_idx))
        s = stats_from_traces(y_idx, pred[j], rank[j], np.full(len(y_idx), np.log2(M)), M, n_class)
        for k in acc:
            acc[k].append(s[k])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def evaluate(y, logp, classes=None, n_boot=1000, n_perm=20, seed=0, curve=True, sites=True):
    """Everything for one set of test traces. -> JSON-ready dict:
    M, n, log2M, n_per_site {min, median, max}, point {stat: value}, ci {stat: [lo, hi]} (95%), boot_mean, null, checks,
    topk (list, k = 1..M), per_site (dict of lists, in the order of `classes`), classes."""
    y_idx, lp, classes = prepare(y, logp, classes)
    M = len(classes)
    t = trace_stats(y_idx, lp)
    point = stats_from_traces(y_idx, t["pred"], t["rank"], t["ce"], M)
    n_class = np.bincount(y_idx, minlength=M)
    out = {"M": M, "n": int(len(y_idx)), "log2M": float(np.log2(M)), "classes": classes.tolist(),
           "n_per_site": {"min": int(n_class.min()), "median": float(np.median(n_class)), "max": int(n_class.max())},
           "point": point, "checks": order_checks({**point, "M": M})}
    if n_boot:
        out["ci"], out["boot_mean"] = bootstrap(y_idx, t["pred"], t["rank"], t["ce"], M, n_boot, seed)
    if n_perm:
        out["null"] = permutation_null(y_idx, t["pred"], t["rank"], M, n_perm, seed)
    if curve:
        out["topk"] = topk_curve(y_idx, t["rank"], M, M).tolist()
    if sites:
        out["per_site"] = per_site(y_idx, t["pred"], t["rank"], t["ce"], M)
    return out


# ------------------------------------------------------------------ open world (Standard model)
# X is one of the 100 monitored sites or "unmonitored" (K = 101 values, the last one is "unmonitored"). The answer set is the
# same 101 values: the guesser names a site or says "unmonitored" (openworld.answers). Maximal leakage depends on the prior only
# through its support, so it needs no base rate. The three mutual-information bounds need a prior: I set it from the base rate
# r (unmonitored visits per monitored visit), uniform among the monitored sites:
#     P(unmonitored) = r / (1 + r),   P(site i) = 1 / (100 (1 + r)) for each of the 100 sites.
# The bounds are not comparable with the 100-site closed-world numbers: the largest mutual information is now H(X) of that
# prior (not log2 100), and the answer set has one more value.
OPEN_STATS = ("leakage_cm", "accuracy", "mi_fano", "mi_ce", "mi_plugin")


def open_prior(ratio, n_sites=100):
    """Prior over the 100 sites and "unmonitored" (last entry) at base rate `ratio`, uniform among the sites."""
    return np.concatenate([np.full(n_sites, 1.0 / (n_sites * (1.0 + ratio))), [ratio / (1.0 + ratio)]])


def entropy_bits(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def fano_prior(acc, pi):
    """Fano lower bound on I(X; guess) in bits for a prior `pi` over K values and the success probability `acc` of the
    guesser under that prior: H(X) - h(Pe) - Pe log2(K - 1). Clipped at 0."""
    pe = 1.0 - acc
    return float(max(0.0, entropy_bits(pi) - h2(pe) - pe * np.log2(len(pi) - 1)))


def plugin_mi_prior(P, pi):
    """I(X; guess) in bits for the channel P[x, guess] = P(guess | x) and the prior `pi`."""
    P, pi = np.asarray(P, dtype=float), np.asarray(pi, dtype=float)
    J = P * pi[:, None]
    py = J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = J * np.log2(J / (pi[:, None] * py))
    return float(np.nansum(np.where(J > 0, t, 0.0)))


def log_w_unmonitored(ratio, n_train_monitored, n_train_unmonitored):
    """log of the weight that turns the model's posterior (learned under the training mix) into the posterior under the prior at
    `ratio`, for the class "unmonitored" relative to a site: log(ratio * n_train_monitored / n_train_unmonitored). The 100 sites
    were trained with the same number of traces each, so their weights are equal."""
    return float(np.log(ratio) + np.log(n_train_monitored) - np.log(n_train_unmonitored))


def open_trace_ce(lp_true, lp_sites, lp_unm, is_unm, ratio, n_train_monitored, n_train_unmonitored):
    """Cross-entropy in bits of each trace's true class under the Standard model's posterior moved to the prior at `ratio`.
    lp_*: natural logs of the model's probability of the true output, of the summed probability of the 100 sites and of
    "unmonitored". The posterior of the true class is q_true * w_true / (S + q_unm * w_unm), with w of a site = 1."""
    lw = log_w_unmonitored(ratio, n_train_monitored, n_train_unmonitored)
    lp_true, lp_sites, lp_unm = (np.asarray(v, dtype=np.float64) for v in (lp_true, lp_sites, lp_unm))
    num = lp_true + np.where(is_unm, lw, 0.0)
    den = np.logaddexp(lp_sites, lp_unm + lw)
    return -(num - den) / LN2


def open_stats_from(y_m, a_m, ce_m, a_u, ce_u, ratios, n_sites=100, n_site_class=None):
    """The open-world statistics of one (re)sample. y_m, a_m: true site and answer of the monitored traces (answer 100 =
    "unmonitored"); a_u: answers of the unmonitored traces; ce_m, ce_u: {ratio: per-trace cross-entropy in bits}.
    n_site_class: monitored traces per site in the original sample (stratified resamples keep it). -> dict."""
    K = n_sites + 1
    n_site_class = np.bincount(y_m, minlength=n_sites) if n_site_class is None else n_site_class
    C = np.bincount(y_m * K + a_m, minlength=K * K).reshape(K, K).astype(float)
    C[n_sites] = np.bincount(a_u, minlength=K)
    P = conditional(C)
    out = {"leakage_cm": leakage_from_conditional(P), "by_ratio": {}}
    for r in ratios:
        pi = open_prior(r, n_sites)
        ce_sites = _class_mean(y_m, ce_m[r], n_sites, n_site_class).mean()
        ce = pi[:n_sites].sum() * ce_sites + pi[n_sites] * float(np.mean(ce_u[r]))
        acc = float((pi * np.diag(P)).sum())
        out["by_ratio"][str(r)] = {"entropy": entropy_bits(pi), "accuracy": acc, "mi_fano": fano_prior(acc, pi),
                                   "mi_ce": float(max(0.0, entropy_bits(pi) - ce)), "mi_plugin": plugin_mi_prior(P, pi)}
    return out


def evaluate_open(mon, unm, t, n_train_monitored, n_train_unmonitored, ratios=(1, 100), n_sites=100, n_boot=200, n_perm=3, seed=0, alpha=0.05):
    """Open-world leakage of the Standard model at the log-odds threshold t (tau = logistic(t); t = -inf is the arg-max rule).
    mon: pred, z, y, lp_true, lp_sites, lp_unm (monitored test traces); unm: the same for the unmonitored test traces.
    -> JSON-ready dict: {"K", "log2K", "max_leakage": {point, ci, null}, "by_ratio": {r: {entropy, <stat>: {point, ci}, ...}}, "checks"}.
    The interval is a 95% bootstrap (monitored traces resampled inside each site, unmonitored traces resampled freely)."""
    from .openworld import answers
    K = n_sites + 1
    y_m = np.asarray(mon["y"]).astype(np.int64)
    a_m, a_u = answers(mon["pred"], mon["z"], t, n_sites).astype(np.int64), answers(unm["pred"], unm["z"], t, n_sites).astype(np.int64)
    ce_m = {r: open_trace_ce(mon["lp_true"], mon["lp_sites"], mon["lp_unm"], False, r, n_train_monitored, n_train_unmonitored) for r in ratios}
    ce_u = {r: open_trace_ce(unm["lp_true"], unm["lp_sites"], unm["lp_unm"], True, r, n_train_monitored, n_train_unmonitored) for r in ratios}
    point = open_stats_from(y_m, a_m, ce_m, a_u, ce_u, ratios, n_sites)
    flat = lambda d: {"leakage_cm": d["leakage_cm"], **{f"{k}@{r}": v for r, e in d["by_ratio"].items() for k, v in e.items() if k != "entropy"}}
    rng = np.random.default_rng(seed)
    n_site_class, draws = np.bincount(y_m, minlength=n_sites), []
    for _ in range(n_boot):
        i = _stratified_index(y_m, n_sites, rng)
        j = rng.integers(0, len(a_u), len(a_u))
        draws.append(flat(open_stats_from(y_m[i], a_m[i], {r: ce_m[r][i] for r in ratios}, a_u[j], {r: ce_u[r][j] for r in ratios}, ratios, n_sites, n_site_class)))
    ci = {k: [float(np.quantile([d[k] for d in draws], alpha / 2)), float(np.quantile([d[k] for d in draws], 1 - alpha / 2))] for k in draws[0]} if draws else {}
    # null: the answers carry no information about the class (shuffled across all traces); the true leakage is 0
    null = []
    all_y = np.concatenate([y_m, np.full(len(a_u), n_sites)])
    all_a = np.concatenate([a_m, a_u])
    for _ in range(n_perm):
        sh = rng.permutation(all_a)
        P = conditional(np.bincount(all_y * K + sh, minlength=K * K).reshape(K, K).astype(float))
        null.append(leakage_from_conditional(P))
    res = {"K": K, "log2K": float(np.log2(K)), "t": None if not np.isfinite(t) else float(t), "n_monitored": int(len(a_m)),
           "n_unmonitored": int(len(a_u)),
           "max_leakage": {"point": point["leakage_cm"], "ci": ci.get("leakage_cm"), "null": float(np.mean(null)) if null else None},
           "by_ratio": {}, "checks": {}}
    for r in ratios:
        p = point["by_ratio"][str(r)]
        res["by_ratio"][str(r)] = {"entropy": p["entropy"], "accuracy": p["accuracy"],
                                   **{k: {"point": p[k], "ci": ci.get(f"{k}@{r}")} for k in ("mi_fano", "mi_ce", "mi_plugin")}}
        res["checks"][str(r)] = {"fano<=plugin": bool(p["mi_fano"] <= p["mi_plugin"] + TOL),
                                 "plugin<=max_leakage": bool(p["mi_plugin"] <= point["leakage_cm"] + TOL),
                                 "mi<=entropy": bool(max(p["mi_plugin"], p["mi_ce"]) <= p["entropy"] + TOL)}
    return res
