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
