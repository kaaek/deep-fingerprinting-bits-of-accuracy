"""Leakage engine: sanity checks on synthetic scores (no GPU, no dataset)."""
import numpy as np
import pytest

from df_repro import leakage as lk


def make_scores(n_per, M, sharp, seed=0, K=None):
    """Softmax scores with a tunable strength: `sharp` = 0 is uniform noise, a large value is nearly one-hot on the true site."""
    rng = np.random.default_rng(seed)
    K = K or M
    y = np.repeat(np.arange(M), n_per)
    logits = rng.normal(size=(len(y), K))
    logits[np.arange(len(y)), y] += sharp
    return y, lk.log_softmax(logits)


def test_h2_and_fano_edges():
    assert lk.h2(0.0) == 0 and lk.h2(1.0) == 0 and lk.h2(0.5) == pytest.approx(1.0)
    assert lk.fano_bound(1.0, 100) == pytest.approx(np.log2(100))
    assert lk.fano_bound(0.01, 100) == 0.0                      # chance level: the bound is clipped at 0
    assert lk.fano_bound(0.995, 100) == pytest.approx(6.644 - 0.0457 - 0.005 * 6.629, abs=0.01)


def test_perfect_scores_give_log2_m():
    M = 20
    y, lp = make_scores(30, M, sharp=60)
    r = lk.evaluate(y, lp, n_boot=20, n_perm=2)
    for k in ("leakage_cm", "leakage_acc", "mi_fano", "mi_ce", "mi_plugin"):
        assert r["point"][k] == pytest.approx(np.log2(M), abs=1e-6), k
    assert r["point"]["guessing_entropy"] == pytest.approx(1.0)
    assert r["topk"][0] == pytest.approx(1.0)


def test_chance_scores_give_about_zero():
    M = 20
    y, lp = make_scores(2000, M, sharp=0.0)
    r = lk.evaluate(y, lp, n_boot=50, n_perm=3)
    p = r["point"]
    assert p["accuracy"] == pytest.approx(1 / M, abs=0.01)
    assert p["leakage_acc"] < 0.1 and p["mi_fano"] < 0.1 and p["mi_plugin"] < 0.05
    assert p["mi_ce"] < 0.1                                     # a noisy posterior is worse than uniform: bound clipped near 0
    assert p["leakage_cm"] < 0.35                               # the max over sites is biased up a little
    assert p["guessing_entropy"] == pytest.approx((M + 1) / 2, rel=0.05)


def test_all_values_within_zero_and_log2m():
    for sharp in (0.0, 1.0, 2.5, 4.0, 8.0):
        M = 15
        y, lp = make_scores(80, M, sharp, seed=int(sharp * 10))
        r = lk.evaluate(y, lp, n_boot=30, n_perm=2)
        for k in ("accuracy", "leakage_cm", "leakage_acc", "mi_fano", "mi_ce", "mi_plugin"):
            hi = 1.0 if k == "accuracy" else r["log2M"]
            assert -1e-9 <= r["point"][k] <= hi + 1e-9, (sharp, k)
        assert 1 <= r["point"]["guessing_entropy"] <= M
        assert all(0 <= v <= 1 + 1e-9 for v in r["topk"]) and r["topk"][-1] == pytest.approx(1.0)
        assert np.all(np.diff(r["topk"]) >= -1e-12)


def test_exact_orderings_hold_for_any_confusion_matrix():
    rng = np.random.default_rng(3)
    for _ in range(200):
        M = int(rng.integers(2, 30))
        C = rng.integers(0, 40, size=(M, M)) + np.eye(M, dtype=int) * int(rng.integers(0, 80))
        if (C.sum(1) == 0).any():
            continue
        m = lk.confusion_metrics(C)
        assert all(lk.order_checks(m).values()), (m, lk.order_checks(m))


def test_plugin_is_not_below_leakage_acc_in_general():
    """A permutation channel: X is always called pi(X). Accuracy 0, yet X_hat reveals X exactly. This is why
    mi_plugin <= leakage_acc is not an identity."""
    M = 10
    C = np.zeros((M, M))
    C[np.arange(M), (np.arange(M) + 1) % M] = 50
    m = lk.confusion_metrics(C)
    assert m["accuracy"] == 0 and m["leakage_acc"] == 0
    assert m["mi_plugin"] == pytest.approx(np.log2(M)) and m["leakage_cm"] == pytest.approx(np.log2(M))
    assert all(lk.order_checks(m).values())                    # the exact orderings still hold


def test_leakage_matches_closed_form_for_symmetric_channel():
    """M sites, the guess is right with probability a and otherwise uniform over the others: L = log2(M * a + (M-1)*(1-a)/(M-1)*...)."""
    M, a = 8, 0.7
    P = np.full((M, M), (1 - a) / (M - 1))
    np.fill_diagonal(P, a)
    # every column maximum is a, so L = log2(M a); I = log2 M - h(a) - (1-a) log2(M-1)
    assert lk.leakage_from_conditional(P) == pytest.approx(np.log2(M * a))
    assert lk.plugin_mi(P) == pytest.approx(np.log2(M) - lk.h2(a) - (1 - a) * np.log2(M - 1))
    assert lk.fano_bound(a, M) == pytest.approx(lk.plugin_mi(P))       # Fano is tight for this channel


def test_cross_entropy_bound_is_below_truth_for_a_known_channel():
    """Scores are the exact posterior of a known channel, so CE = H(X|Y) and the bound is I(X;Y) itself."""
    rng = np.random.default_rng(5)
    M, n = 6, 60000
    y = rng.integers(0, M, n)
    mu = 2.0                                          # channel: Y = mu * onehot(X) + N(0, I), so p(x|y) = softmax(mu * y)
    obs = rng.normal(size=(n, M))
    obs[np.arange(n), y] += mu
    lp = lk.log_softmax(mu * obs)                     # exact posterior: log p(x|obs) = mu * obs_x - const
    r = lk.evaluate(y, lp, n_boot=0, n_perm=0, curve=False, sites=False)
    # Monte Carlo value of I(X;Y) = log2 M - E[-log2 p(x|y)] equals mi_ce here (no calibration error)
    ce = -lp[np.arange(n), y].mean() / np.log(2)
    assert r["point"]["mi_ce"] == pytest.approx(np.log2(M) - ce, abs=5e-3)   # sample vs per-site-weighted mean
    assert r["point"]["mi_ce"] >= r["point"]["mi_fano"] - 0.02     # not an identity, but true here: the posterior is exact
    assert r["point"]["mi_ce"] <= np.log2(M)


def test_miscalibrated_scores_weaken_the_ce_bound_but_not_the_accuracy_bounds():
    M = 12
    y, lp = make_scores(200, M, sharp=5.0)
    flat = lk.log_softmax(lp * 0.2)                  # same ranking, a flatter softmax
    a = lk.evaluate(y, lp, n_boot=0, n_perm=0, curve=False, sites=False)["point"]
    b = lk.evaluate(y, flat, n_boot=0, n_perm=0, curve=False, sites=False)["point"]
    assert a["accuracy"] == b["accuracy"] and a["leakage_cm"] == b["leakage_cm"]
    assert b["mi_ce"] < a["mi_ce"]


def test_support_restriction_and_nonuniform_counts():
    M_out, M = 10, 4
    rng = np.random.default_rng(1)
    y = rng.choice([1, 3, 5, 7], size=500, p=[0.1, 0.2, 0.3, 0.4])      # unequal counts, 4 sites out of 10 outputs
    logits = rng.normal(size=(500, M_out))
    logits[np.arange(500), y] += 6
    r = lk.evaluate(y, lk.log_softmax(logits), n_boot=10, n_perm=2)
    assert r["M"] == M and r["classes"] == [1, 3, 5, 7] and len(r["topk"]) == M
    assert r["point"]["leakage_cm"] <= np.log2(M) + 1e-9


def test_bootstrap_interval_contains_point_and_shrinks_with_n():
    M = 10
    widths = []
    for n_per in (30, 300):
        y, lp = make_scores(n_per, M, sharp=3.0, seed=2)
        r = lk.evaluate(y, lp, n_boot=200, n_perm=2, curve=False, sites=False)
        for k in ("accuracy", "mi_plugin", "mi_ce", "leakage_cm"):
            lo, hi = r["ci"][k]
            assert lo - 0.02 <= r["point"][k] <= hi + 0.02, k
        widths.append(r["ci"]["accuracy"][1] - r["ci"]["accuracy"][0])
    assert widths[1] < widths[0]


def test_max_leakage_is_biased_up_on_small_samples():
    M = 30
    y, lp = make_scores(5, M, sharp=0.0, seed=4)         # chance scores, only 5 traces per site
    r = lk.evaluate(y, lp, n_boot=0, n_perm=10, curve=False, sites=False)
    assert r["null"]["leakage_cm"] > r["null"]["leakage_acc"] + 0.3
    assert r["null"]["mi_plugin"] > 0.3                    # plug-in MI is positive on noise


def test_per_site_values_average_to_the_global_ones():
    M = 8
    y, lp = make_scores(100, M, sharp=2.0, seed=6)
    r = lk.evaluate(y, lp, n_boot=0, n_perm=0)
    ps = r["per_site"]
    assert np.mean(ps["recall"]) == pytest.approx(r["point"]["accuracy"])
    assert np.mean(ps["mean_rank"]) == pytest.approx(r["point"]["guessing_entropy"])
    assert max(0, np.mean(ps["info_bits"])) == pytest.approx(r["point"]["mi_ce"])
    assert all(0 <= g <= r["log2M"] + 1e-9 for g in ps["gain_bits"])
