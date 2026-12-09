"""The paper's decision rule, the strict three-outcome scoring and the choice of tau, checked by hand on small cases."""
import numpy as np
import pytest

from df_repro import openworld as ow

N = 100


def test_answers_follow_the_paper_rule():
    pred = np.array([3, 3, 100, 7])
    z = np.array([5.0, 1.0, 9.0, 5.0])                 # log-odds of the winning output
    assert ow.answers(pred, z, 2.0).tolist() == [3, 100, 100, 7]       # site and above tau, below tau, unmonitored wins, site and above
    assert ow.answers(pred, z, ow.NEG).tolist() == [3, 3, 100, 7]      # tau = 0 is plain arg-max


def test_strict_scoring_three_outcomes_and_fpr():
    mon = {"pred": np.array([1, 2, 3, 100, 5]), "z": np.array([9.0, 9.0, 0.0, 9.0, 9.0]), "y": np.array([1, 1, 3, 3, 5])}
    unm = {"pred": np.array([4, 100, 6, 7]), "z": np.array([9.0, 9.0, 0.0, 9.0])}
    r = ow.rates(mon, unm, 1.0)
    # answers: right, wrong site, called unmonitored (low z), called unmonitored (arg-max unmonitored), right
    assert r["strict_tpr"] == pytest.approx(2 / 5) and r["misidentified"] == pytest.approx(1 / 5)
    assert r["called_unmonitored"] == pytest.approx(2 / 5) and r["detection"] == pytest.approx(3 / 5)
    assert r["detection"] == pytest.approx(r["strict_tpr"] + r["misidentified"])
    assert r["fpr"] == pytest.approx(2 / 4) and r["rejected"] == pytest.approx(2 / 4)


def test_pick_threshold_is_smallest_with_fpr_at_most_target():
    rng = np.random.default_rng(0)
    z = rng.normal(size=1000)
    pred = np.zeros(1000, dtype=int)
    t = ow.pick_threshold(pred, z, 0.01)
    fpr = lambda tt: float((ow.site_score(pred, z) > tt).mean())
    assert fpr(t) <= 0.01
    assert fpr(np.nextafter(t, -np.inf)) > 0.01                        # any smaller threshold breaks the cap
    # FPR and strict TPR both fall as tau rises
    mon = {"pred": pred, "z": z + 1.0, "y": pred}
    sw = ow.sweep(mon, {"pred": pred, "z": z}, np.linspace(-3, 3, 50))
    assert (np.diff(sw["fpr"]) <= 0).all() and (np.diff(sw["strict_tpr"]) <= 0).all()


def test_pick_threshold_with_ties_and_a_loose_cap():
    pred = np.zeros(100, dtype=int)
    z = np.full(100, 2.0)
    t = ow.pick_threshold(pred, z, 0.01)                               # all scores tie: the strict ">" must reject all of them
    assert (ow.site_score(pred, z) > t).mean() <= 0.01
    assert ow.pick_threshold(np.full(10, 100), np.zeros(10), 0.01) == ow.NEG   # nothing ever answers a site: tau = 0 is allowed


def test_precision_formulas():
    assert ow.strict_precision(0.5, 0.6, 0.01, 100) == pytest.approx(0.5 / (0.6 + 1.0))
    assert ow.detection_precision(0.6, 0.01, 100) == pytest.approx(0.6 / 1.6)
    assert ow.strict_precision(0.0, 0.0, 0.0, 10) != ow.strict_precision(0.0, 0.0, 0.0, 10)    # nan: no site answer at all
    t = ow.precision_table({"strict_tpr": 0.9, "detection": 0.95, "fpr": 0.01}, (1, 100))
    assert t["strict"]["1"] > t["strict"]["100"] and t["detection"]["100"] > t["strict"]["100"]


def test_tau_and_logit_round_trip_near_one():
    for tau in (0.5, 0.99, 0.9999975):
        assert ow.tau_of(ow.t_of(tau)) == pytest.approx(tau, abs=1e-12)
    assert ow.one_minus_tau(ow.t_of(0.9999975)) == pytest.approx(2.5e-6, rel=1e-6)
    assert ow.tau_of(ow.NEG) == 0.0 and ow.t_of(0.0) == ow.NEG


def test_float32_saturates_but_log_odds_do_not():
    z = np.array([20.0, 21.0, 22.0])                                   # three different confidences, all 1 - 2e-9 or closer
    assert len(set((1 / (1 + np.exp(-z))).astype(np.float32))) == 1    # float32 cannot tell them apart
    pred = np.zeros(3, dtype=int)
    assert ow.answers(pred, z, 20.5).tolist() == [100, 0, 0]            # the float64 log-odds comparison can


def test_seed_result_end_to_end_and_float32_check():
    rng = np.random.default_rng(1)

    def split(n, y_of, sharp):
        y = y_of(n)
        pred = np.where(rng.random(n) < sharp, y, rng.integers(0, 100, n)) if y.max() < 100 else rng.integers(0, 100, n)
        z = rng.normal(2, 2, n)
        return {"pred": pred.astype(np.int16), "z": z, "p_max": (1 / (1 + np.exp(-z))).astype(np.float32), "y": y}
    mon = lambda n: split(n, lambda m: rng.integers(0, 100, m), 0.9)
    unm = lambda n: split(n, lambda m: np.full(m, 100), 0.0)
    sc = {"mon_valid": mon(500), "mon_test": mon(500), "unm_valid": unm(2000), "unm_test": unm(2000)}
    res = ow.seed_result(sc)
    assert res["valid"]["fpr"] <= 0.01 and res["argmax"]["tau"] == 0.0
    assert res["operating_point"]["fpr"] >= 0 and res["operating_point"]["precision"]["strict"]["1"] >= res["operating_point"]["precision"]["strict"]["1000"]
    assert set(res["float32_check"]) >= {"changes_results", "tau_float32", "tau_float64"}
    assert len(res["roc"]["fpr"]) == len(res["roc"]["strict_tpr"]) == len(res["tuning"]["tau"])
