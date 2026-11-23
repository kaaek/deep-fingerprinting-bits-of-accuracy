import numpy as np
import pytest

from df_repro.data import split_unmonitored
from df_repro.standard import (UNM_CLASS, evaluate_standard, evaluate_standard_at_fpr, site_score,
                               split_pool_for_standard)


def onehot(cls, n=4):
    """Hand-made softmax rows over 3 sites + the unmonitored class (index 3 here stands in for UNM_CLASS)."""
    p = np.full((len(cls), n), 0.0)
    p[np.arange(len(cls)), cls] = 1.0
    return p


def test_pool_split_test_part_matches_threshold_method():
    tr, va, te = split_pool_for_standard(1000, seed=2)
    assert np.array_equal(te, split_unmonitored(1000, seed=2)[1])
    assert len(tr) + len(va) == 200 and len(va) == 22 and not (set(tr) | set(va)) & set(te)
    assert not set(tr) & set(va)
    assert np.array_equal(tr, split_pool_for_standard(1000, seed=2)[0])      # deterministic


def test_evaluate_standard_argmax_hand_computed(monkeypatch):
    import df_repro.standard as s
    monkeypatch.setattr(s, "UNM_CLASS", 3)
    p_mon = onehot([0, 1, 3, 2])           # third monitored trace is called unmonitored
    y_mon = np.array([0, 2, 1, 2])
    p_unm = onehot([3, 3, 0, 3, 1])        # two false alarms of five
    r = s.evaluate_standard(p_mon, y_mon, p_unm, ratios=(1, 10))
    assert r["tpr"] == 0.75 and r["fpr"] == 0.4 and r["false_alarms"] == 2
    assert r["site_recall"] == 0.5         # traces 0 and 3 get the right site
    assert r["precision"]["10"] == pytest.approx(0.75 / 4.75)


def test_site_score_is_one_minus_unmonitored_probability():
    p = np.zeros((1, 101)); p[0, :100] = 0.006; p[0, 100] = 0.4
    assert site_score(p)[0] == pytest.approx(0.6)
    assert UNM_CLASS == 100


def test_at_fpr_threshold(monkeypatch):
    import df_repro.standard as s
    monkeypatch.setattr(s, "N_SITES", 3)
    p_mon = np.array([[.9, 0, 0, .1], [.6, 0, 0, .4], [.2, 0, 0, .8]])
    p_unm = np.array([[.1, 0, 0, .9], [.5, 0, 0, .5], [.05, 0, 0, .95], [.3, 0, 0, .7]])
    r = s.evaluate_standard_at_fpr(p_mon, p_unm, p_mon, np.array([0, 0, 0]), p_unm, target=0.25, ratios=(1,))
    assert r["fpr"] <= 0.25 and r["false_alarms"] == 1 and r["tpr"] == pytest.approx(2 / 3)
