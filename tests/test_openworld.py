import numpy as np
import pytest
import torch

from df_repro.data import (INPUT_LEN, UNMONITORED, load_unmonitored, normalize_site,
                          overlapping_sites, split_unmonitored)
from df_repro.model import DF
from df_repro.openworld import (counts, decide, evaluate_open, pick_tau, precision_at_ratio,
                                rates, select_taus, softmax_scores, table_markdown)
from df_repro.synthetic import make_synthetic_unmonitored

# Hand-made example: 4 monitored and 5 unmonitored traces (all numbers are made up).
CONF_M = np.array([0.9, 0.6, 0.3, 0.95])
PRED_M = np.array([0, 1, 2, 3])
Y_M = np.array([0, 2, 2, 0])
CONF_U = np.array([0.8, 0.2, 0.4, 0.1, 0.55])


def test_decide_rejects_low_confidence():
    assert list(decide(CONF_M, PRED_M, 0.5)) == [0, 1, UNMONITORED, 3]


def test_counts_and_rates_hand_computed():
    c = counts(0.5, CONF_M, PRED_M, Y_M, CONF_U)
    # monitored flagged at tau .5: 0.9, 0.6, 0.95 -> TP 3, FN 1; right site only for the first
    # unmonitored flagged: 0.8, 0.55 -> FP 2, TN 3
    assert c == {"tp": 3, "fn": 1, "fp": 2, "tn": 3, "site_ok": 1}
    r = rates(c)
    assert r == pytest.approx({"tpr": 0.75, "fpr": 0.4, "site_recall": 0.25})


def test_precision_at_ratio_hand_computed():
    assert precision_at_ratio(0.75, 0.4, 1) == pytest.approx(0.75 / 1.15)
    assert precision_at_ratio(0.75, 0.4, 10) == pytest.approx(0.75 / 4.75)
    assert precision_at_ratio(0.95, 0.01, 100) == pytest.approx(0.95 / 1.95)   # docs example
    assert np.isnan(precision_at_ratio(0.0, 0.0, 10))


def test_tau_zero_is_closed_world_and_evaluate_rows():
    rows = evaluate_open(CONF_M, PRED_M, Y_M, CONF_U, taus=(0.0, 0.5), ratios=(1, 10))
    assert rows[0]["tpr"] == 1.0 and rows[0]["fpr"] == 1.0   # tau 0 flags everything
    assert rows[1]["precision"]["10"] == pytest.approx(0.75 / 4.75)


def test_pick_tau_meets_target_fpr():
    tau = pick_tau(CONF_M, CONF_U, target_fpr=0.4)
    assert tau == pytest.approx(0.55) and (CONF_U >= tau).mean() <= 0.4
    assert (CONF_U >= 0.4).mean() > 0.4          # the next lower candidate would break the target


def test_unmonitored_loader_and_pipeline_on_synthetic(tmp_path):
    make_synthetic_unmonitored(tmp_path / "u.npz", n=40)       # synthetic, not real data
    x = load_unmonitored(tmp_path / "u.npz", max_traces=0)
    assert x.shape == (40, INPUT_LEN) and x.dtype == np.int8 and set(np.unique(x)) <= {-1, 0, 1}
    sub = load_unmonitored(tmp_path / "u.npz", max_traces=10, chunk=7)   # subsample across chunks
    assert sub.shape == (10, INPUT_LEN)
    i_val, i_test = split_unmonitored(40)
    assert len(i_val) == 8 and not set(i_val) & set(i_test)
    torch.manual_seed(0)
    conf, pred = softmax_scores(DF(n_classes=5), x[:8], "cpu")  # untrained model: shapes only
    assert conf.shape == pred.shape == (8,) and ((conf > 0) & (conf <= 1)).all()


def test_exact_selected_tau_is_evaluated_and_printed():
    tau = 0.9999992847
    taus = select_taus(tau)
    assert tau in taus                      # not rounded to 6 digits
    rows = evaluate_open(CONF_M, PRED_M, Y_M, CONF_U, taus=taus, ratios=(1,))
    assert any(r["tau"] == tau for r in rows)
    assert "0.9999992847" in table_markdown(rows, ratios=(1,))


def test_overlap_mask_normalizes_names():
    assert normalize_site(" HTTPS://WWW.Google.com/ ") == "google.com"
    mask = overlapping_sites(["google.com", "www.GitHub.com", "example.org"], ["github.com", "google.com"])
    assert mask.tolist() == [True, True, False]
