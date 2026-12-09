"""Per-site error analysis. All scores here are SYNTHETIC (invented for the tests); no real data is read."""
import json

import numpy as np
import pytest

from df_repro import persite as ps
from df_repro import runlog


def test_confusion_and_prf_by_hand():
    y = np.array([0, 0, 0, 1, 1, 2])
    pred = np.array([0, 0, 1, 1, 1, 0])
    cm = ps.confusion(y, pred, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    rec, prec, f1 = ps.prf(cm)
    assert rec.tolist() == pytest.approx([2 / 3, 1.0, 0.0])
    assert prec.tolist() == pytest.approx([2 / 3, 2 / 3, np.nan], nan_ok=True)     # site 2 is never predicted
    assert f1[0] == pytest.approx(2 / 3) and f1[1] == pytest.approx(0.8) and np.isnan(f1[2])


def test_site_with_no_traces_has_nan_recall_and_zero_f1_when_both_zero():
    cm = np.array([[0, 0], [1, 0]])             # site 0: no traces and never right; site 1: all wrong
    rec, prec, f1 = ps.prf(cm)
    assert np.isnan(rec[0]) and rec[1] == 0 and prec[0] == 0 or np.isnan(prec[0])
    assert f1[1] == 0.0 or np.isnan(f1[1])


def test_top_confused_pairs_and_ties():
    cm = np.array([[9, 3, 0], [1, 8, 3], [0, 0, 10]])
    assert ps.top_confused(cm, 5) == [(0, 1, 3), (1, 2, 3), (1, 0, 1)]     # tie: lower index first; zeros are left out
    assert ps.top_confused(np.eye(3, dtype=int) * 4) == []


def test_worst_sites_and_share():
    e = np.array([0, 5, 1, 5, 2])
    assert ps.worst_sites(e, 3) == [1, 3, 4]
    assert ps.top_share(e, 2) == pytest.approx(10 / 13)
    assert np.isnan(ps.top_share(np.zeros(4), 2))


def test_even_share_bounds():
    assert ps.even_share(1, 5, np.ones(100)) == 1.0                         # one error always sits in the worst site
    s = ps.even_share(300, 5, np.ones(100))
    assert 0.05 < s < 0.12                                                  # a little above 5%, far below 1
    assert ps.even_share(300, 5, np.ones(100)) == s                         # fixed seed: repeatable
    assert np.isnan(ps.even_share(0, 5, np.ones(10)))


def test_rank_and_spearman():
    assert ps.rank([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert ps.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ps.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(ps.spearman([1, 1, 1], [1, 2, 3]))


def test_stability_counts_shared_worst_sites():
    base = np.zeros(20)
    a, b, c = base.copy(), base.copy(), base.copy()
    a[[1, 2, 3]], b[[1, 2, 9]], c[[1, 8, 9]] = 5, 5, 5
    st = ps.stability({0: a, 1: b, 2: c}, k=3)
    assert [p["overlap"] for p in st["pairs"]] == [2, 1, 2] and st["in_all_seeds"] == [1]
    assert st["chance_overlap"] == pytest.approx(9 / 20)


def test_mean_std_ignores_nan():
    m = ps.mean_std([1.0, 3.0, np.nan])
    assert m["mean"] == 2.0 and m["std"] == pytest.approx(np.sqrt(2))


# ---------------------------------------------------------------- end to end on synthetic score files
def _logp(y, pred):
    """Log-softmax that puts almost all mass on `pred`."""
    z = np.zeros((len(y), 100))
    z[np.arange(len(y)), pred] = 20.0
    z -= np.log(np.exp(z).sum(1, keepdims=True))
    return z.astype(np.float32)


def fake_seed(rng, weak_site=7, per_site=40):
    """Closed-world scores that are perfect except on `weak_site` (30% of its traces are called site 8), and drift sets in
    which site 11 falls from 2 weeks on."""
    y = np.repeat(np.arange(100), per_site)
    pred = y.copy()
    pred[(y == weak_site) & (rng.random(len(y)) < 0.3)] = 8
    out = {"closed": {"y": y, "logp": _logp(y, pred)}}
    for a in ("10d", "2w", "4w", "6w"):
        yd = np.repeat(np.arange(100), 20)
        pd_ = yd.copy()
        if a != "10d":
            pd_[yd == 11] = 5
        out[a] = {"y": yd, "logp": _logp(yd, pd_)}
    return out


@pytest.fixture
def fake_runs(tmp_path):
    rng = np.random.default_rng(0)
    for s in (0, 1, 2):
        runlog.save_scores(tmp_path / f"seed{s}" / "scores" / "closed.npz", fake_seed(rng), seed=s)
    return tmp_path


def test_analyze_finds_the_planted_weak_site(fake_runs):
    res = ps.analyze(fake_runs)
    c = res["closed"]
    assert c["worst"][0]["site"] == 7 and c["pairs"][0]["true"] == 7 and c["pairs"][0]["pred"] == 8
    assert c["summary"]["top5_share"]["mean"] == pytest.approx(1.0)       # every error is on one site
    assert c["summary"]["top5_share"]["mean"] > c["summary"]["even_top5"]["mean"] + 0.2
    assert 7 in c["stability"]["in_all_seeds"]
    assert c["sites"]["recall"]["mean"][7] == pytest.approx(0.7, abs=0.15) and c["sites"]["recall"]["mean"][0] > 0.99
    assert c["sites"]["precision"]["mean"][8] < 1.0
    assert "open" not in res                                               # no open-world per-site analysis any more


def test_analyze_drift_finds_the_site_that_falls(fake_runs):
    dr = ps.analyze(fake_runs)["drift"]
    assert dr["ages"] == ["10d", "2w", "4w", "6w"] and dr["by_age"]["10d"]["summary"]["errors"]["mean"] == 0
    assert dr["by_age"]["2w"]["worst"][0]["site"] == 11 and dr["by_age"]["2w"]["worst"][0]["drop"] == pytest.approx(1.0, abs=0.05)
    assert dr["first_below_weak"]["sites_by_age"]["2w"] == [11] and len(dr["first_below_weak"]["never"]) == 99
    assert dr["by_age"]["6w"]["summary"]["top5_share"]["mean"] == 1.0


def test_verify_detects_a_changed_stored_number(fake_runs):
    res = ps.analyze(fake_runs)
    for s in (0, 1, 2):
        acc = res["closed"]["per_seed"][s]["accuracy"]
        (fake_runs / f"seed{s}" / "metrics.json").write_text(json.dumps({"test_accuracy": acc}))
    assert ps.verify(res, fake_runs) == []
    (fake_runs / "seed1" / "metrics.json").write_text(json.dumps({"test_accuracy": 0.5}))
    assert len(ps.verify(res, fake_runs)) == 1


def test_write_gives_valid_json_without_nan(fake_runs, tmp_path):
    res = ps.analyze(fake_runs)
    out = tmp_path / "persite.json"
    ps.write(res, out, tmp_path / "cm.npy")
    text = out.read_text()
    assert "NaN" not in text and "confusion_mean" not in text
    assert json.loads(text)["closed"]["worst"][0]["site"] == 7
    assert np.load(tmp_path / "cm.npy").shape == (100, 100)
    assert "confusion_mean" in res["closed"]                      # write() leaves its input intact


def test_share_curve_hand_computed():
    errors = {0: np.array([6, 3, 1, 0]), 1: np.array([2, 2, 2, 2])}
    cur = ps.share_curve(errors, {0: np.ones(4), 1: np.ones(4)}, ks=(1, 4))
    assert cur["share"] == pytest.approx([(0.6 + 0.25) / 2, 1.0]) and cur["even"][1] == pytest.approx(1.0)
    assert 0.25 < cur["even"][0] < 0.6
