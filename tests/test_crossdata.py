"""Cross-dataset test: loading, site mapping, scores and regeneration. All data here is synthetic."""
import json

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from df_repro import crossdata as cd
from df_repro import runlog
from df_repro.model import DF
from df_repro.report import sec_crossdata

CLASSES = np.array([f"synthetic-site-{c:03d}" for c in range(5)])


@pytest.fixture
def fake_drift90(tmp_path):
    """SYNTHETIC file with the layout of Drift90.npz: urls <U, X int8, y int16 indexes into urls."""
    rng = np.random.default_rng(0)
    urls = np.array(["WWW.Synthetic-Site-001/", "other.example", "synthetic-site-003", "synthetic-site-004", "unused.example"])
    x_sup = rng.choice([-1, 0, 1], size=(8, 5000)).astype(np.int8)
    x_inf = rng.choice([-1, 0, 1], size=(4, 5000)).astype(np.int8)
    np.savez(tmp_path / "d.npz", urls=urls, X_superior=x_sup, y_superior=np.array([0, 0, 1, 2, 2, 2, 3, 1], dtype=np.int16),
             X_inferior=x_inf, y_inferior=np.array([2, 0, 1, 2], dtype=np.int16))
    return tmp_path / "d.npz", x_sup, x_inf


def test_load_drift90_maps_and_drops_sites(fake_drift90):
    path, x_sup, x_inf = fake_drift90
    data, info = cd.load_drift90(path, CLASSES)
    x, y = data["superior"]
    assert x.dtype == np.int8 and x.shape == (6, 5000)                # the two traces of "other.example" are dropped
    assert y.tolist() == [1, 1, 3, 3, 3, 4]
    assert np.array_equal(x[0], x_sup[0]) and np.array_equal(x[2], x_sup[3])   # order and values are kept
    assert info["shared"] == [1, 3, 4] and info["n_sites_shared"] == 3
    assert info["shared_names"] == ["synthetic-site-001", "synthetic-site-003", "synthetic-site-004"]
    assert info["n_sites_drift90"] == 4                                # urls 0, 1, 2 and 3 are used, url 4 is not
    assert info["n_in_file"] == {"superior": 8, "inferior": 4}
    assert info["n_traces"] == {"superior": 6, "inferior": 3}
    assert data["inferior"][1].tolist() == [3, 1, 3]                   # superior and inferior stay two separate sets


def test_load_drift90_does_not_need_pickle(fake_drift90):
    path, _, _ = fake_drift90
    with np.load(path, allow_pickle=False) as z:                       # the same call the loader makes
        assert z["urls"].dtype.kind == "U"


def test_shared_predictions_only_use_shared_logits():
    torch.manual_seed(0)
    model = DF(n_classes=100)
    x = np.random.default_rng(1).choice([-1, 0, 1], size=(7, 5000)).astype(np.int8)
    shared = [3, 40, 41, 99]
    got = cd.shared_predictions(model, x, torch.device("cpu"), shared, batch_size=3)
    with torch.no_grad():
        logits = model.eval()(torch.from_numpy(x).float().unsqueeze(1))
    assert set(got.tolist()) <= set(shared)
    assert got.tolist() == [shared[i] for i in logits[:, shared].argmax(1).tolist()]


def test_set_row_hand_computed():
    sc = {"conf": np.array([0.9, 0.4, 0.99, 0.2], dtype=np.float32), "pred": np.array([1, 7, 3, 3]),
          "pred_shared": np.array([1, 1, 3, 1]), "y": np.array([1, 1, 3, 1])}
    r = cd.set_row(sc, 0.5, [1, 3])
    assert r["closed_accuracy"] == 0.5 and r["accuracy_shared_logits"] == 1.0
    assert r["pred_outside_drift90"] == 0.25                           # one trace was called site 7, not in the shared list
    assert r["site_recall_at_tau"] == 0.5                              # traces 0 and 2 are right and above tau
    assert r["mean_max_softmax"] == pytest.approx(np.mean([0.9, 0.4, 0.99, 0.2]), abs=1e-6)
    assert r["per_site"] == [{"n": 3, "accuracy": pytest.approx(1 / 3)}, {"n": 1, "accuracy": 1.0}]


def _scores(seed):
    rng = np.random.default_rng(seed)
    out = {}
    for name, n in (("superior", 30), ("inferior", 12)):
        y = rng.choice([1, 3, 4], size=n)
        pred = np.where(rng.random(n) < 0.3, y, rng.integers(0, 5, size=n))
        out[name] = {"conf": rng.random(n).astype(np.float32), "pred": pred, "y": y,
                     "pred_shared": np.where(rng.random(n) < 0.5, y, 1)}
    return out


def test_saved_scores_rebuild_the_same_record_and_result(tmp_path):
    shared = [1, 3, 4]
    live = {str(s): cd.seed_record(_scores(s), 0.7, 0.99, shared) for s in (0, 1)}
    for s in (0, 1):                                                   # save, load back, recompute (what regen does)
        runlog.save_scores(tmp_path / f"s{s}.npz", _scores(s), seed=s)
        back = runlog.load_scores(tmp_path / f"s{s}.npz")
        assert json.dumps(cd.seed_record(back, 0.7, 0.99, shared)) == json.dumps(live[str(s)])
    info = {"source": "d.npz", "n_sites_drift90": 4, "n_sites_shared": 3, "shared_names": ["a", "b", "c"],
            "n_in_file": {"superior": 40, "inferior": 20}, "n_traces": {"superior": 30, "inferior": 12}}
    res = cd.build_result(info, live)
    acc = [live[s]["sets"]["superior"]["closed_accuracy"] for s in live]
    assert res["summary"]["sets"]["superior"]["closed_accuracy"]["mean"] == pytest.approx(np.mean(acc))
    assert len(res["summary"]["per_site"]["inferior"]) == 3
    assert json.loads(json.dumps(res)) == res                          # plain JSON types only


def test_report_section_without_and_with_results(tmp_path):
    assert "not been run" in sec_crossdata({"crossdata": None, "drift": None}, tmp_path)
    shared = [1, 3, 4]
    per = {str(s): cd.seed_record(_scores(s), 0.7, 0.99, shared) for s in (0, 1, 2)}
    info = {"source": "d.npz", "n_sites_drift90": 4, "n_sites_shared": 3, "shared_names": ["a", "b", "c"],
            "n_in_file": {"superior": 40, "inferior": 20}, "n_traces": {"superior": 30, "inferior": 12}}
    html = sec_crossdata({"crossdata": cd.build_result(info, per), "drift": None}, tmp_path / "fig")
    assert 'src="figures/crossdata_accuracy.png"' in html and "Drift90 superior, 100 classes" in html
    assert (tmp_path / "fig" / "crossdata_accuracy.png").exists() and (tmp_path / "fig" / "crossdata_accuracy.pdf").exists()
