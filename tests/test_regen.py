"""Offline regeneration: saved per-trace scores must reproduce the live numbers exactly, with no weights around."""
import json

import numpy as np
import pytest
import torch

from df_repro import openworld as ow
from df_repro import regen, runlog
from df_repro import standard as st
from df_repro.data import load_npz, load_unmonitored, split_unmonitored
from df_repro.model import DF
from df_repro.synthetic import make_synthetic, make_synthetic_unmonitored

DEV = torch.device("cpu")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    make_synthetic(d / "m.npz", n_classes=100, per_class=2)                 # SYNTHETIC, 200 traces
    make_synthetic_unmonitored(d / "u.npz", n=400)
    x, y = load_npz(d / "m.npz")[:2]
    u = load_unmonitored(d / "u.npz")
    rng = np.random.default_rng(0)
    iv, it = rng.permutation(len(x))[:80], rng.permutation(len(x))[80:]
    uv, ut = split_unmonitored(len(u), seed=0)
    torch.manual_seed(0)
    return {"x": x, "y": y, "u": u, "iv": np.sort(iv), "it": np.sort(it), "uv": uv, "ut": ut}


def _threshold(world):
    torch.manual_seed(1)
    model = DF(n_classes=100).to(DEV)
    w = world
    sc = {"mon_valid": runlog.threshold_scores(model, w["x"][w["iv"]], DEV),
          "mon_test": runlog.threshold_scores(model, w["x"][w["it"]], DEV),
          "unm_valid": runlog.threshold_scores(model, w["u"][w["uv"]], DEV),
          "unm_test": runlog.threshold_scores(model, w["u"][w["ut"]], DEV)}
    sc["mon_valid"]["y"], sc["mon_test"]["y"] = w["y"][w["iv"]], w["y"][w["it"]]
    return model, sc


def test_threshold_scores_equal_live_softmax_scores_and_metrics(world):
    model, sc = _threshold(world)
    w = world
    for key, x in (("mon_test", w["x"][w["it"]]), ("unm_valid", w["u"][w["uv"]])):
        conf, pred = ow.softmax_scores(model, x, DEV)
        assert np.array_equal(sc[key]["conf"], conf) and np.array_equal(sc[key]["pred"], pred)
    cm_v, _ = ow.softmax_scores(model, w["x"][w["iv"]], DEV)
    cu_v, _ = ow.softmax_scores(model, w["u"][w["uv"]], DEV)
    cm, pm = ow.softmax_scores(model, w["x"][w["it"]], DEV)
    cu, _ = ow.softmax_scores(model, w["u"][w["ut"]], DEV)
    tau = ow.pick_tau(cm_v, cu_v, 0.05)
    live = ow.evaluate_open(cm, pm, w["y"][w["it"]], cu, ow.select_taus(tau))
    info = {"seed": 0, "exclude_overlap": False, "max_unmonitored": 0, "n_pool": 400, "target_fpr": 0.05}
    got = regen.threshold_results(sc, info)
    assert got["tau_selected"] == tau
    assert json.dumps(got["rows"]) == json.dumps(live)                   # exact (json text, so nan == nan)


def test_lse_gap_recovers_confidence_near_one(world):
    _, sc = _threshold(world)
    s = sc["mon_test"]
    # lse_gap = log((1 - conf) / conf)  ->  conf = 1 / (1 + e^lse_gap)
    assert np.allclose(1.0 / (1.0 + np.exp(s["lse_gap"].astype(np.float64))), s["conf"], atol=1e-6)


def test_standard_scores_equal_live(world):
    torch.manual_seed(2)
    model = DF(n_classes=st.N_SITES + 1).to(DEV)
    w = world
    sc = {"mon_valid": runlog.standard_scores(model, w["x"][w["iv"]], DEV),
          "mon_test": runlog.standard_scores(model, w["x"][w["it"]], DEV),
          "unm_valid": runlog.standard_scores(model, w["u"][w["uv"]], DEV),
          "unm_test": runlog.standard_scores(model, w["u"][w["ut"]], DEV)}
    y_v, y_t = w["y"][w["iv"]], w["y"][w["it"]]
    sc["mon_valid"]["y"], sc["mon_test"]["y"] = y_v, y_t
    p = {"mv": st.probs(model, w["x"][w["iv"]], DEV), "mt": st.probs(model, w["x"][w["it"]], DEV),
         "uv": st.probs(model, w["u"][w["uv"]], DEV), "ut": st.probs(model, w["u"][w["ut"]], DEV)}
    got = st.results_from_scores(sc, {})
    live_a = st.evaluate_standard(p["mt"], y_t, p["ut"])
    live_f = st.evaluate_standard_at_fpr(p["mv"], p["uv"], p["mt"], y_t, p["ut"], target=0.01)
    strip = lambda r: {k: v for k, v in r.items() if k != "counts"}
    assert strip(got["argmax"]) == live_a and strip(got["at_valid_fpr_1pct"]) == live_f
    assert got["monitored_closed_accuracy"] == float((p["mt"][:, :st.N_SITES].argmax(1) == y_t).mean())


def test_regen_runs_without_any_weights(world, tmp_path):
    _, sc = _threshold(world)
    run = tmp_path / "seed0"
    runlog.save_scores(run / "scores" / "threshold.npz", sc, seed=0, exclude_overlap=False, max_unmonitored=0,
                       n_pool=400, target_fpr=0.05)
    assert not list(tmp_path.rglob("*.pt"))                                # no weights anywhere
    res, mism = regen.regen_run(run, plot=False)
    assert not mism and (run / "regen" / "openworld" / "results.json").exists()
    assert (run / "regen" / "openworld" / "table.md").exists()
    # a stored results.json that disagrees is reported
    stored = json.loads((run / "regen" / "openworld" / "results.json").read_text())
    stored["rows"][1]["tpr"] += 1e-12
    (run / "openworld").mkdir()
    (run / "openworld" / "results.json").write_text(json.dumps(stored))
    assert any("tpr" in m for m in regen.regen_run(run, plot=False)[1])


def test_scores_roundtrip_and_manifest(world, tmp_path):
    _, sc = _threshold(world)
    m = runlog.save_scores(tmp_path / "t.npz", sc, seed=3)
    back = runlog.load_scores(tmp_path / "t.npz")
    assert all(np.array_equal(back[s][k], v) for s, f in sc.items() for k, v in f.items())
    assert m["arrays"]["mon_test__conf"]["dtype"] == "float32" and m["seed"] == 3 and "git" in m
    assert json.loads((tmp_path / "t.json").read_text())["sha256"] == m["sha256"]
