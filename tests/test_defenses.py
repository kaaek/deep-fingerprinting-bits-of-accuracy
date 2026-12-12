"""Defenses on SYNTHETIC data (tiny, CPU): the two simulators, the pairing, the stages, resume, results, figures and docs.
No real data, no GPU. The undefended run it builds on is made by the real pipeline with 1 epoch."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from df_repro import defended, defense_figures, defenses, defresults, figures, pipeline, walkietalkie as wt, wtfpad_approx as wp
from df_repro.data import load_npz, stratified_split
from df_repro.drift import DRIFT_AGES, FILE
from df_repro.synthetic import make_synthetic, make_synthetic_drift90, make_synthetic_time, make_synthetic_unmonitored


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    p = tmp_path_factory.mktemp("syn") / "m.npz"
    make_synthetic(p, n_classes=100, per_class=6)
    return load_npz(p)


# ------------------------------------------------------------------ Walkie-Talkie
def test_bursts_roundtrip_and_direction_parity():
    t = np.array([1, 1, -1, -1, -1, 1, -1, 0, 0], dtype=np.int8)
    b = wt.bursts(t)
    assert b.tolist() == [2, 3, 1, 1]
    assert wt.expand(b).tolist() == t[:7].tolist()
    assert wt.bursts(np.array([-1, -1, 1], dtype=np.int8)).tolist() == [0, 2, 1]      # starts incoming: an empty outgoing burst first
    assert wt.bursts(np.zeros(5, dtype=np.int8)).tolist() == []


def test_mold_is_the_burstwise_maximum_and_a_supersequence_of_both():
    a, b = np.array([3, 5, 2]), np.array([4, 1, 2, 6, 1])
    m = wt.mold(a, b)
    assert m.tolist() == [4, 5, 2, 6, 1]
    assert (m[:len(a)] >= a).all() and (m[:len(b)] >= b).all()
    assert wt.mold(a, b).tolist() == wt.mold(b, a).tolist()


def test_pairing_is_a_deterministic_matching_of_similar_sites():
    prof = np.array([[1.0, 1, 0.5], [1.1, 1, 0.5], [5, 5, 0.2], [5.2, 5, 0.2], [9, 9, 0.9], [9.1, 9, 0.9]])
    p = wt.pair_sites(prof)
    assert p.tolist() == [1, 0, 3, 2, 5, 4]
    assert wt.pair_sites(prof).tolist() == p.tolist()
    odd = wt.pair_sites(prof[:5])
    assert (odd >= 0).all() and len(odd) == 5


def test_walkie_talkie_defense(traces):
    x, y, _ = traces
    tr = stratified_split(y, seed=0)[0]
    xd, st = wt.defend(x, y, 100, tr, seed=0)
    assert xd.shape == x.shape and xd.dtype == np.int8 and set(np.unique(xd)) <= {-1, 0, 1}
    assert st["bandwidth_overhead"] >= 0 and st["latency_proxy"] >= 1.0 and 0 <= st["share_cut_at_5000"] <= 1
    assert st["bandwidth_overhead_after_cut"] <= st["bandwidth_overhead"] + 1e-12
    partner = np.array(st["partner"])
    assert (partner[partner] == np.arange(100)).all()                                       # 100 sites: a perfect matching
    # every burst of a trace that was not cut fits into the defended burst (supersequence)
    for i in np.flatnonzero((xd != 0).sum(1) < 4990)[:30]:
        bo, bd = wt.bursts(x[i]), wt.bursts(xd[i])
        assert len(bd) >= len(bo) and (bd[:len(bo)] >= bo).all()
    xd2, _ = wt.defend(x, y, 100, tr, seed=0)
    assert (xd == xd2).all()                                                                # deterministic
    assert not (xd == wt.defend(x, y, 100, tr, seed=1)[0]).all()


def test_walkie_talkie_pool(traces):
    x, y, _ = traces
    out, st = wt.defend_pool(x[:20], x[100:140], seed=0)
    assert out.shape == (20, 5000) and st["bandwidth_overhead"] >= 0


# ------------------------------------------------------------------ WTF-PAD approximation
def test_wtfpad_keeps_every_real_cell_in_order_and_only_adds_cells(traces):
    x, _, _ = traces
    xs = x[:60]
    xd, st = wp.defend(xs, seed=0)
    assert xd.shape == xs.shape and set(np.unique(xd)) <= {-1, 0, 1}
    assert st["bandwidth_overhead"] > 0 and st["latency_proxy"] == 0.0
    for r, d in zip(xs, xd):
        real, out = r[r != 0], d[d != 0]
        if len(out) < 4990:                                  # not cut: the real trace is a subsequence of the defended one
            it = iter(out.tolist())
            assert all(c in it for c in real.tolist())
            assert len(out) >= len(real)


def test_wtfpad_without_timeouts_changes_nothing_and_is_deterministic(traces):
    x, _, _ = traces
    xs = x[:30]
    same, st = wp.defend(xs, seed=0, params={"burst_p": 1e-9, "gap_inf": 1.0})
    assert (same == xs).all() and st["bandwidth_overhead"] == 0.0
    a, _ = wp.defend(xs, seed=3)
    assert (a == wp.defend(xs, seed=3)[0]).all() and not (a == wp.defend(xs, seed=4)[0]).all()
    assert (a == wp.defend(xs, seed=3, chunk=7)[0]).shape == a.shape                        # chunking only changes the draws, not the shape


def test_registry_labels_say_approximation():
    assert "approximation" in defenses.LABEL["wtfpad"].lower() and "(approx" in defenses.SHORT["wtfpad"]
    assert "approximation" in wp.__doc__.lower() and "not the real" in wp.__doc__.lower()
    with pytest.raises(ValueError):
        defenses.defend_closed("nope", np.zeros((1, 5000), dtype=np.int8), np.zeros(1), 0, [0])


# ------------------------------------------------------------------ the whole defended run
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make_synthetic(d / "m.npz", n_classes=100, per_class=10)
    make_synthetic_unmonitored(d / "u.npz", n=400)
    names = [f"synthetic-site-{c:03d}" for c in range(100)]
    for t in DRIFT_AGES:
        make_synthetic_time(d / FILE.format(tag=t), names)
    make_synthetic_drift90(d / "Drift90.npz", names)
    root = tmp_path_factory.mktemp("runs") / "v2"
    a = pipeline.parse(["--root", str(root), "--seeds", "0", "--epochs", "1", "--max-unmonitored", "400", "--device", "cpu",
                        "--npz", str(d / "m.npz"), "--open-npz", str(d / "u.npz"), "--time-dir", str(d), "--drift90", str(d / "Drift90.npz")])
    assert pipeline.run(a) == 0
    return root


def dargs(root, *extra):
    return defended.parse(["--root", str(root), "--seeds", "0", "--device", "cpu", "--open-world", *extra])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_defended_run_resume_and_outputs(run):
    watched = [run / "seed0" / "df_awf100.pt", run / "seed0" / "standard" / "df_standard.pt", run / "seed0" / "scores" / "closed.npz",
               run / "seed0" / "scores" / "standard.npz", run / "results" / "summary.json", run / "report" / "full-report.md"]
    before = {p: sha(p) for p in watched}
    a = dargs(run)
    assert a.epochs == 1 and a.max_unmonitored == 400                                       # taken over from the undefended run_config.json
    assert defended.run(a) == 0
    log = (run / "defended" / "pipeline.log").read_text()
    for d in defenses.NAMES:
        for stage in ("defend", "train-closed", "score-closed", "train-standard", "score-standard"):
            assert f"done  {stage}-{d}-0" in log
    assert "done  report" in log
    assert {p: sha(p) for p in watched} == before                                           # the undefended files are never touched
    rep = run / "defended" / "report"
    assert not defense_figures.missing_files(rep / "figures", True)
    assert (rep / "unfilled.txt").read_text() == ""
    md = (rep / "defenses.md").read_text()
    assert "{{" not in md and "| not run" not in md and "approximation" in md
    res = json.loads((run / "defended" / "results" / "defended.json").read_text())
    for d in defenses.NAMES:
        e = res["by_defense"][d]
        assert 0 <= e["overhead"]["bandwidth_overhead"]["mean"] and e["is_approximation"] == (d == "wtfpad")
        for att in ("adaptive", "naive"):
            c = e["closed"][att]
            assert 0 <= c["point"]["accuracy"]["mean"] <= 1 and all(c["orders_hold_in_all_seeds"].values())
            assert c["point"]["leakage_cm"]["mean"] <= c["log2M"] + 1e-9
            assert 0 <= e["open"][att]["rates"]["fpr"]["mean"] <= 1
    assert defresults.verify(res) == []
    # resume: every stage is skipped and nothing is rewritten
    stamp = (run / "defended" / "wtfpad" / "seed0" / "scores" / "closed.npz").stat().st_mtime_ns
    assert defended.run(dargs(run)) == 0
    assert "skip train-closed-wtfpad-0" in (run / "defended" / "pipeline.log").read_text()
    assert (run / "defended" / "wtfpad" / "seed0" / "scores" / "closed.npz").stat().st_mtime_ns == stamp


def test_the_defended_stages_are_deterministic(run):
    st = [json.loads((run / "defended" / d / "seed0" / "defense_stats.json").read_text()) for d in defenses.NAMES]
    assert all(len(s["defended_test_sha256"]) == 64 for s in st)
    assert st[0]["is_approximation"] and not st[1]["is_approximation"] and st[0]["wtfpad_params"] == wp.PARAMS


def test_defended_gate_and_settings(run, tmp_path):
    rep = run / "defended" / "report" / "figures"
    victim = rep / "figd2_leakage_chain.pdf"
    data = victim.read_bytes()
    victim.unlink()
    try:
        with pytest.raises(pipeline.Fail) as e:
            defended.finish(run, dargs(run), lambda m: None)
        assert e.value.code == 3 and "figd2_leakage_chain.pdf" in str(e.value)
    finally:
        victim.write_bytes(data)
    with pytest.raises(pipeline.Fail) as e2:
        defended.run(dargs(run, "--epochs", "2"))
    assert e2.value.code == 2
    with pytest.raises(pipeline.Fail) as e3:                                                # not an undefended root: weights are missing
        defended.run(defended.parse(["--root", str(tmp_path / "nothing"), "--seeds", "0", "--device", "cpu"]))
    assert e3.value.code == 2


def test_the_undefended_pipeline_is_unchanged_by_the_defended_one():
    a = pipeline.parse(["--root", "x", "--device", "cpu"])
    names = [n for n, _, _ in pipeline.stage_list("x", [0], a)]
    assert names == ["train-closed-0", "train-standard-0", "score-closed-0", "score-standard-0", "report"]
    assert len(figures.FIGURES) == 16
