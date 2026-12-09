"""Leakage study on synthetic saved scores: layout, orders, open-world part. No GPU, no dataset."""
import json

import numpy as np
import pytest

from df_repro import leakage as lk, leakstudy
import synth_scores


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return synth_scores.make_run_root(tmp_path_factory.mktemp("runs"), seeds=(0, 1))


@pytest.fixture(scope="module")
def res(root):
    return leakstudy.analyze(root, [0, 1], n_boot=20, n_perm=2, open_boot=20)


def test_closed_world_layout_and_orders(res):
    assert set(res["settings"]) == set(leakstudy.ORDER)
    for k, e in res["settings"].items():
        assert all(e["orders_hold_in_all_seeds"].values()), k
        assert 0 <= e["point"]["leakage_cm"]["mean"] <= e["log2M"] + 1e-9
        assert len(e["topk"]) == e["M"]
    assert res["settings"]["closed"]["M"] == 100
    assert res["settings"]["drift90_superior"]["M"] == 57                 # only the sites present in the set
    leak = [res["settings"][a]["point"]["leakage_cm"]["mean"] for a in ("closed", "10d", "6w")]
    assert leak[0] > leak[1] > leak[2]                                     # weaker scores leak less
    assert "\"per_site\":" not in json.dumps(res["settings"]["closed"])        # the per-site leakage view is dropped
    json.dumps(res)


def test_open_world_part(res):
    o = res["open_world"]
    assert o["K"] == 101 and o["ratios"] == [1, 100]
    assert 0 <= o["max_leakage"]["point"]["mean"] <= o["log2K"] + 1e-9
    for q in ("1", "100"):
        e = o["by_ratio"][q]
        assert all(o["orders_hold_in_all_seeds"][q].values())
        assert 0 <= e["mi_plugin"]["point"]["mean"] <= e["entropy"] + 1e-9
    assert o["by_ratio"]["100"]["entropy"] < o["by_ratio"]["1"]["entropy"]  # most mass on "unmonitored" at 100:1
    assert leakstudy.verify(res, "/nonexistent") == []


def test_open_prior_is_uniform_among_sites():
    for r in (1, 10, 100):
        pi = lk.open_prior(r)
        assert pi.sum() == pytest.approx(1.0) and pi[100] == pytest.approx(r / (1 + r))
        assert np.allclose(pi[:100], pi[0])


def test_max_leakage_ignores_the_prior():
    # a perfect guesser leaks log2 K whatever the prior; maximal leakage uses only the confusion matrix
    P = np.eye(101)
    assert lk.leakage_from_conditional(P) == pytest.approx(np.log2(101))
    assert lk.plugin_mi_prior(P, lk.open_prior(1)) == pytest.approx(lk.entropy_bits(lk.open_prior(1)))
    assert lk.plugin_mi_prior(P, lk.open_prior(100)) == pytest.approx(lk.entropy_bits(lk.open_prior(100)))
