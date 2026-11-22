import numpy as np
import torch

from df_repro.aggregate import seed_record, summarize
from df_repro.data import load_splits, split_unmonitored, stratified_split
from df_repro.model import DF
from df_repro.synthetic import make_synthetic
from df_repro.train import seed_everything


def test_monitored_split_follows_seed(tmp_path):
    make_synthetic(tmp_path / "s.npz", n_classes=5, per_class=50)       # synthetic, not real data
    a, a2, b = (load_splits(tmp_path / "s.npz", seed=s) for s in (0, 0, 1))
    default = load_splits(tmp_path / "s.npz")
    for p in a:
        assert np.array_equal(a[p][0], a2[p][0]) and np.array_equal(a[p][0], default[p][0])  # seed 0 == old default
    assert not np.array_equal(a["test"][0], b["test"][0])               # other seed -> other test set
    assert {k: len(v[0]) for k, v in b.items()} == {"train": 200, "valid": 25, "test": 25}


def test_stratified_split_seed_changes_membership_not_sizes():
    y = np.repeat(np.arange(4), 40)
    s0, s1 = stratified_split(y, seed=0), stratified_split(y, seed=1)
    assert [len(i) for i in s0] == [len(i) for i in s1] == [128, 16, 16]
    assert not np.array_equal(s0[2], s1[2])


def test_unmonitored_split_follows_seed():
    v0, t0 = split_unmonitored(1000, seed=0)
    assert np.array_equal(v0, split_unmonitored(1000)[0])               # seed 0 == old default
    v1, t1 = split_unmonitored(1000, seed=1)
    assert len(v1) == 200 and len(t1) == 800 and not set(v1) & set(t1)
    assert not np.array_equal(v0, v1)


def test_seed_everything_fixes_weights_shuffle_and_dropout():
    def draw(seed):
        seed_everything(seed)
        m = DF(n_classes=3)
        m.train()                                                       # dropout active
        out = m(torch.randn(4, 1, 5000))
        return m.classifier[-1].weight.detach().clone(), np.random.permutation(20), out.detach()
    (w0, p0, o0), (w0b, p0b, o0b), (w1, p1, _) = draw(0), draw(0), draw(1)
    assert torch.equal(w0, w0b) and np.array_equal(p0, p0b) and torch.equal(o0, o0b)
    assert not torch.equal(w0, w1) and not np.array_equal(p0, p1)


def test_aggregate_mean_std_and_selected_row():
    def rec(seed, tpr):
        ow = {"tau_selected": 0.9, "n_unmonitored_test": 1000,
              "rows": [{"tau": 0.5, "tpr": 1.0, "fpr": 0.5, "precision": {}},
                       {"tau": 0.9, "tpr": tpr, "fpr": 0.01, "precision": {"1": 0.9, "10": 0.5, "100": 0.1, "1000": 0.01}}]}
        return seed_record({"seed": seed, "test_accuracy": 0.99}, ow)
    recs = [rec(0, 0.90), rec(1, 0.92), rec(2, 0.94)]
    assert recs[0]["false_alarms"] == 10 and recs[0]["tpr"] == 0.90   # exact selected row, not the 0.5 row
    s = summarize(recs)
    assert s["tpr"]["mean"] == np.float64(0.92) or abs(s["tpr"]["mean"] - 0.92) < 1e-12
    assert abs(s["tpr"]["std"] - 0.02) < 1e-12                        # sample std (ddof=1)
