import numpy as np
import pytest

from df_repro.drift import AGES, drift_row, load_time_file, mean_std
from df_repro.synthetic import make_synthetic


def test_load_time_file_keeps_only_monitored_sites(tmp_path):
    make_synthetic(tmp_path / "t.npz", n_classes=5, per_class=6)          # synthetic, not real data
    classes = np.array(["synthetic-site-001", "synthetic-site-003", "other-site"])
    x, y = load_time_file(tmp_path / "t.npz", classes, chunk=7)           # chunk not a multiple of 6: exercises the chunk edges
    assert x.shape == (12, 5000) and x.dtype == np.int8
    assert sorted(set(y.tolist())) == [0, 1] and np.bincount(y).tolist() == [6, 6]
    full, _ = load_time_file(tmp_path / "t.npz", np.array([f"synthetic-site-{c:03d}" for c in range(5)]))
    assert np.array_equal(full[6:12], x[:6])                              # rows of site 001 are identical


def test_drift_row_hand_computed():
    conf = np.array([0.9, 0.4, 0.99, 0.2])
    pred = np.array([0, 1, 2, 3])
    y = np.array([0, 1, 0, 3])
    r = drift_row(conf, pred, y, tau=0.5)
    assert r == {"closed_accuracy": 0.75, "site_recall_at_tau": 0.25, "n": 4}


def test_mean_std_and_ages():
    s = mean_std([0.9, 0.8, 1.0])
    assert s["mean"] == pytest.approx(0.9) and s["std"] == pytest.approx(0.1)
    assert AGES == {"3d": 3, "10d": 10, "2w": 14, "4w": 28, "6w": 42}


def test_drop_seen_removes_exact_duplicates_of_training_traces():
    from df_repro.drift import drop_seen, row_hashes
    train = np.array([[1, -1, 0], [1, 1, -1]], dtype=np.int8)
    later = np.array([[1, -1, 0], [-1, -1, 1], [1, 1, -1]], dtype=np.int8)
    x, y, n = drop_seen(later, np.array([0, 1, 2]), row_hashes(train))
    assert n == 2 and y.tolist() == [1] and x.tolist() == [[-1, -1, 1]]
