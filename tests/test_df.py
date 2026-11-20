import numpy as np
import torch
import torch.nn.functional as F

from df_repro.data import INPUT_LEN, load_splits
from df_repro.model import DF
from df_repro.synthetic import make_synthetic
from df_repro.train import to_input, train_step


def test_loader_shapes_and_split(tmp_path):
    make_synthetic(tmp_path / "s.npz", n_classes=5, per_class=50)  # synthetic, not real data
    splits = load_splits(tmp_path / "s.npz")
    assert {k: len(v[0]) for k, v in splits.items()} == {"train": 200, "valid": 25, "test": 25}
    for x, y in splits.values():
        assert x.shape[1] == INPUT_LEN and x.dtype == np.int8
        assert set(np.unique(x)) <= {-1, 0, 1}
        assert set(np.bincount(y)) == {len(y) // 5}  # stratified: equal per class


def test_forward_and_one_training_step():
    torch.manual_seed(0)
    model = DF(n_classes=5)
    assert model.n_flat == 256 * 20
    x = to_input(torch.randint(-1, 2, (8, INPUT_LEN), dtype=torch.int8), "cpu")
    y = torch.randint(0, 5, (8,))
    assert model(x).shape == (8, 5)
    opt = torch.optim.Adamax(model.parameters(), lr=0.002)
    first = train_step(model, opt, x, y)
    for _ in range(5):
        last = train_step(model, opt, x, y)
    assert np.isfinite(first) and last < first
