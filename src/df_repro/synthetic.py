"""SYNTHETIC STAND-IN for the closed-world dataset. NOT real Tor traffic.

Writes an .npz with the same layout and dtypes as the real AWF file (data int16
[n, 5000], labels object [n] of site names) so the real loading path is exercised.
Each fake site gets a random burst-length profile. Used only by tests and smoke runs.
"""
import argparse
from pathlib import Path

import numpy as np


def make_synthetic(path, n_classes=100, per_class=100, length=5000, seed=0):
    rng = np.random.default_rng(seed)
    profiles = rng.integers(2, 40, size=(n_classes, 12))
    x = np.zeros((n_classes * per_class, length), dtype=np.int16)
    names = np.array([f"synthetic-site-{c:03d}" for c in range(n_classes)], dtype=object)
    labels = np.repeat(names, per_class)
    for i in range(len(labels)):
        c = i // per_class
        n = int(rng.integers(500, length + 1500))
        runs = rng.poisson(profiles[c][rng.integers(0, 12, size=n // 5 + 1)]) + 1
        signs = np.where(np.arange(len(runs)) % 2 == 0, 1, -1)
        seq = np.repeat(signs, runs)[:min(n, length)]
        x[i, :len(seq)] = seq
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=x, labels=labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="write a SYNTHETIC stand-in dataset")
    ap.add_argument("--out", default="data/synthetic.npz")
    ap.add_argument("--per-class", type=int, default=100)
    a = ap.parse_args()
    make_synthetic(a.out, per_class=a.per_class)
    print("wrote SYNTHETIC data to", a.out)
