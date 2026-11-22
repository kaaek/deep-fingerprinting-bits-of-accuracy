"""Loading and splitting the AWF/KU Leuven closed-world traces (Rimmer et al.).

Source: https://tor-wf-dl.distrinet-research.be/files/tor_100w_2500tr.npz
The .npz holds two arrays:
    data    int16 [249983, 5000]  packet directions (+1 out, -1 in, 0 padding)
    labels  object [249983]       site names (100 sites, ~2500 traces each)
"""
import argparse
import hashlib
import pickle
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format

INPUT_LEN = 5000          # DF paper Table 1: input dimension (this file is already 5000 wide)
SPLIT = (0.8, 0.1, 0.1)   # DF paper section 5.2: train:valid:test = 8:1:1
SPLIT_SEED = 0            # default seed only; train/openworld pass their --seed down to the split functions
PARTS = ("train", "valid", "test")
DEFAULT_NPZ = "data/awf/tor_100w_2500tr.npz"
DEFAULT_OPEN_NPZ = "data/awf/tor_open_400000w.npz"
UNMONITORED = -1          # explicit label for "not one of the monitored sites"

# The label array is a pickled numpy object array. Never use allow_pickle=True on a
# downloaded file: unpickle with a whitelist of the few globals numpy needs.
_ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct")}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def _read_header(fh):
    version = npy_format.read_magic(fh)
    return (npy_format.read_array_header_1_0 if version == (1, 0)
            else npy_format.read_array_header_2_0)(fh)


def fix_length(x: np.ndarray, length: int = INPUT_LEN) -> np.ndarray:
    """Pad with zeros (or truncate) every trace to `length` cells (DF paper 5.1.1)."""
    out = np.zeros((x.shape[0], length), dtype=np.int8)
    n = min(length, x.shape[1])
    out[:, :n] = np.sign(x[:, :n])
    return out


def load_npz(path: str | Path = DEFAULT_NPZ, chunk: int = 20000):
    """-> (X int8 [n, 5000], y int64 [n], class_names). Peak memory ~ 1.3 GB, not 2.5 GB."""
    with zipfile.ZipFile(path) as z:
        with z.open("labels.npy") as fh:
            _read_header(fh)
            names = np.asarray(_SafeUnpickler(fh).load()).astype(str)
        with z.open("data.npy") as fh:
            shape, fortran, dtype = _read_header(fh)
            if fortran or len(shape) != 2 or shape[0] != len(names):
                raise ValueError(f"unexpected data array {shape} fortran={fortran}")
            x = np.empty((shape[0], INPUT_LEN), dtype=np.int8)
            row_bytes = shape[1] * dtype.itemsize
            for i in range(0, shape[0], chunk):
                n = min(chunk, shape[0] - i)
                buf = np.frombuffer(fh.read(n * row_bytes), dtype=dtype).reshape(n, shape[1])
                x[i:i + n] = fix_length(buf)
    classes, y = np.unique(names, return_inverse=True)
    return x, y.astype(np.int64), classes


def load_labels(path: str | Path) -> np.ndarray:
    """Site names (str array) of an AWF-style .npz, read with the whitelisted unpickler."""
    with zipfile.ZipFile(path) as z, z.open("labels.npy") as fh:
        _read_header(fh)
        return np.asarray(_SafeUnpickler(fh).load()).astype(str)


def normalize_site(name: str) -> str:
    """Lowercase, drop scheme, leading 'www.' and trailing '/': so 'WWW.Google.com/' == 'google.com'."""
    s = name.strip().lower()
    for prefix in ("https://", "http://", "www."):
        s = s.removeprefix(prefix)
    return s.rstrip("/")


def overlapping_sites(pool_labels, monitored_labels) -> np.ndarray:
    """bool [len(pool_labels)]: True where the pool trace's site is one of the monitored sites."""
    mon = {normalize_site(n) for n in monitored_labels}
    return np.array([normalize_site(n) in mon for n in pool_labels], dtype=bool)


def load_unmonitored(path: str | Path = DEFAULT_OPEN_NPZ, max_traces: int = 0,
                     seed: int = SPLIT_SEED, chunk: int = 20000, return_index: bool = False):
    """Open-world pool of unmonitored traces -> X int8 [n, 5000] (all of them get label -1).

    Layout of tor_open_400000w.npz: `data` int16 [399989, 5000], deflate-compressed.
    Its `labels` array is one site name per trace (399,989 distinct names) and is not read here,
    since every trace in this pool is "unmonitored" no matter what it is called (see `load_labels` / `overlapping_sites`
    for the optional overlap check). Streams `data` chunk by chunk
    and keeps a random `max_traces` of them (0 = keep the whole pool, the default, ~2 GB as int8).
    With `return_index=True` returns (x, keep) where keep are the pool row numbers kept.
    """
    with zipfile.ZipFile(path) as z, z.open("data.npy") as fh:
        shape, fortran, dtype = _read_header(fh)
        if fortran or len(shape) != 2:
            raise ValueError(f"unexpected data array {shape} fortran={fortran}")
        n = shape[0]
        keep = np.arange(n) if not max_traces or max_traces >= n else np.sort(
            np.random.default_rng(seed).choice(n, max_traces, replace=False))
        x = np.empty((len(keep), INPUT_LEN), dtype=np.int8)
        row_bytes, done = shape[1] * dtype.itemsize, 0
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            buf = np.frombuffer(fh.read(m * row_bytes), dtype=dtype).reshape(m, shape[1])
            rows = keep[(keep >= i) & (keep < i + m)] - i
            x[done:done + len(rows)] = fix_length(buf[rows])
            done += len(rows)
    return (x, keep) if return_index else x


def split_unmonitored(n: int, valid_frac: float = 0.2, seed: int = SPLIT_SEED):
    """Random (valid, test) index split of the unmonitored pool. Valid picks the threshold."""
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(valid_frac * n))
    return np.sort(perm[:k]), np.sort(perm[k:])


def stratified_split(y: np.ndarray, fractions=SPLIT, seed: int = SPLIT_SEED):
    """Per-class shuffled split -> three index arrays (train, valid, test)."""
    rng = np.random.default_rng(seed)
    idx = [[], [], []]
    for c in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == c))
        n_tr = int(round(fractions[0] * len(members)))
        n_va = int(round(fractions[1] * len(members)))
        idx[0].append(members[:n_tr])
        idx[1].append(members[n_tr:n_tr + n_va])
        idx[2].append(members[n_tr + n_va:])
    return tuple(np.sort(np.concatenate(i)) for i in idx)


def load_splits(path: str | Path = DEFAULT_NPZ, seed: int = SPLIT_SEED):
    """dict part -> (X int8 [n,5000], y int64 [n]) with a seeded stratified 8:1:1 split."""
    x, y, _ = load_npz(path)
    return {p: (x[i], y[i]) for p, i in zip(PARTS, stratified_split(y, seed=seed))}


def print_stats(splits) -> None:
    for part, (x, y) in splits.items():
        counts = np.bincount(y)
        lengths = (x != 0).sum(axis=1)  # real cells before padding
        print(f"{part:5s} X{tuple(x.shape)} {x.dtype}  classes={len(counts)} "
              f"per-class min/max={counts.min()}/{counts.max()}  "
              f"label range=[{y.min()},{y.max()}]")
        print(f"      trace length: mean={lengths.mean():.0f} median={np.median(lengths):.0f} "
              f"full 5000 cells={np.mean(lengths >= INPUT_LEN):.1%}  "
              f"outgoing share={np.mean(x[x != 0] > 0):.1%}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="print dataset statistics")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    a = ap.parse_args()
    print(f"{sha256(Path(a.npz))}  {Path(a.npz).stat().st_size:>12}  {a.npz}")
    print_stats(load_splits(a.npz))
