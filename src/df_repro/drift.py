"""Time drift: test the trained closed-world models on traces collected days or weeks later.

Files (Rimmer et al., https://tor-wf-dl.distrinet-research.be/files/): tor_time_test{3d,10d,2w,4w,6w}_200w_100tr.npz,
each `data` int16 [20000, 5000] and `labels` (200 sites x 100 traces). Only the sites that are also among the
100 monitored sites of the training file are kept, and the traces that are byte-identical to a trace of the training file
are removed. The age is counted from the training crawl (see docs). This file only loads the data; the scoring is in
`score.py` and the numbers are derived offline in `results.py`.
"""
import hashlib
import zipfile
from pathlib import Path

import numpy as np

from .data import INPUT_LEN, _read_header, fix_length, load_labels, load_npz, normalize_site

AGES = {"3d": 3, "10d": 10, "2w": 14, "4w": 28, "6w": 42}   # age in days
DRIFT_AGES = ("10d", "2w", "4w", "6w")                      # the ages I test; the 3d file is the training crawl itself (docs/results.md)
FILE = "tor_time_test{tag}_200w_100tr.npz"


def load_time_file(path, class_names, chunk=5000):
    """-> (X int8 [m, 5000], y int64 [m]) for the traces whose site is one of `class_names` (y = index into it)."""
    index = {normalize_site(n): i for i, n in enumerate(class_names)}
    names = load_labels(path)
    y_all = np.array([index.get(normalize_site(n), -1) for n in names])
    keep = np.flatnonzero(y_all >= 0)
    x = np.empty((len(keep), INPUT_LEN), dtype=np.int8)
    with zipfile.ZipFile(path) as z, z.open("data.npy") as fh:
        shape, fortran, dtype = _read_header(fh)
        if fortran or len(shape) != 2 or shape[0] != len(names):
            raise ValueError(f"unexpected data array {shape}")
        done = 0
        for i in range(0, shape[0], chunk):
            m = min(chunk, shape[0] - i)
            buf = np.frombuffer(fh.read(m * shape[1] * dtype.itemsize), dtype=dtype).reshape(m, shape[1])
            rows = keep[(keep >= i) & (keep < i + m)] - i
            x[done:done + len(rows)] = fix_length(buf[rows])
            done += len(rows)
    return x, y_all[keep]


def row_hashes(x):
    """Set of md5 digests of the rows of an int8 matrix (to spot traces that are identical to training traces)."""
    return {hashlib.md5(r.tobytes()).digest() for r in x}


def drop_seen(x, y, seen):
    """Remove the traces whose exact bytes occur in `seen` (they are not new data). -> (x, y, n_removed)."""
    fresh = np.array([hashlib.md5(r.tobytes()).digest() not in seen for r in x], dtype=bool)
    return x[fresh], y[fresh], int((~fresh).sum())


def load_drift_sets(npz, time_dir, classes):
    """The time-drift sets: ({age: (x, y)} for the ages that keep at least one trace, info dict with the counts)."""
    seen = row_hashes(load_npz(npz)[0])          # every trace of the training file (train, valid and test parts)
    data, removed, n_file = {}, {}, {}
    for t in DRIFT_AGES:
        x, y = load_time_file(Path(time_dir) / FILE.format(tag=t), classes)
        n_file[t] = int(len(y))
        x, y, removed[t] = drop_seen(x, y, seen)
        if len(y):
            data[t] = (x, y)
    info = {"ages_days": {t: AGES[t] for t in data}, "n_traces": {t: int(len(v[1])) for t, v in data.items()},
            "n_in_file_known_sites": n_file, "n_removed_seen_in_training_file": removed}
    return data, info


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "values": v.tolist()}
