"""Cross-crawl test: the trained closed-world models on a different Tor crawl, with no retraining and no fitting.

File: the NetCLR "Drift90" crawl (Bahramali, Bozorgi, Houmansadr, CCS 2023), MIT licence, 7.4 MB:
https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/artifacts/datasets/drift/Drift90.npz
It holds `urls` (site names), `X_superior` / `y_superior` and `X_inferior` / `y_inferior`. X is int8 [n, 5000] with +1
outgoing, -1 incoming and 0 padding, the same layout as the AWF file. Each y indexes into `urls`.

Only the traces of sites that are also among the 100 monitored AWF sites are kept (57 of 93), matched with
`normalize_site`. "Superior" and "inferior" are the two test sets of the crawl; I keep them apart. The model keeps all 100
outputs and answers with the arg-max over them (the accuracy is the 100-class accuracy). The leakage metrics restrict the
answers to the sites that occur in the set (see `leakage.prepare`). This file only loads the data; the scoring is in
`score.py` and the numbers are derived offline in `results.py`. See docs/results.md for the caveats.
"""
from pathlib import Path

import numpy as np

from .data import fix_length, normalize_site

SETS = ("superior", "inferior")
DEFAULT_FILE = "data/drift/Drift90.npz"
URL = ("https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces/raw/c53ca10df0/"
       "artifacts/datasets/drift/Drift90.npz")


def load_drift90(path, class_names):
    """-> (data, info). data[set] = (X int8 [m, 5000], y int64 [m]) with y an index into `class_names`; only traces
    of sites that are in `class_names` are kept. info: the numbers needed to describe the test (counts, shared sites)."""
    index = {normalize_site(n): i for i, n in enumerate(class_names)}
    d = np.load(path, allow_pickle=False)
    urls = d["urls"]
    to_class = np.array([index.get(normalize_site(str(u)), -1) for u in urls], dtype=np.int64)
    data, n_file, used = {}, {}, set()
    for s in SETS:
        y_all = to_class[d[f"y_{s}"]]
        keep = y_all >= 0
        data[s] = (fix_length(d[f"X_{s}"][keep]), y_all[keep])
        n_file[s] = int(len(y_all))
        used |= set(np.unique(d[f"y_{s}"]).tolist())
    shared = sorted({int(c) for s in SETS for c in np.unique(data[s][1])})
    info = {"source": Path(path).name, "n_sites_drift90": len(used), "n_sites_shared": len(shared),
            "shared": shared, "shared_names": [str(class_names[c]) for c in shared],
            "n_in_file": n_file, "n_traces": {s: int(len(data[s][1])) for s in SETS}}
    return data, info
