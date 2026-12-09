"""The two defenses behind one interface, and their names. Pure numpy.

    wtfpad        WTF-PAD, OUR APPROXIMATION on direction sequences (`wtfpad_approx.py`). Not the real defense.
    walkietalkie  Walkie-Talkie, our burst-level simulator (`walkietalkie.py`), after Wang and Goldberg (USENIX Security 2017).

Both take the direction-only traces (int8, +1 / -1, 0 padding, 5000 cells) and return traces of the same shape, so DF and every
metric of the project run on them unchanged. The random draws depend only on (seed, defense), so a stage can rebuild the same
defended traces again (the defended data is not stored: it is 1.25 GB per defense and seed).
"""
import numpy as np

from . import walkietalkie, wtfpad_approx

NAMES = ("wtfpad", "walkietalkie")
LABEL = {"wtfpad": "WTF-PAD approximation", "walkietalkie": "Walkie-Talkie simulator"}
SHORT = {"wtfpad": "WTF-PAD (approx.)", "walkietalkie": "Walkie-Talkie (sim.)"}
# closed-world accuracy of the adaptive attacker in the DF paper (Sirinam et al., CCS 2018), the sanity targets of this task
PAPER_ACCURACY = {"wtfpad": 0.91, "walkietalkie": 0.50}
UNDEFENDED = "undefended"


def defend_closed(name, x, y, seed, train_rows, n_sites=100):
    """Defend every closed-world trace. x int8 [n, 5000], y [n]. `train_rows`: the rows the pairing of Walkie-Talkie may look at
    (the training split of the seed). -> (defended int8 [n, 5000], stats dict)."""
    if name == "wtfpad":
        return wtfpad_approx.defend(x, seed=seed)
    if name == "walkietalkie":
        return walkietalkie.defend(x, y, n_sites, train_rows, seed=seed)
    raise ValueError(f"unknown defense {name!r}; use one of {NAMES}")


def defend_pool(name, pool, x_mon, train_rows, seed, n_decoy=5000):
    """Defend unmonitored traces (open world). Walkie-Talkie molds each of them with a random monitored training trace
    (`x_mon[train_rows]`, a random `n_decoy` of them). -> (defended int8, stats)."""
    if name == "wtfpad":
        return wtfpad_approx.defend(pool, seed=seed, stream=2)
    if name == "walkietalkie":
        rng = np.random.default_rng([seed, 2, 3])
        rows = np.asarray(train_rows)
        decoy = x_mon[np.sort(rng.choice(rows, min(n_decoy, len(rows)), replace=False))]
        return walkietalkie.defend_pool(pool, decoy, seed=seed)
    raise ValueError(f"unknown defense {name!r}; use one of {NAMES}")
