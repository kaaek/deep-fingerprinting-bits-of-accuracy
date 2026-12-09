"""Walkie-Talkie (WT), our own burst-level simulator on the direction-only AWF-100 traces. Pure numpy.

Paper: Wang and Goldberg, "Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks", USENIX
Security 2017. This is not their code. It follows their mechanism and simplifies it.

Mechanism of the paper (what I keep)
  1. Half-duplex. The browser sends a burst of cells, then the server sends a burst, and so on. A burst is a run of cells
     in one direction. A direction-only trace is already a list of alternating bursts, so I read the bursts from the signs.
  2. Molding. Sites come in pairs (A, B). When a user visits A, the trace is molded with a trace of B: the defended trace is
     a supersequence of both. Burst by burst, the defended burst is the larger of the two counts. So A and B give the
     same burst sequence (up to the choice of the decoy trace), and the attacker cannot tell them apart from the bursts.
What I simplify (what is ours)
  * No timing. WT also sets the time between bursts. I have no timestamps, so I only mold the burst sizes.
  * The decoy is a random trace of the partner site, drawn again for every visit. The paper builds the supersequence
    from a model of both sites. I use one real trace of the partner.
  * Pairing rule (`pair_sites`): sites with similar burst structure are paired, because a similar pair needs less padding.
    Each site gets three numbers from its training traces (median number of bursts, median length in cells, median share
    of outgoing cells). The numbers are standardised over the sites, and the closest pairs are matched greedily.
    The paper pairs a site with a similar one too, but it chooses the pairs with its own cost model.
  * Open world: an unmonitored trace is molded with a random monitored training trace. The paper pairs sensitive pages
    with non-sensitive ones in a similar way, but it does not fix this detail for our pool.
  * Both inputs are the 5000-cell traces of the dataset. A long page load is already cut at 5000 cells, so the tails are
    missing before the defense. After the defense the trace is cut at 5000 cells again, as for the undefended traces.

Costs (`stats`)
  bandwidth overhead   (defended cells - real cells) / real cells, before the final cut at 5000 cells (the cost the user pays),
                       and again after the cut (what the attacker can see)
  latency proxy        molded bursts / real bursts. Each burst is one round trip, so more bursts means a longer load.
                       This is a proxy, not seconds: there are no timestamps.
"""
import numpy as np

INPUT_LEN = 5000


# ------------------------------------------------------------------ bursts
def bursts(trace) -> np.ndarray:
    """Burst sizes of one trace, in order. The list always starts with an outgoing burst (a 0 is put in front if the trace
    starts with an incoming cell), so burst i is outgoing for even i and incoming for odd i. Zeros (padding) are dropped."""
    t = np.asarray(trace)
    t = t[t != 0]
    if len(t) == 0:
        return np.zeros(0, dtype=np.int64)
    edges = np.concatenate([[0], np.flatnonzero(t[1:] != t[:-1]) + 1, [len(t)]])
    b = np.diff(edges).astype(np.int64)
    return np.concatenate([[0], b]) if t[0] < 0 else b


def expand(b, length=INPUT_LEN) -> np.ndarray:
    """Burst sizes -> direction sequence (+1 for even bursts, -1 for odd), cut at `length` cells. int8, not padded."""
    b = np.asarray(b, dtype=np.int64)
    signs = np.where(np.arange(len(b)) % 2 == 0, 1, -1).astype(np.int8)
    return np.repeat(signs, b)[:length]


def mold(a, b) -> np.ndarray:
    """The supersequence of two burst lists: the larger count at every burst position. The longer list keeps its extra bursts."""
    n = max(len(a), len(b))
    pa, pb = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    pa[:len(a)], pb[:len(b)] = a, b
    return np.maximum(pa, pb)


# ------------------------------------------------------------------ pairing
def site_profiles(burst_lists, lengths, out_share, y, n_sites, rows) -> np.ndarray:
    """[n_sites, 3] medians over the traces `rows`: log(number of bursts), log(length in cells), outgoing share."""
    nb = np.array([len(burst_lists[i]) for i in rows], dtype=float)
    f = np.stack([np.log1p(nb), np.log1p(np.asarray(lengths)[rows]), np.asarray(out_share)[rows]], axis=1)
    ys = np.asarray(y)[rows]
    prof = np.zeros((n_sites, 3))
    for s in range(n_sites):
        m = ys == s
        prof[s] = np.median(f[m], axis=0) if m.any() else np.nan
    return prof


def pair_sites(profiles) -> np.ndarray:
    """partner[s] for every site. Greedy matching of the closest pairs of standardised profiles (Euclidean distance):
    take the closest pair of unmatched sites, match them, repeat. With an odd number of sites the last one is
    paired with its nearest site (that site keeps its own partner). Deterministic."""
    p = np.asarray(profiles, dtype=float)
    p = np.where(np.isnan(p), np.nanmean(p, axis=0), p)
    z = (p - p.mean(0)) / np.where(p.std(0) > 0, p.std(0), 1.0)
    n = len(z)
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    partner = np.full(n, -1, dtype=np.int64)
    iu = np.triu_indices(n, 1)
    for k in np.argsort(d[iu], kind="stable"):
        i, j = iu[0][k], iu[1][k]
        if partner[i] < 0 and partner[j] < 0:
            partner[i], partner[j] = j, i
    for i in np.flatnonzero(partner < 0):          # odd number of sites: one is left
        partner[i] = int(np.argmin(d[i]))
    return partner


# ------------------------------------------------------------------ the defense
def defend(x, y, n_sites, train_rows, seed=0, out_len=INPUT_LEN):
    """Walkie-Talkie on a closed-world set. x int8 [n, 5000], y [n] site ids. The pairing uses only the rows `train_rows`.
    -> (x_defended int8 [n, 5000], stats dict). The decoy of every trace is a random trace of the partner site (any split)."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    rng = np.random.default_rng([seed, 2, 1])
    bl = [bursts(r) for r in x]
    lengths = np.array([b.sum() for b in bl])
    out_cells = np.array([b[0::2].sum() for b in bl], dtype=float)
    prof = site_profiles(bl, lengths, out_cells / np.maximum(lengths, 1), y, n_sites, np.asarray(train_rows))
    partner = pair_sites(prof)
    by_site = [np.flatnonzero(y == s) for s in range(n_sites)]
    xd = np.zeros((n, out_len), dtype=np.int8)
    mold_len = np.zeros(n, dtype=np.int64)
    mold_bursts = np.zeros(n, dtype=np.int64)
    for i in range(n):
        pool = by_site[partner[y[i]]]
        j = pool[rng.integers(len(pool))] if len(pool) else i
        m = mold(bl[i], bl[j])
        seq = expand(m, out_len)
        xd[i, :len(seq)] = seq
        mold_len[i], mold_bursts[i] = m.sum(), len(m)
    return xd, stats(lengths, mold_len, [len(b) for b in bl], mold_bursts, out_len, partner)


def defend_pool(pool, x_decoy, seed=0, out_len=INPUT_LEN):
    """Walkie-Talkie on unmonitored traces (open world): each trace is molded with a random trace of `x_decoy`
    (monitored training traces). -> (defended int8 [m, 5000], stats)."""
    pool, x_decoy = np.asarray(pool), np.asarray(x_decoy)
    rng = np.random.default_rng([seed, 2, 2])
    dl = [bursts(r) for r in x_decoy]
    out = np.zeros((len(pool), out_len), dtype=np.int8)
    lengths, nb0 = np.zeros(len(pool), dtype=np.int64), np.zeros(len(pool), dtype=np.int64)
    mlen, mnb = np.zeros(len(pool), dtype=np.int64), np.zeros(len(pool), dtype=np.int64)
    for i, r in enumerate(pool):
        b = bursts(r)
        m = mold(b, dl[rng.integers(len(dl))])
        seq = expand(m, out_len)
        out[i, :len(seq)] = seq
        lengths[i], nb0[i], mlen[i], mnb[i] = b.sum(), len(b), m.sum(), len(m)
    return out, stats(lengths, mlen, nb0, mnb, out_len, None)


def stats(real_len, mold_len, real_bursts, mold_bursts, out_len, partner) -> dict:
    """Overheads over a set of traces (sums over traces, so long traces weigh more, as for a user's total bandwidth)."""
    real_len, mold_len = np.asarray(real_len, dtype=float), np.asarray(mold_len, dtype=float)
    cut = np.minimum(mold_len, out_len)
    real_kept = np.minimum(real_len, out_len)
    return {"n": int(len(real_len)),
            "bandwidth_overhead": float((mold_len.sum() - real_len.sum()) / real_len.sum()),
            "bandwidth_overhead_after_cut": float((cut.sum() - real_kept.sum()) / real_kept.sum()),
            "latency_proxy": float(np.sum(mold_bursts) / max(np.sum(real_bursts), 1)),
            "share_cut_at_5000": float((mold_len > out_len).mean()),
            "mean_real_cells": float(real_len.mean()), "mean_defended_cells": float(cut.mean()),
            "partner": None if partner is None else [int(v) for v in partner]}
