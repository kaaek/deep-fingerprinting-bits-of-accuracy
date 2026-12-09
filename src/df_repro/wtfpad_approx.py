"""WTF-PAD, OUR APPROXIMATION on direction sequences. This is NOT the real WTF-PAD and its numbers are not the DF authors' numbers.

Why an approximation. The DF authors published a WTF-PAD-defended dataset, but their download link is dead (checked on
2026-12-10: the Google Drive folders named in their README and in the minipatch README answer 404, and the issues
deep-fingerprinting/df#35 and #40 report the same). The real defense needs timestamps (Juarez et al., "Toward an Efficient
Website Fingerprinting Defense", ESORICS 2016, adaptive padding with burst and gap histograms of inter-arrival times).
Our traces have only directions (+1, -1, 0 padding), so I rebuild the idea on the direction sequence.

What I do
  * The cell index stands in for time. One slot is one cell. There is no clock in the data, so a gap between two cells of
    the same direction is the number of slots between them. The incoming burst between two outgoing cells is a gap for
    the client side, and the other way round.
  * Two padders, one for outgoing cells (the client) and one for incoming cells (the relay). Each has a timer.
  * A real cell in a direction restarts the timer of that direction in the "burst" state. The timeout is drawn from a
    short distribution (1 + geometric with success probability `burst_p`).
  * When a timer expires before a real cell of that direction arrives, the padder inserts a dummy cell of its direction
    and moves to the "gap" state. In the gap state the next timeout is drawn from a heavier distribution (log-normal with
    parameters `gap_mu`, `gap_sigma`). With probability `gap_inf` the draw is "infinite": the padder stops until the next
    real cell of its direction. This is the adaptive padding rule, with parametric histograms instead of fitted ones.
  * A dummy cell takes a slot, so everything after it is pushed back by one slot. Padding stops when the real trace has
    ended. The defended trace is cut at 5000 cells, as the undefended traces are.
What I do not do: no timing, no fitted histograms, no padding of the server side that depends on the server's own clock,
no fake bursts at the start of the load. The defended trace has only directions, so dummy and real cells look the same.

The default parameters were chosen so that the bandwidth overhead is about the one the literature reports for WTF-PAD
(roughly 50% to 65%), on 3000 traces (`calibrate`, a grid over `burst_p`, `gap_mu` and `gap_inf`; the chosen values give 53%).
They were not tuned on the attacker's accuracy.
Costs: `bandwidth_overhead` = dummy cells / real cells, `latency_proxy` = 0 (WTF-PAD adds no delay by design, and I have no
clock to measure one).
"""
import numpy as np

INPUT_LEN = 5000
BIG = 10 ** 9                      # a timer that never fires
PARAMS = {"burst_p": 0.5, "gap_mu": 1.0, "gap_sigma": 1.0, "gap_inf": 0.03}


def _burst_timeout(rng, k, p):
    """Timeout (in slots, at least 2) after a real cell: 1 + geometric(p). Two or more, since the next cell of the same
    direction in a burst arrives after one slot."""
    return 1 + rng.geometric(p, size=k)


def _gap_timeout(rng, k, mu, sigma, p_inf):
    """Timeout after a dummy cell: log-normal, at least 1 slot, or BIG (stop) with probability p_inf."""
    d = np.maximum(1, np.rint(np.exp(rng.normal(mu, sigma, size=k)))).astype(np.int64)
    return np.where(rng.random(k) < p_inf, BIG, d)


def defend(x, seed=0, params=None, out_len=INPUT_LEN, chunk=20000, stream=1):
    """Apply the approximation to int8 traces x [n, 5000] (+1 / -1, zero padding at the end). Deterministic given `seed`.
    -> (defended int8 [n, out_len], stats dict). Traces are processed in chunks of `chunk` rows, all slots in parallel."""
    prm = {**PARAMS, **(params or {})}
    x = np.asarray(x)
    rng = np.random.default_rng([seed, 1, stream])
    out = np.zeros((len(x), out_len), dtype=np.int8)
    dummy = np.zeros(len(x), dtype=np.int64)
    real = np.zeros(len(x), dtype=np.int64)
    total_real = (x != 0).sum(1)
    for a in range(0, len(x), chunk):
        sl = slice(a, min(a + chunk, len(x)))
        out[sl], dummy[sl], real[sl] = _defend_chunk(x[sl], rng, prm, out_len)
    return out, stats(dummy, real, total_real)


def _defend_chunk(x, rng, prm, out_len):
    n = len(x)
    L = (x != 0).sum(1)
    out = np.zeros((n, out_len), dtype=np.int8)
    p = np.zeros(n, dtype=np.int64)                      # next real cell of each trace
    D = np.stack([_burst_timeout(rng, n, prm["burst_p"]), _burst_timeout(rng, n, prm["burst_p"])], axis=1)   # slot of the next dummy
    n_dummy = np.zeros(n, dtype=np.int64)
    for t in range(out_len):
        active = p < L
        if not active.any():
            break
        d_out = active & (D[:, 0] <= t)
        d_in = active & ~d_out & (D[:, 1] <= t)
        is_dummy = d_out | d_in
        idx = np.flatnonzero(is_dummy)
        if len(idx):
            side = np.where(d_out[idx], 0, 1)
            out[idx, t] = np.where(side == 0, 1, -1)
            n_dummy[idx] += 1
            D[idx, side] = t + _gap_timeout(rng, len(idx), prm["gap_mu"], prm["gap_sigma"], prm["gap_inf"])
        ridx = np.flatnonzero(active & ~is_dummy)
        if len(ridx):
            cell = x[ridx, p[ridx]]
            out[ridx, t] = cell
            D[ridx, (cell < 0).astype(np.int64)] = t + _burst_timeout(rng, len(ridx), prm["burst_p"])
            p[ridx] += 1
    return out, n_dummy, p


def stats(dummy, real_emitted, real_total) -> dict:
    dummy, real_emitted, real_total = (np.asarray(v, dtype=float) for v in (dummy, real_emitted, real_total))
    return {"n": int(len(dummy)), "bandwidth_overhead": float(dummy.sum() / max(real_emitted.sum(), 1)),
            "bandwidth_overhead_after_cut": float(dummy.sum() / max(real_emitted.sum(), 1)),
            "latency_proxy": 0.0, "share_cut_at_5000": float((real_emitted < real_total).mean()),
            "mean_real_cells": float(real_total.mean()), "mean_defended_cells": float((real_emitted + dummy).mean()),
            "partner": None}


def calibrate(x, seed=0, n=3000, grid=None):
    """Bandwidth overhead of a small grid of parameters on the first `n` traces of x. -> list of (params, overhead).
    Used once to pick `PARAMS`, never on the attacker's accuracy."""
    xs = np.asarray(x)[:n]
    grid = grid or [{"burst_p": bp, "gap_mu": mu, "gap_inf": gi} for bp in (0.3, 0.5) for mu in (1.0, 1.5, 2.0) for gi in (0.03, 0.06)]
    return [(g, defend(xs, seed, g)[1]["bandwidth_overhead"]) for g in grid]
