"""Figures of the defended experiment, in the style of `figures.py` (same helpers, same `check_figure` rules). New file: the 14
undefended figures, `figures.FIGURES` and the undefended completion check do not change.

    from df_repro import defense_figures
    defense_figures.make_all(results, "runs/v2/defended/report/figures")      # -> ({name: [png, pdf]}, [failures])

`results` is the dict of `defresults.derive`. Conditions, in this order: no defense, then for each defense the adaptive attacker
(DF trained on defended traces) and the naive attacker (the undefended model). Colour is the defense, hatch is the attacker
(solid: adaptive, hatched: naive). WTF-PAD here is OUR APPROXIMATION on direction sequences and every caption says so.
    figd1_accuracy             closed-world accuracy by defense and attacker, with the DF paper's values for the adaptive attacker
    figd2_leakage_chain        the bound chain (Fano, cross-entropy, plug-in, log2(M x accuracy), maximal leakage) by defense and attacker
    figd3_leakage_vs_overhead  maximal leakage and plug-in mutual information against the bandwidth overhead of the defense
    figd4_open_world           (open world only) strict true positive rate, false positive rate and maximal leakage
"""
from pathlib import Path

import numpy as np

from . import figures as F
from .defenses import PAPER_ACCURACY, SHORT

CLOSED_FIGURES = ("figd1_accuracy", "figd2_leakage_chain", "figd3_leakage_vs_overhead")
OPEN_FIGURES = ("figd4_open_world",)
APPROX = "WTF-PAD is our approximation on direction sequences (cell index as time), not the real defense."
COLOR = {"undefended": F.STYLES[4], "wtfpad": F.STYLES[0], "walkietalkie": F.STYLES[1]}


def expected_files(out_dir, open_world=False):
    names = CLOSED_FIGURES + (OPEN_FIGURES if open_world else ())
    return [Path(out_dir) / f"{n}.{e}" for n in names for e in ("png", "pdf")]


def missing_files(out_dir, open_world=False):
    return [str(p) for p in expected_files(out_dir, open_world) if not p.exists() or p.stat().st_size == 0]


def conditions(res):
    """[{key, defense, attacker, label, closed, open, overhead}] in plotting order."""
    out = [{"key": "undefended", "defense": "undefended", "attacker": "adaptive", "label": "No defense",
            "closed": res["undefended"]["closed"], "open": res["undefended"]["open"], "overhead": None}]
    for d in res["defenses"]:
        e = res["by_defense"][d]
        for att in ("adaptive", "naive"):
            out.append({"key": f"{d}:{att}", "defense": d, "attacker": att, "label": f"{SHORT[d]}\n{att} attacker",
                        "closed": e["closed"][att], "open": None if e["open"] is None else e["open"][att], "overhead": e["overhead"]})
    return out


def _bar_kw(c):
    st = COLOR[c["defense"]]
    return F.bar_style(st if c["attacker"] == "naive" and c["defense"] != "undefended" else {**st, "hatch": ""})


def _patch(label, hatch=""):
    from matplotlib.patches import Patch
    return Patch(facecolor=F.COLORS["grey"], edgecolor="white", hatch=hatch, label=label)


def fig_accuracy(res, out_dir, name=CLOSED_FIGURES[0]):
    """Closed-world accuracy (%) by condition. Error bar: standard deviation over seeds; dots: seeds; dashes: DF paper, adaptive."""
    cs = conditions(res)
    fig, ax = F.new_figure("Accuracy of DF on defended traces", width=9, height=5.2,
                           caption=f"Closed world, 100 sites. {APPROX} Walkie-Talkie is our burst-level simulator. Bars: mean over seeds; error bars: "
                                   "standard deviation over seeds; dots: single seeds; black dashes: the value of the DF paper for the adaptive attacker.")
    for i, c in enumerate(cs):
        st = c["closed"]["point"]["accuracy"]
        m, sd = F._ms(st)
        ax.bar(i, m, 0.7, zorder=3, yerr=[[sd], [sd]], **F.ERR, **_bar_kw(c))
        F.seed_dots(ax, i, st["values"])
        if c["attacker"] == "adaptive" and c["defense"] in PAPER_ACCURACY:
            ax.hlines(PAPER_ACCURACY[c["defense"]], i - 0.42, i + 0.42, color="black", ls=F._dashed(), lw=1.4, zorder=5)
    ax.hlines(1.0 / cs[0]["closed"]["M"], -0.5, len(cs) - 0.5, color=F.COLORS["black"], ls=":", lw=1.0, zorder=2)
    ax.set_xticks(range(len(cs)), [c["label"] for c in cs])
    F.percent_axis(ax, 1.05)
    F.style_axes(ax, "Defense and attacker", "Accuracy (%)")
    ax.plot([], [], color="black", ls=F._dashed(), lw=1.4, label="DF paper, adaptive attacker (about)")
    ax.plot([], [], color="black", ls=":", lw=1.0, label="Chance (1 in 100)")
    ax.legend(handles=[_patch("Adaptive attacker (DF trained on defended traces)"), _patch("Naive attacker (undefended model)", "//"), *ax.get_legend_handles_labels()[0][-2:]],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, title="Attacker", frameon=False)
    return F.save(fig, out_dir, name)


def fig_leakage_chain(res, out_dir, name=CLOSED_FIGURES[1]):
    """The bound chain in bits for every condition, with log2 M."""
    cs = conditions(res)
    fig, ax = F.new_figure("Bits leaked on defended traces", width=11, height=5.6,
                           caption=f"Closed world, 100 sites. {APPROX} Bars: mean over seeds; error bars: 95% bootstrap interval; dashed lines: log2 of the number of sites, the most that can leak.")
    x = np.arange(len(cs))
    w = 0.84 / len(F.CHAIN)
    for j, (stat, label) in enumerate(F.CHAIN):
        st = F.STYLES[j]
        mean = np.array([c["closed"]["point"][stat]["mean"] for c in cs])
        lo = np.array([c["closed"]["ci"][stat][0] for c in cs])
        hi = np.array([c["closed"]["ci"][stat][1] for c in cs])
        ax.bar(x - 0.42 + w * (j + 0.5), mean, w * 0.92, label=label, zorder=3, yerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], **F.ERR, **F.bar_style(st))
    log2m = cs[0]["closed"]["log2M"]
    ax.hlines(log2m, -0.45, len(cs) - 0.55, color=F.COLORS["black"], ls=F._dashed(), lw=1.2, zorder=4)
    ax.plot([], [], color=F.COLORS["black"], ls=F._dashed(), lw=1.2, label="log2 M (most that can leak)")
    ax.set_xticks(x, [c["label"] for c in cs])
    ax.set_ylim(0, log2m * 1.06)
    F.style_axes(ax, "Defense and attacker", "Information leaked (bits)")
    F.legend_note(ax, "bars", "Error bar: 95% bootstrap interval")
    F.legend_top(ax, 3, "Leakage measure")
    return F.save(fig, out_dir, name)


def fig_leakage_vs_overhead(res, out_dir, name=CLOSED_FIGURES[2]):
    """Leakage (bits) against bandwidth overhead (%): one point per condition, error bars in both directions."""
    cs = conditions(res)
    fig, axes = F.new_figure("Leakage against the cost of the defense", width=11, height=4.8, ncols=2, sharey=False,
                             caption=f"Closed world, 100 sites. {APPROX} Points: mean over seeds. Horizontal bars: standard deviation of the overhead over seeds; vertical bars: "
                                     "95% bootstrap interval. Filled: adaptive attacker. Hollow: naive attacker. Dotted line: log2 of the number of sites.")
    for ax, (stat, title) in zip(axes, (("leakage_cm", "Maximal leakage"), ("mi_plugin", "Plug-in mutual information I(X; guess)"))):
        for c in cs:
            st = COLOR[c["defense"]]
            if c["overhead"] is None:
                xm, xs = 0.0, 0.0
            else:
                xm, xs = F._ms(c["overhead"]["bandwidth_overhead"])
            ym = c["closed"]["point"][stat]["mean"]
            lo, hi = c["closed"]["ci"][stat]
            hollow = c["attacker"] == "naive" and c["defense"] != "undefended"
            ax.errorbar(100 * xm, ym, xerr=100 * xs, yerr=[[max(ym - lo, 0)], [max(hi - ym, 0)]], color=st["color"], marker=st["marker"], ms=8, ls="none",
                        mfc="white" if hollow else st["color"], mew=1.5, elinewidth=0.9, capsize=2.5, zorder=4)
        ax.axhline(cs[0]["closed"]["log2M"], color=F.COLORS["black"], ls=":", lw=1.1)
        ax.set_ylim(0, cs[0]["closed"]["log2M"] * 1.06)
        xmax = max([0.0] + [100 * F._ms(c["overhead"]["bandwidth_overhead"])[0] for c in cs if c["overhead"] is not None])
        ax.set_xlim(-5, max(60.0, xmax * 2.6))                      # the right part of the panel holds the legend
        F.style_axes(ax, "Bandwidth overhead of the defense (%)", "Information leaked (bits)", title=title)
        ax.grid(True, axis="x", color=F.GRID, lw=0.7)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COLOR["undefended"]["color"], marker=COLOR["undefended"]["marker"], ls="none", label="No defense")]
    for d in res["defenses"]:
        st = COLOR[d]
        hs += [Line2D([], [], color=st["color"], marker=st["marker"], ls="none", label=f"{SHORT[d]}, adaptive attacker"),
               Line2D([], [], color=st["color"], marker=st["marker"], ls="none", mfc="white", mew=1.5, label=f"{SHORT[d]}, naive attacker")]
    axes[1].legend(handles=hs, loc="center right", title="Defense and attacker", frameon=False, fontsize=7.5 * F.SCALE, title_fontsize=8 * F.SCALE)
    return F.save(fig, out_dir, name)


def fig_open_world(res, out_dir, name=OPEN_FIGURES[0]):
    """Open world, Standard model: strict true positive rate and false positive rate, and maximal leakage, by condition."""
    cs = [c for c in conditions(res) if c["open"]]
    fig, axes = F.new_figure("Open world on defended traces", width=11, height=5.2, ncols=2,
                             caption=f"Open world, Standard model, threshold chosen for a validation false positive rate of 1% (adaptive) or on undefended traces (naive). {APPROX} "
                                     "Bars: mean over seeds; error bars: standard deviation over seeds (left) or 95% bootstrap interval (right).")
    ax = axes[0]
    x = np.arange(len(cs))
    for j, (k, label) in enumerate((("strict_tpr", "Strict true positive rate"), ("fpr", "False positive rate"))):
        ms = [F._ms(c["open"]["rates"][k]) for c in cs]
        ax.bar(x - 0.2 + 0.4 * j, [m for m, _ in ms], 0.38, zorder=3, label=label, yerr=[[s for _, s in ms], [s for _, s in ms]], **F.ERR, **F.bar_style(F.STYLES[j]))
    ax.set_xticks(x, [c["label"].replace("\n", ", ") for c in cs], rotation=25, ha="right")
    F.percent_axis(ax, 1.05)
    F.style_axes(ax, "Defense and attacker", "Share of traces (%)", title="Rates at the chosen threshold")
    F.legend_top(ax, 2, "Rate", anchor=(0.5, 1.1))
    ax = axes[1]
    for i, c in enumerate(cs):
        ml = c["open"]["leakage"]["max_leakage"]
        m = ml["point"]["mean"]
        ax.bar(i, m, 0.7, zorder=3, yerr=[[max(m - ml["ci"][0], 0)], [max(ml["ci"][1] - m, 0)]], **F.ERR, **_bar_kw(c))
    k = cs[0]["open"]["leakage"]["log2K"]
    ax.hlines(k, -0.45, len(cs) - 0.55, color=F.COLORS["black"], ls=F._dashed(), lw=1.2, zorder=4)
    ax.set_xticks(range(len(cs)), [c["label"].replace("\n", ", ") for c in cs], rotation=25, ha="right")
    ax.set_ylim(0, k * 1.06)
    F.style_axes(ax, "Defense and attacker", "Information leaked (bits)", title="Maximal leakage (any prior)")
    ax.legend(handles=[_patch("Adaptive attacker"), _patch("Naive attacker", "//")], loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=2, title="Attacker", frameon=False)
    return F.save(fig, out_dir, name)


def make_all(res, out_dir):
    """Draw every figure whose inputs exist. -> ({name: [png, pdf]}, [failures with the reason])."""
    jobs = {CLOSED_FIGURES[0]: fig_accuracy, CLOSED_FIGURES[1]: fig_leakage_chain, CLOSED_FIGURES[2]: fig_leakage_vs_overhead}
    if res.get("open_world"):
        jobs[OPEN_FIGURES[0]] = fig_open_world
    done, failed = {}, []
    for name, fn in jobs.items():
        try:
            done[name] = fn(res, out_dir)
        except Exception as exc:
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    return done, failed
