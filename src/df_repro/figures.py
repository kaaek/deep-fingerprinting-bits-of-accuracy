"""The 14 Matplotlib figures of the report, in one academic style (`apply_style`) and one palette (Okabe-Ito, colorblind safe).

Every function takes the plain result dicts (the files results.py, persite.py and leakstudy.py write) and returns the saved
paths: no file reading, no model. Each figure is written as a PNG for viewing and the report, and as a PDF for vector use,
under the same folder and name. `FIGURES` lists the 14 names in report order; `expected_files` lists the 28 files.

    from df_repro import figures
    figures.make_all(summary, persite, leakage, "runs/v2/figures")      # -> ({name: [png, pdf]}, [failures])

To add a figure, use `new_figure` / `style_axes` / `save` and the `STYLES` list, so it looks like the others.
Every figure needs a title, a full x label and y label on every axis (units where a unit exists, e.g. "Accuracy (%)"), and a
title on every legend. `check_figure` enforces this inside `save`: a figure that breaks a rule is not written and `make_all`
reports it. Short forms such as TPR, FPR or tau may only appear in parentheses after the full name.

`apply_style(scale=2.0)` scales every size (fonts, lines, markers) for slides; colours, fonts, spines and grid do not change.
The numbers plotted are the numbers passed in: nothing is smoothed or re-fitted here, except the precision curves, which
are the closed formulas strict precision = strict TPR / (detection rate + r * FPR) and detection precision =
detection rate / (detection rate + r * FPR).
"""
import re
from pathlib import Path

import numpy as np

# Okabe-Ito palette (Okabe and Ito 2008), all colours distinguishable under common colour blindness.
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "gray": "#7F7F7F"}

# colour + line style + marker + hatch, so each series also differs in grayscale
STYLES = [
    dict(color=OI["blue"], ls="-", marker="o", hatch=""),
    dict(color=OI["vermillion"], ls="--", marker="s", hatch="//"),
    dict(color=OI["green"], ls="-.", marker="^", hatch="xx"),
    dict(color=OI["purple"], ls=":", marker="D", hatch=".."),
    dict(color=OI["orange"], ls=(0, (5, 1)), marker="v", hatch="\\\\"),
]
TAU_COLORS = [OI["gray"], OI["sky"], OI["green"], OI["black"], OI["orange"]]   # fixed tau grid, in order
RATIO_COLORS = [OI["blue"], OI["green"], OI["orange"], OI["purple"]]
RATIOS = (1, 10, 100, 1000)


def pyplot():
    """pyplot with the Agg backend (no display needed), after the style is applied."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    apply_style()
    return plt


SCALE = 1.0      # size factor of the current style: 1 for the report, about 2 for slides (see apply_style)


def apply_style(scale=None):
    """The one look of every figure. `scale` multiplies sizes only (fonts, line widths, markers), never colours or layout rules.
    Without `scale` the last value given is kept, so `pyplot()` and `save()` do not reset a slide style."""
    import matplotlib
    from cycler import cycler
    global SCALE
    if scale is not None:
        SCALE = float(scale)
    k = SCALE
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 10 * k, "axes.titlesize": 11 * k, "axes.titleweight": "bold",
        "axes.labelsize": 10.5 * k, "legend.fontsize": 9 * k, "legend.title_fontsize": 9 * k,
        "xtick.labelsize": 9 * k, "ytick.labelsize": 9 * k,
        "figure.titlesize": 12.5 * k, "figure.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.linewidth": 0.8 * k, "xtick.major.width": 0.8 * k, "ytick.major.width": 0.8 * k,
        "xtick.major.size": 3.5 * k, "ytick.major.size": 3.5 * k,
        "axes.grid": True, "grid.color": "0.78", "grid.linestyle": "-", "grid.linewidth": 0.6 * k,
        "axes.prop_cycle": cycler(color=[s["color"] for s in STYLES]),
        "lines.linewidth": 1.8 * k, "lines.markersize": 6 * k, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def new_figure(title, width=7.0, height=4.4, ncols=1, sharey=False):
    """Figure with one overall title. With ncols > 1 the title is the figure title and each axis needs its own title
    (`style_axes(..., title=...)`)."""
    plt = pyplot()
    fig, ax = plt.subplots(1, ncols, figsize=(width, height), sharey=sharey)
    fig.suptitle(title)
    return fig, ax


def percent_axis(ax, ymax=1.0, ymin=0.0):
    """Y axis in percent (values are fractions), from ymin to ymax."""
    from matplotlib.ticker import PercentFormatter
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(ymin, ymax)


def style_axes(ax, xlabel, ylabel, title=None):
    """Axis titles with units, e.g. style_axes(ax, "Age of test traces (days)", "Accuracy (%)")."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


def legend_below(ax, ncol=3, title=None, y=-0.2, **kw):
    """The one legend placement: centred under the axes, no frame. Every legend needs a title (see `check_figure`)."""
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, title=title, columnspacing=1.4, **kw)


# short forms that must not stand alone in a title, axis label, tick label or legend text
ABBREVIATIONS = ("TPR", "FPR", "tau", "τ", "std", "AoI", "AUC")


def _no_parentheses(text):
    """`text` without the parts in parentheses, where a short form is allowed after the full name."""
    prev = None
    while prev != text:
        prev, text = text, re.sub(r"\([^()]*\)", " ", text)
    return text


def _short_forms(text):
    return [a for a in ABBREVIATIONS if re.search(r"(?<![\w])" + re.escape(a) + r"(?![\w])", _no_parentheses(text))]


def check_figure(fig, name=""):
    """Raise ValueError listing every problem: a missing figure title, a missing x or y label on a visible axis, a legend
    without a title, a panel title missing when there are several panels, or a short form standing alone in any text."""
    bad = []
    axes = [a for a in fig.axes if a.get_visible()]
    st = fig._suptitle.get_text().strip() if fig._suptitle is not None else ""
    if not st:
        bad.append("no figure title")
    texts = [("figure title", st)]
    for i, a in enumerate(axes, 1):
        where = f"axis {i}"
        if not a.get_xlabel().strip():
            bad.append(f"{where}: no x label")
        if not a.get_ylabel().strip():
            bad.append(f"{where}: no y label")
        if len(axes) > 1 and not a.get_title(loc="left").strip() and not a.get_title().strip():
            bad.append(f"{where}: no panel title")
        leg = a.get_legend()
        if leg is not None:
            if not leg.get_title().get_text().strip():
                bad.append(f"{where}: legend without a title")
            texts += [(f"{where} legend", t.get_text()) for t in leg.get_texts()] + [(f"{where} legend title", leg.get_title().get_text())]
        texts += [(f"{where} x label", a.get_xlabel()), (f"{where} y label", a.get_ylabel()),
                  (f"{where} title", a.get_title(loc="left") + " " + a.get_title())]
        texts += [(f"{where} tick label", t.get_text()) for t in a.get_xticklabels() + a.get_yticklabels()]
    for where, text in texts:
        for a in _short_forms(text):
            bad.append(f"{where} uses the short form {a!r} without the full name: {text!r}")
    if bad:
        raise ValueError(f"{name or 'figure'}: " + "; ".join(bad))


def legend_note(ax, kind, text):
    """Explain a band or error bars in the legend (so the axis label stays short): kind is "band" or "bars"."""
    if kind == "band":
        ax.fill_between([], [], [], color=OI["gray"], alpha=0.3, lw=0, label=text)
    else:
        ax.plot([], [], color="black", marker="|", ms=9, mew=1.2, ls="none", label=text)


def save(fig, out_dir, name):
    """Write <out_dir>/<name>.png and .pdf, after `check_figure`. -> [png path, pdf path]."""
    check_figure(fig, name)
    plt = pyplot()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths




# ================================================================== the 14 figures
# Inputs: `res` = results.derive (summary.json), `persite` = persite.analyze (persite.json), `leak` = leakstudy.analyze
# (leakage.json). All three are plain dicts. A figure whose input is missing is skipped by `make_all` and reported.
AGE_DAYS = {"same": 0, "10d": 10, "2w": 14, "4w": 28, "6w": 42}
AGE_LABEL = {"same": "Same crawl", "10d": "10 days", "2w": "2 weeks", "4w": "4 weeks", "6w": "6 weeks"}
SEED_COLORS = [OI["blue"], OI["vermillion"], OI["green"]]
OUTCOME_COLORS = {"right": OI["green"], "wrong": OI["vermillion"], "called_unmonitored": OI["gray"],
                  "rejected": OI["sky"], "false_alarm": OI["orange"]}

FIGURES = (
    "fig01_guessing_curve", "fig02_error_concentration",
    "fig03_roc", "fig04_precision_vs_tpr", "fig05_precision_vs_base_rate", "fig06_outcomes", "fig07_tau_tuning",
    "fig08_drift_accuracy", "fig09_drift_standard", "fig10_drift90_accuracy", "fig11_drift_error_share",
    "fig12_leakage_chain", "fig13_leakage_vs_age", "fig14_leakage_open_world",
)


def expected_files(out_dir):
    """The 28 files (PNG and PDF of the 14 figures) a complete run must have under `out_dir`."""
    return [Path(out_dir) / f"{n}.{e}" for n in FIGURES for e in ("png", "pdf")]


def missing_files(out_dir):
    return [str(p) for p in expected_files(out_dir) if not p.exists() or p.stat().st_size == 0]


def _seeds(res):
    return [str(s) for s in res["seeds"]]


def _ms(st):
    """(mean, std) of a {mean, std} stat, std 0 if nan."""
    sd = st.get("std", 0.0)
    return st["mean"], 0.0 if sd != sd else sd


def _dashed():
    return (0, (2, 2))


def _legend_ax(ax, title, ncol=2, y=-0.2):
    return legend_below(ax, ncol, title, y)


# ---------------------------------------------------------------- closed world
def fig_guessing_curve(leak, out_dir, name=FIGURES[0]):
    """(1) Top-k accuracy against k for the closed-world model in every test setting (mean over seeds)."""
    from .leakstudy import LABEL, ORDER
    fig, ax = new_figure("Closed world: guessing curve", width=7.4, height=4.8)
    colors = [OI["blue"], OI["sky"], OI["green"], OI["orange"], OI["vermillion"], OI["purple"], OI["black"]]
    marks = "osv^D<>"
    Ms = set()
    for j, key in enumerate(ORDER):
        e = leak["settings"].get(key)
        if e is None:
            continue
        topk = np.asarray(e["topk"], dtype=float)
        k = np.arange(1, len(topk) + 1)
        Ms.add(e["M"])
        ax.plot(k, topk, color=colors[j % 7], ls=STYLES[j % 5]["ls"], marker=marks[j % 7], markevery=max(1, len(k) // 8), ms=4.5,
                label=LABEL[key] + (f" (number of sites M = {e['M']})" if e["M"] != 100 else ""), zorder=3)
    for M in sorted(Ms, reverse=True):
        ax.plot(np.arange(1, M + 1), np.arange(1, M + 1) / M, color=OI["gray"], lw=0.9, ls=":", zorder=1)
    ax.plot([], [], color=OI["gray"], lw=0.9, ls=":", label="Chance (k guesses out of M sites)")
    ax.set_xscale("log")
    percent_axis(ax, 1.02)
    style_axes(ax, "Number of guesses allowed, k (count, log scale)", "Probability the true site is among the k guesses (%)")
    _legend_ax(ax, "Test setting (mean over seeds)", 2)
    return save(fig, out_dir, name)


def fig_error_concentration(persite, out_dir, name=FIGURES[1]):
    """(2) Share of all closed-world errors that comes from the worst k sites, against an even spread."""
    c = persite["closed"]["curve"]
    ks = c["k"]
    fig, ax = new_figure("Closed world: errors sit on a few sites", width=7.0, height=4.6)
    st = STYLES[0]
    ax.plot(ks, c["share"], color=st["color"], ls=st["ls"], marker=st["marker"], label="Observed (mean of seeds)", zorder=3)
    ax.plot(ks, c["even"], color=OI["black"], ls=_dashed(), marker="x", label="Chance: errors spread evenly over sites", zorder=2)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    percent_axis(ax, 1.02)
    style_axes(ax, "Number of worst sites, k (count, log scale)", "Share of all errors (%)")
    _legend_ax(ax, "Where the errors fall", 1)
    return save(fig, out_dir, name)


# ---------------------------------------------------------------- open world, Standard model
def _roc_arrays(op):
    return {k: np.asarray(op["roc"][k], dtype=float) for k in ("fpr", "strict_tpr", "detection")}


def fig_roc(res, out_dir, name=FIGURES[2]):
    """(3) ROC on the test traces: strict TPR against FPR (solid), any-site detection rate (dashed), 1% FPR point marked."""
    fig, ax = new_figure("Open world, Standard model: receiver operating characteristic (ROC) curve", width=7.2, height=4.8)
    for j, s in enumerate(_seeds(res)):
        o = res["per_seed"][s]["openworld"]
        r, c = _roc_arrays(o), SEED_COLORS[j % 3]
        m = r["fpr"] > 0
        ax.plot(r["fpr"][m], r["strict_tpr"][m], color=c, ls="-", zorder=3, label=f"Strict true positive rate, seed {s}")
        ax.plot(r["fpr"][m], r["detection"][m], color=c, ls="--", lw=1.3, zorder=3)
        op = o["operating_point"]
        ax.plot([op["fpr"]], [op["strict_tpr"]], marker="o", ms=8, mfc=c, mec="black", mew=1.2, ls="none", zorder=6)
    ax.axvline(0.01, color=OI["black"], ls=":", lw=1.1, zorder=1)
    ax.plot([], [], color="0.3", ls="--", label="Detection rate (any site answered), same seed colour")
    ax.plot([], [], marker="o", ms=8, mfc="white", mec="black", ls="none", label="Chosen threshold (1% validation false positive rate)")
    ax.plot([], [], color=OI["black"], ls=":", label="1% false positive rate cap")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0], ["0.01%", "0.1%", "1%", "10%", "100%"])
    percent_axis(ax, 1.02)
    style_axes(ax, "False positive rate (%, log scale)", "True positive rate (%)")
    _legend_ax(ax, "Curve (test traces)", 2)
    return save(fig, out_dir, name)


def _prec(r, ratio):
    with np.errstate(invalid="ignore", divide="ignore"):
        return r["strict_tpr"] / (r["detection"] + ratio * r["fpr"])


def fig_precision_vs_tpr(res, out_dir, name=FIGURES[3]):
    """(4) Strict precision against strict TPR, one curve per base rate, operating point marked (every seed)."""
    fig, ax = new_figure("Open world, Standard model: precision against true positive rate", width=7.2, height=4.8)
    ratios = res["ratios"]
    for j, ratio in enumerate(ratios):
        c = RATIO_COLORS[j % 4]
        for i, s in enumerate(_seeds(res)):
            o = res["per_seed"][s]["openworld"]
            r = _roc_arrays(o)
            ax.plot(r["strict_tpr"], _prec(r, ratio), color=c, ls=STYLES[j]["ls"], lw=1.7 if i == 0 else 1.0,
                    alpha=1.0 if i == 0 else 0.45, zorder=3, label=f"{ratio}:1" if i == 0 else None)
            op = o["operating_point"]
            ax.plot([op["strict_tpr"]], [op["precision"]["strict"][str(ratio)]], marker="X", ms=9, mfc=c, mec="black", mew=0.9,
                    ls="none", zorder=6)
    ax.plot([], [], marker="X", ms=9, mfc="white", mec="black", ls="none", label="Chosen threshold (one marker per seed)")
    ax.set_xlim(0, 1.0)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    percent_axis(ax, 1.02)
    style_axes(ax, "Strict true positive rate (%)", "Strict precision (%)")
    _legend_ax(ax, "Base rate (unmonitored : monitored visits)", 3)
    return save(fig, out_dir, name)


def fig_precision_vs_base_rate(res, out_dir, name=FIGURES[4]):
    """(5) Precision against the base rate at the chosen tau: strict (solid) and detection precision (dashed)."""
    fig, ax = new_figure("Open world, Standard model: precision against base rate", width=7.2, height=4.6)
    xs = np.logspace(0, 3, 60)
    seeds = _seeds(res)

    def band(kind):
        rows = [res["per_seed"][s]["openworld"]["operating_point"] for s in seeds]
        num = lambda r: r["strict_tpr"] if kind == "strict" else r["detection"]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.array([[num(r) / (r["detection"] + x * r["fpr"]) for x in xs] for r in rows])
        return v.mean(0), (v.std(0, ddof=1) if len(rows) > 1 else np.zeros(len(xs)))
    for kind, st, label in (("strict", STYLES[0], "Strict precision"), ("detection", STYLES[1], "Detection precision (paper style)")):
        m, sd = band(kind)
        ax.fill_between(xs, m - sd, m + sd, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(xs, m, color=st["color"], ls="-" if kind == "strict" else "--", label=label, zorder=3)
        pts = res["summary"]["openworld"]["operating_point"]["precision"][kind]
        ax.plot(res["ratios"], [pts[str(r)]["mean"] for r in res["ratios"]], ls="none", marker=st["marker"], color=st["color"],
                mec="white", ms=7, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(res["ratios"], [f"{r}:1" for r in res["ratios"]])
    ax.minorticks_off()
    percent_axis(ax, 1.02)
    style_axes(ax, "Base rate (unmonitored : monitored visits, log scale)", "Precision (%, mean of seeds)")
    legend_note(ax, "band", "Band: 1 standard deviation over seeds")
    _legend_ax(ax, "Precision type", 2)
    return save(fig, out_dir, name)


def fig_outcomes(res, out_dir, name=FIGURES[5]):
    """(6) What the guesser answers at the chosen tau: monitored traces (right / wrong / called unmonitored) and unmonitored
    traces (rejected / false alarm). Mean of seeds, test traces."""
    op = res["summary"]["openworld"]["operating_point"]
    fig, ax = new_figure("Open world, Standard model: outcomes at the chosen threshold", width=7.6, height=3.8)
    rows = [("Monitored traces", [("right", "Right site", op["strict_tpr"]["mean"]), ("wrong", "Wrong site (misidentified)", op["misidentified"]["mean"]),
                                  ("called_unmonitored", "Called unmonitored", op["called_unmonitored"]["mean"])]),
            ("Unmonitored traces", [("rejected", "Rejected (called unmonitored)", op["rejected"]["mean"]),
                                    ("false_alarm", "False alarm (answered a site)", op["fpr"]["mean"])])]
    seen = {}
    for yi, (title, parts) in enumerate(rows[::-1]):
        left = 0.0
        for key, label, v in parts:
            ax.barh(yi, v, left=left, height=0.55, color=OUTCOME_COLORS[key], edgecolor="white", linewidth=0.8, zorder=3,
                    hatch={"right": "", "wrong": "//", "called_unmonitored": "..", "rejected": "..", "false_alarm": "xx"}[key])
            if v >= 0.05:
                ax.text(left + v / 2, yi, f"{100 * v:.1f}%", ha="center", va="center", fontsize=8.5, color="black",
                        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.8), zorder=5)
            seen[key] = (label + f": {100 * v:.2f}%")
            left += v
    ax.set_yticks([0, 1], [rows[1][0], rows[0][0]])
    ax.set_xlim(0, 1)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    style_axes(ax, "Share of traces (%, mean of seeds)", "Type of test trace")
    handles = [plt_patch(OUTCOME_COLORS[k], seen[k]) for k in ("right", "wrong", "called_unmonitored", "rejected", "false_alarm")]
    legend_below(ax, 2, "Outcome (share of traces)", -0.28, handles=handles)
    return save(fig, out_dir, name)


def plt_patch(color, label):
    from matplotlib.patches import Patch
    return Patch(facecolor=color, edgecolor="white", label=label)


def fig_tau_tuning(res, out_dir, name=FIGURES[6]):
    """(7) Choosing tau on the validation traces: validation FPR and strict TPR against 1 - tau, the 1% cut marked."""
    fig, ax = new_figure("Open world, Standard model: tuning the threshold on validation traces", width=7.4, height=4.8)
    for j, s in enumerate(_seeds(res)):
        o = res["per_seed"][s]["openworld"]
        t, c = o["tuning"], SEED_COLORS[j % 3]
        x = np.asarray(t["one_minus_tau"], dtype=float)
        m = x > 0
        ax.plot(x[m], np.asarray(t["fpr"])[m], color=c, ls="--", lw=1.5, zorder=3, label=f"False positive rate, seed {s}")
        ax.plot(x[m], np.asarray(t["strict_tpr"])[m], color=c, ls="-", zorder=3, label=f"Strict true positive rate, seed {s}")
        if o["one_minus_tau"] > 0:
            ax.plot([o["one_minus_tau"]] * 2, [o["valid"]["fpr"], o["valid"]["strict_tpr"]], ls="none", marker="o", ms=8, mfc=c,
                    mec="black", mew=1.1, zorder=6)
    ax.axhline(0.01, color=OI["black"], ls=":", lw=1.1, zorder=1)
    ax.plot([], [], color=OI["black"], ls=":", label="1% false positive rate cap")
    ax.plot([], [], marker="o", ms=8, mfc="white", mec="black", ls="none", label="Chosen threshold")
    ax.set_xscale("log")
    ax.invert_xaxis()
    percent_axis(ax, 1.02)
    style_axes(ax, "One minus the confidence threshold (log scale; the threshold grows to the right)", "Share of validation traces (%)")
    _legend_ax(ax, "Curve (validation traces)", 3)
    return save(fig, out_dir, name)


# ---------------------------------------------------------------- relaxations
def _ages(d, keys=("same", "10d", "2w", "4w", "6w")):
    return [a for a in keys if a in d]


def fig_drift_accuracy(res, out_dir, name=FIGURES[7]):
    """(8) Closed-world accuracy against the age of the test traces."""
    d = res["summary"]["drift"]["closed"]
    ages = _ages(d)
    days = [AGE_DAYS[a] for a in ages]
    m = np.array([d[a]["accuracy"]["mean"] for a in ages])
    sd = np.array([_ms(d[a]["accuracy"])[1] for a in ages])
    fig, ax = new_figure("Closed world: accuracy against the age of the test traces", width=7.0, height=4.4)
    st = STYLES[0]
    ax.fill_between(days, m - sd, m + sd, color=st["color"], alpha=0.18, lw=0, zorder=2)
    ax.plot(days, m, color=st["color"], ls=st["ls"], marker=st["marker"], zorder=3, label="Closed-world Deep Fingerprinting (mean of seeds; band = 1 standard deviation)")
    for x, y in zip(days, m):
        ax.text(x, y + 0.012, f"{100 * y:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(days, [AGE_LABEL[a] for a in ages], rotation=20, ha="right")
    percent_axis(ax, 1.05, max(0.0, np.floor((m.min() - sd.max() - 0.05) * 20) / 20))
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Accuracy (%)")
    _legend_ax(ax, "Model", 1, -0.3)
    return save(fig, out_dir, name)


def fig_drift_standard(res, out_dir, name=FIGURES[8]):
    """(9) Standard model under drift at the fixed tau: shares right site / wrong site / called unmonitored."""
    d = res["summary"]["drift"]["standard"]
    ages = _ages(d)
    days = [AGE_DAYS[a] for a in ages]
    fig, ax = new_figure("Open world, Standard model: outcomes under drift at the fixed threshold", width=7.2, height=4.6)
    for j, (key, label) in enumerate((("right", "Right site"), ("wrong", "Wrong site (misidentified)"), ("called_unmonitored", "Called unmonitored"))):
        st = STYLES[j]
        m = np.array([d[a][key]["mean"] for a in ages])
        sd = np.array([_ms(d[a][key])[1] for a in ages])
        ax.fill_between(days, m - sd, m + sd, color=OUTCOME_COLORS[key], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, m, color=OUTCOME_COLORS[key], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    ax.set_xticks(days, [AGE_LABEL[a] for a in ages], rotation=20, ha="right")
    percent_axis(ax, 1.02)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Share of monitored traces (%, mean of seeds)")
    legend_note(ax, "band", "Band: 1 standard deviation over seeds")
    _legend_ax(ax, "Outcome for monitored traces", 2, -0.3)
    return save(fig, out_dir, name)


def fig_drift90_accuracy(res, out_dir, name=FIGURES[9]):
    """(10) 100-class accuracy of the closed-world model on the same crawl, 6 weeks later and on the two Drift90 sets."""
    s = res["summary"]
    items = [("Same-crawl AWF", s["closed"]["accuracy"], 0)]
    if "6w" in s["drift"]["closed"]:
        items.append(("AWF, 6 weeks later", s["drift"]["closed"]["6w"]["accuracy"], 1))
    for key, label in (("superior", "Drift90 superior"), ("inferior", "Drift90 inferior")):
        if key in s["crossdata"]:
            items.append((label, s["crossdata"][key]["accuracy"], 2))
    fig, ax = new_figure("Accuracy on other crawls (100 classes)", width=7.4, height=4.6)
    x = np.arange(len(items))
    for xi, (label, st_, g) in zip(x, items):
        m, sd = _ms(st_)
        st = STYLES[g]
        ax.bar(xi, m, 0.7, yerr=sd, capsize=3, color=st["color"], hatch=st["hatch"], edgecolor="white", linewidth=0.6,
               error_kw={"elinewidth": 1.0}, zorder=3)
        ax.text(xi, m + sd + 0.015, f"{100 * m:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(0.01, color=OI["black"], ls=_dashed(), lw=1.2, zorder=4, label="Chance (1 of 100 sites)")
    ax.set_xticks(x, [i[0] for i in items], rotation=15, ha="right")
    percent_axis(ax, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="x", visible=False)
    style_axes(ax, "Test set (crawl)", "Accuracy (%, mean of seeds)")
    legend_note(ax, "bars", "Error bar: 1 standard deviation over seeds")
    _legend_ax(ax, "Reference", 1, -0.3)
    return save(fig, out_dir, name)


def fig_drift_error_share(persite, out_dir, name=FIGURES[10]):
    """(11) Share of the errors that comes from the worst 5 sites at each age, against the chance level."""
    d = persite["drift"]
    ages = d["ages"]
    obs = [d["by_age"][a]["summary"]["top5_share"]["mean"] for a in ages]
    even = [d["by_age"][a]["summary"]["even_top5"]["mean"] for a in ages]
    fig, ax = new_figure("Closed world under drift: errors from the worst 5 sites", width=7.0, height=4.4)
    x = np.arange(len(ages))
    ax.bar(x - 0.2, obs, 0.38, color=STYLES[0]["color"], label="Worst 5 sites (observed)", zorder=3)
    ax.bar(x + 0.2, even, 0.38, color="white", edgecolor=OI["black"], hatch=STYLES[1]["hatch"], label="Chance (errors spread evenly)", zorder=3)
    ax.set_xticks(x, [AGE_LABEL[a] for a in ages])
    percent_axis(ax, 1.0)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Share of all errors (%)")
    _legend_ax(ax, "Share of errors from 5 sites", 2, -0.22)
    return save(fig, out_dir, name)


# ---------------------------------------------------------------- leakage
CHAIN = (("mi_fano", "Fano bound"), ("mi_ce", "Cross-entropy bound"), ("mi_plugin", "Plug-in mutual information I(X; guess)"),
         ("leakage_acc", "log2(M x accuracy) bound"), ("leakage_cm", "Maximal leakage"))


def fig_leakage_chain(leak, out_dir, name=FIGURES[11]):
    """(12) Closed world: the bound chain (bits) in each test setting, with log2 M."""
    from .leakstudy import ORDER, SHORT
    keys = [k for k in ORDER if k in leak["settings"]]
    fig, ax = new_figure("Closed world: bits leaked by setting", width=9.4, height=4.9)
    x = np.arange(len(keys))
    w = 0.84 / len(CHAIN)
    for j, (stat, label) in enumerate(CHAIN):
        st = STYLES[j]
        mean = np.array([leak["settings"][k]["point"][stat]["mean"] for k in keys])
        lo = np.array([leak["settings"][k]["ci"][stat][0] for k in keys])
        hi = np.array([leak["settings"][k]["ci"][stat][1] for k in keys])
        ax.bar(x - 0.42 + w * (j + 0.5), mean, w * 0.92, color=st["color"], hatch=st["hatch"], edgecolor="white", linewidth=0.5,
               label=label, zorder=3, yerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], capsize=1.5, error_kw={"elinewidth": 0.8})
    log2m = [leak["settings"][k]["log2M"] for k in keys]
    for xi, v in zip(x, log2m):
        ax.hlines(v, xi - 0.45, xi + 0.45, color=OI["black"], ls=_dashed(), lw=1.2, zorder=4)
    ax.plot([], [], color=OI["black"], ls=_dashed(), lw=1.2, label="log2 M (most that can leak)")
    ax.set_xticks(x, [SHORT[k] for k in keys], rotation=20, ha="right")
    ax.set_ylim(0, max(log2m) * 1.06)
    style_axes(ax, "Test setting", "Information leaked (bits)")
    legend_note(ax, "bars", "Error bar: 95% bootstrap interval")
    ax.grid(axis="x", visible=False)
    legend_below(ax, 3, "Leakage measure", -0.34)
    return save(fig, out_dir, name)


def fig_leakage_vs_age(leak, out_dir, name=FIGURES[12]):
    """(13) Closed world: leakage against the age of the test traces (same crawl, 10d, 2w, 4w, 6w)."""
    ages = [a for a in ("closed", "10d", "2w", "4w", "6w") if a in leak["settings"]]
    days = [0 if a == "closed" else AGE_DAYS[a] for a in ages]
    fig, ax = new_figure("Closed world: leakage against the age of the test traces", width=7.2, height=4.8)
    for j, (stat, label) in enumerate((("leakage_cm", "Maximal leakage"), ("mi_plugin", "Plug-in mutual information I(X; guess)"),
                                       ("mi_ce", "Cross-entropy bound"), ("mi_fano", "Fano bound"))):
        st = STYLES[j]
        m = np.array([leak["settings"][a]["point"][stat]["mean"] for a in ages])
        lo = np.array([leak["settings"][a]["ci"][stat][0] for a in ages])
        hi = np.array([leak["settings"][a]["ci"][stat][1] for a in ages])
        ax.fill_between(days, lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, m, color=st["color"], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    log2m = [leak["settings"][a]["log2M"] for a in ages]
    ax.plot(days, log2m, color=OI["black"], ls=":", lw=1.2, label="log2 M", zorder=2)
    ax.set_xticks(days, ["Same crawl" if d == 0 else f"{d} d" for d in days])
    ax.set_ylim(0, max(log2m) * 1.04)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Information leaked (bits)")
    legend_note(ax, "band", "Band: 95% bootstrap interval")
    _legend_ax(ax, "Leakage measure", 3, -0.2)
    return save(fig, out_dir, name)


def fig_leakage_open_world(leak, out_dir, name=FIGURES[13]):
    """(14) Open world, Standard model: maximal leakage (any prior with the same support) and the mutual-information bounds at
    base rates 1:1 and 100:1. The answer set is 100 sites plus "unmonitored" (101 values)."""
    o = leak["open_world"]
    fig, ax = new_figure("Open world, Standard model: bits leaked", width=8.0, height=4.8)
    ml = o["max_leakage"]
    ax.bar(0, ml["point"]["mean"], 0.6, color=OI["black"], edgecolor="white", zorder=3,
           yerr=[[max(ml["point"]["mean"] - ml["ci"][0], 0)], [max(ml["ci"][1] - ml["point"]["mean"], 0)]], capsize=3, error_kw={"elinewidth": 1.0})
    ax.hlines(o["log2K"], -0.4, 0.4, color=OI["black"], ls=_dashed(), lw=1.2, zorder=4)
    labels, pos = ["Maximal leakage\n(any prior)"], [0]
    bars = (("mi_fano", "Fano bound", 0), ("mi_ce", "Cross-entropy bound", 1), ("mi_plugin", "Plug-in mutual information I(X; guess)", 2))
    for gi, q in enumerate(map(str, o["ratios"])):
        base = 3.2 + gi * 3.8
        e = o["by_ratio"][q]
        for stat, label, j in bars:
            xi = base + j * 0.95 - 0.95
            m, ci = e[stat]["point"]["mean"], e[stat]["ci"]
            ax.bar(xi, m, 0.85, color=STYLES[j]["color"], hatch=STYLES[j]["hatch"], edgecolor="white", linewidth=0.5, zorder=3,
                   label=label if gi == 0 else None, yerr=[[max(m - ci[0], 0)], [max(ci[1] - m, 0)]], capsize=2, error_kw={"elinewidth": 0.9})
        ax.hlines(e["entropy"], base - 1.4, base + 1.4, color=OI["vermillion"], ls=_dashed(), lw=1.3, zorder=4)
        labels.append(f"Base rate {q}:1")
        pos.append(base)
    ax.plot([], [], color=OI["black"], ls=_dashed(), lw=1.2, label=f"log2 {o['K']} (most that can leak, any prior)")
    ax.plot([], [], color=OI["vermillion"], ls=_dashed(), lw=1.3, label="Entropy of the prior H(X) (most mutual information)")
    ax.set_xticks(pos, labels)
    ax.set_ylim(0, o["log2K"] * 1.06)
    ax.grid(axis="x", visible=False)
    style_axes(ax, "Prior over the sites (base rate, unmonitored : monitored visits)", "Information leaked (bits)")
    legend_note(ax, "bars", "Error bar: 95% bootstrap interval")
    legend_below(ax, 2, "Leakage measure", -0.2)
    return save(fig, out_dir, name)


# ---------------------------------------------------------------- all of them
def make_all(res, persite, leak, out_dir):
    """Draw every figure whose inputs exist. -> ({name: [png, pdf]}, [names that could not be drawn, with the reason])."""
    jobs = {
        FIGURES[0]: (lambda: fig_guessing_curve(leak, out_dir), leak and leak.get("settings")),
        FIGURES[1]: (lambda: fig_error_concentration(persite, out_dir), persite and persite.get("closed")),
        FIGURES[2]: (lambda: fig_roc(res, out_dir), res), FIGURES[3]: (lambda: fig_precision_vs_tpr(res, out_dir), res),
        FIGURES[4]: (lambda: fig_precision_vs_base_rate(res, out_dir), res), FIGURES[5]: (lambda: fig_outcomes(res, out_dir), res),
        FIGURES[6]: (lambda: fig_tau_tuning(res, out_dir), res),
        FIGURES[7]: (lambda: fig_drift_accuracy(res, out_dir), res), FIGURES[8]: (lambda: fig_drift_standard(res, out_dir), res),
        FIGURES[9]: (lambda: fig_drift90_accuracy(res, out_dir), res),
        FIGURES[10]: (lambda: fig_drift_error_share(persite, out_dir), persite and persite.get("drift")),
        FIGURES[11]: (lambda: fig_leakage_chain(leak, out_dir), leak and leak.get("settings")),
        FIGURES[12]: (lambda: fig_leakage_vs_age(leak, out_dir), leak and leak.get("settings")),
        FIGURES[13]: (lambda: fig_leakage_open_world(leak, out_dir), leak and leak.get("open_world")),
    }
    done, failed = {}, []
    for name, (fn, ok) in jobs.items():
        if not ok:
            failed.append(f"{name}: input missing")
            continue
        try:
            done[name] = fn()
        except Exception as exc:                      # report, never hide: the pipeline checks the files afterwards
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    return done, failed
