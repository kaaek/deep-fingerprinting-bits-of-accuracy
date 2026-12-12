"""The 14 Matplotlib figures of the report, in one academic style (`apply_style`) and one palette (grey, blue, orange, vermillion, green; colorblind safe).

Every function takes the plain result dicts (the files results.py, persite.py and leakstudy.py write) and returns the saved
paths: no file reading, no model. Each figure is written as a PNG for viewing and the report, and as a PDF for vector use,
under the same folder and name. `FIGURES` lists the 14 names in report order; `expected_files` lists the 28 files.

    from df_repro import figures
    figures.make_all(summary, persite, leakage, "runs/v2/figures")      # -> ({name: [png, pdf]}, [failures])

To add a figure, use `new_figure` / `style_axes` / `save` and the `STYLES` list, so it looks like the others.
Every figure needs a title, a full x label and y label on every axis (units where a unit exists, e.g. "Accuracy (%)"), and a
title on every legend. `check_figure` enforces this inside `save`: a figure that breaks a rule is not written and `make_all`
reports it. Short forms such as TPR, FPR or tau may only appear in parentheses after the full name.

`apply_style(scale)` scales every size (fonts, lines, markers) for slides; colours, fonts, spines and grid do not change.
Look: serif font, left and bottom spines, light y grid, hatched bars with a white edge, black error bars (standard deviation
over seeds), no value labels on the plot, a frameless titled legend above the axes, one regular-weight title and a grey caption
line at the bottom left that says what the marks mean (`new_figure(..., caption=...)`, placed by `finish`, which `save` calls).
The numbers plotted are the numbers passed in: nothing is smoothed or re-fitted here, except the precision curves, which
are the closed formulas strict precision = strict TPR / (detection rate + r * FPR) and detection precision =
detection rate / (detection rate + r * FPR).
"""
import re
import textwrap
from pathlib import Path

import numpy as np

# Okabe-Ito colours (Okabe and Ito 2008), the five used by the figures, plus the old names for code that imports OI.
COLORS = {"grey": "#999999", "blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "green": "#009E73",
          "black": "#000000"}
GRID, NOTE = "#dddddd", "#444444"          # grid lines; caption and annotation text
OI = {**COLORS, "sky": "#56B4E9", "yellow": "#F0E442", "purple": "#CC79A7", "gray": "#999999"}

# colour + line style + marker + hatch, so each series also differs in grayscale (hatch pattern is tied to the series)
STYLES = [
    dict(color=COLORS["blue"], ls="-", marker="o", hatch="//"),
    dict(color=COLORS["orange"], ls="--", marker="^", hatch="\\\\"),
    dict(color=COLORS["vermillion"], ls="-.", marker="v", hatch="xx"),
    dict(color=COLORS["green"], ls=":", marker="D", hatch=".."),
    dict(color=COLORS["grey"], ls=(0, (5, 1)), marker="s", hatch=""),
]
SERIES7 = [COLORS[k] for k in ("blue", "orange", "vermillion", "green", "grey", "black")] + [NOTE]   # up to seven lines
TAU_COLORS = [COLORS["grey"], COLORS["blue"], COLORS["green"], COLORS["black"], COLORS["orange"]]   # fixed tau grid, in order
RATIO_COLORS = [COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["vermillion"]]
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
        "mathtext.fontset": "dejavuserif", "font.size": 10 * k, "axes.titlesize": 10 * k, "axes.titleweight": "normal",
        "axes.labelsize": 10 * k, "legend.fontsize": 9 * k, "legend.title_fontsize": 9 * k,
        "xtick.labelsize": 10 * k, "ytick.labelsize": 10 * k,
        "figure.titlesize": 11 * k, "figure.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.linewidth": 0.8 * k, "xtick.major.width": 0.8 * k, "ytick.major.width": 0.8 * k,
        "xtick.major.size": 3.5 * k, "ytick.major.size": 3.5 * k, "hatch.linewidth": 0.6 * k,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linestyle": "-", "grid.linewidth": 0.7 * k,
        "axes.prop_cycle": cycler(color=[s["color"] for s in STYLES]),
        "lines.linewidth": 1.6 * k, "lines.markersize": 5 * k, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 170, "pdf.fonttype": 42,
    })


def new_figure(title, width=7.4, height=4.4, ncols=1, sharey=False, caption=None):
    """Figure with one short title (regular weight, left aligned, one line). The method qualifier ("Open world, Standard model")
    and what the marks mean go in `caption`, a grey note at the bottom left. With ncols > 1 each axis also needs its own title
    (`style_axes(..., title=...)`)."""
    plt = pyplot()
    fig, ax = plt.subplots(1, ncols, figsize=(width, height), sharey=sharey)
    fig.suptitle(title, x=0.01, ha="left", va="top")
    fig._df_caption = caption
    return fig, ax


def caption(fig, text):
    """Grey caption at the bottom left (what the bars, bands, error bars and dots mean, n and seeds). Placed by `finish`."""
    fig._df_caption = text


def finish(fig):
    """Lay the figure out: title at the top left, caption at the bottom left, `tight_layout` in between. `save` calls this;
    call it before `savefig` in code that saves by hand."""
    W, H = fig.get_size_inches()
    text = getattr(fig, "_df_caption", None)
    old = getattr(fig, "_df_caption_artist", None)
    if old is not None:
        old.remove()
        fig._df_caption_artist = None
    bottom = 0.0
    if text:
        wrapped = textwrap.fill(text, max(40, int(W * 15.5 / max(SCALE, 1))))
        fig._df_caption_artist = fig.text(0.01, 0.01, wrapped, fontsize=7.5 * SCALE, color=NOTE, va="bottom", ha="left")
        bottom = (0.07 + 0.145 * wrapped.count("\n") * SCALE + 0.1 * SCALE) / H + 0.01
    if fig._suptitle is not None:
        fig._suptitle.set_position((0.01, 1 - 0.06 / H))
    fig.tight_layout(rect=(0, bottom, 1, 1))           # tight_layout reserves the room of the title itself


def percent_axis(ax, ymax=1.0, ymin=0.0):
    """Y axis for fractions shown as plain numbers 0 to 100 (the unit "(%)" is in the axis label), from ymin to ymax."""
    ax.yaxis.set_major_formatter(plain_percent())
    ax.set_ylim(ymin, ymax)


def plain_percent():
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: f"{100 * v:.0f}")


def bar_style(style, color=None):
    """Bar arguments of a series: its colour, its hatch (white lines on the fill), no edge line."""
    c, h = color or style["color"], style["hatch"]
    return dict(color=c, hatch=h, edgecolor="white" if h else c, linewidth=0)


ERR = dict(capsize=2.5, error_kw={"elinewidth": 0.9})      # black error bars: standard deviation over seeds


def seed_dots(ax, x, values, w=0.16, **kw):
    """One black dot per seed on a bar at x, spread sideways."""
    values = np.asarray(values, dtype=float)
    xs = x + np.linspace(-1, 1, len(values)) * w * 0.18 if len(values) > 1 else np.array([x], dtype=float)
    ax.scatter(xs, values, s=9, c="black", linewidths=0, zorder=4, **kw)


def wrap_label(text):
    """Two-line tick label: the last word goes on the second line."""
    words = text.split()
    return text if len(words) < 2 else " ".join(words[:-1]) + "\n" + words[-1]


def style_axes(ax, xlabel, ylabel, title=None):
    """Axis titles with units, e.g. style_axes(ax, "Age of test traces (days)", "Accuracy (%)")."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


def legend_top(ax, ncol=3, title=None, loc="upper center", anchor=(0.5, 1.02), **kw):
    """The one legend placement: centred above the axes, no frame. Every legend needs a title (see `check_figure`)."""
    if loc == "upper center":
        loc = "lower center"
    return ax.legend(loc=loc, bbox_to_anchor=anchor, ncol=ncol, title=title, columnspacing=1.4, frameon=False, **kw)


def legend_corner(ax, title=None, loc="lower right", **kw):
    """Legend in an empty corner of the plot, no frame, with a title."""
    return ax.legend(loc=loc, title=title, frameon=False, **kw)


def legend_below(ax, ncol=3, title=None, y=None, **kw):
    """Kept for old callers: the legend now sits above the axes (`y` is ignored)."""
    return legend_top(ax, ncol, title, **kw)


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
    """Raise ValueError listing every problem: a missing figure title, a missing x label on an axis with x ticks, a missing y label, a legend
    without a title, a panel title missing when there are several panels, or a short form standing alone in any text."""
    bad = []
    axes = [a for a in fig.axes if a.get_visible()]
    st = fig._suptitle.get_text().strip() if fig._suptitle is not None else ""
    if not st:
        bad.append("no figure title")
    texts = [("figure title", st)]
    for i, a in enumerate(axes, 1):
        where = f"axis {i}"
        if not a.get_xlabel().strip() and len(a.get_xticks()):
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
        ax.fill_between([], [], [], color=COLORS["grey"], alpha=0.3, lw=0, label=text)
    else:
        ax.plot([], [], color="black", marker="|", ms=9, mew=0.9, ls="none", label=text)


def save(fig, out_dir, name):
    """Write <out_dir>/<name>.png and .pdf, after `check_figure`. -> [png path, pdf path]."""
    check_figure(fig, name)
    plt = pyplot()
    finish(fig)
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
SEED_COLORS = [COLORS["blue"], COLORS["vermillion"], COLORS["green"]]
OUTCOME_COLORS = {"right": COLORS["green"], "wrong": COLORS["vermillion"], "called_unmonitored": COLORS["grey"],
                  "rejected": COLORS["blue"], "false_alarm": COLORS["orange"]}
OUTCOME_HATCH = {"right": "", "wrong": "xx", "called_unmonitored": "", "rejected": "//", "false_alarm": ".."}

FIGURES = (
    "fig01_guessing_curve", "fig02_error_concentration",
    "fig03_roc", "fig04_precision_vs_tpr", "fig05_precision_vs_base_rate", "fig06_outcomes", "fig07_tau_tuning",
    "fig08_drift_accuracy", "fig09_drift_standard", "fig10_drift90_accuracy", "fig11_drift_error_share",
    "fig12_leakage_chain", "fig13_leakage_vs_age", "fig14_leakage_open_world",
    "fig15_leakage_bars", "fig16_leakage_vs_base_rate", "fig17_leakage_closed_world",
)


def expected_files(out_dir):
    """The PNG and PDF files of every figure in FIGURES a complete run must have under `out_dir`."""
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
    fig, ax = new_figure("Guessing curve", width=7.4, height=5.2, caption="Closed world, 100 sites. Each line is the mean over seeds of the share of test traces whose true site is among the k best guesses; dotted grey lines are chance.")
    colors = SERIES7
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
        ax.plot(np.arange(1, M + 1), np.arange(1, M + 1) / M, color=COLORS["grey"], lw=0.9, ls=":", zorder=1)
    ax.plot([], [], color=COLORS["grey"], lw=0.9, ls=":", label="Chance (k guesses out of M sites)")
    ax.set_xscale("log")
    percent_axis(ax, 1.02)
    style_axes(ax, "Number of guesses allowed, k (count, log scale)", "Probability the true site is\namong the k guesses (%)")
    _legend_ax(ax, "Test setting (mean over seeds)", 2)
    return save(fig, out_dir, name)


def fig_error_concentration(persite, out_dir, name=FIGURES[1]):
    """(2) Share of all closed-world errors that comes from the worst k sites, against an even spread."""
    c = persite["closed"]["curve"]
    ks = c["k"]
    fig, ax = new_figure("Errors sit on a few sites", caption="Closed world, 100 sites. Share of all errors that comes from the k worst sites (mean over seeds); the dashed line is the share if errors spread evenly.")
    st = STYLES[0]
    ax.plot(ks, c["share"], color=st["color"], ls=st["ls"], marker=st["marker"], label="Observed (mean of seeds)", zorder=3)
    ax.plot(ks, c["even"], color=COLORS["black"], ls=_dashed(), marker="x", label="Chance: errors spread evenly over sites", zorder=2)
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
    fig, ax = new_figure("Receiver operating characteristic (ROC) curve", width=7.4, height=4.6, caption="Open world, Standard model, test traces. Solid lines: strict true positive rate; dashed lines: detection rate; one colour per seed. Circles mark the threshold chosen on validation traces.")
    for j, s in enumerate(_seeds(res)):
        o = res["per_seed"][s]["openworld"]
        r, c = _roc_arrays(o), SEED_COLORS[j % 3]
        m = r["fpr"] > 0
        ax.plot(r["fpr"][m], r["strict_tpr"][m], color=c, ls="-", zorder=3, label=f"Strict true positive rate, seed {s}")
        ax.plot(r["fpr"][m], r["detection"][m], color=c, ls="--", lw=1.3, zorder=3)
        op = o["operating_point"]
        ax.plot([op["fpr"]], [op["strict_tpr"]], marker="o", ms=8, mfc=c, mec="black", mew=1.2, ls="none", zorder=6)
    ax.axvline(0.01, color=COLORS["black"], ls=":", lw=1.1, zorder=1)
    ax.plot([], [], color="0.3", ls="--", label="Detection rate (any site answered), same seed colour")
    ax.plot([], [], marker="o", ms=8, mfc="white", mec="black", ls="none", label="Chosen threshold (1% validation false positive rate)")
    ax.plot([], [], color=COLORS["black"], ls=":", label="1% false positive rate cap")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0], ["0.01", "0.1", "1", "10", "100"])
    percent_axis(ax, 1.02)
    style_axes(ax, "False positive rate (%, log scale)", "True positive rate (%)")
    _legend_ax(ax, "Curve (test traces)", 2)
    return save(fig, out_dir, name)


def _prec(r, ratio):
    with np.errstate(invalid="ignore", divide="ignore"):
        return r["strict_tpr"] / (r["detection"] + ratio * r["fpr"])


def fig_precision_vs_tpr(res, out_dir, name=FIGURES[3]):
    """(4) Strict precision against strict TPR, one curve per base rate, operating point marked (every seed)."""
    fig, ax = new_figure("Precision against true positive rate", width=7.4, height=4.6, caption="Open world, Standard model. One curve per base rate; thin lines are the other seeds. X marks the threshold chosen on validation traces, one marker per seed.")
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
    ax.xaxis.set_major_formatter(plain_percent())
    percent_axis(ax, 1.02)
    style_axes(ax, "Strict true positive rate (%)", "Strict precision (%)")
    _legend_ax(ax, "Base rate (unmonitored : monitored visits)", 3)
    return save(fig, out_dir, name)


def fig_precision_vs_base_rate(res, out_dir, name=FIGURES[4]):
    """(5) Precision against the base rate at the chosen tau: strict (solid) and detection precision (dashed)."""
    fig, ax = new_figure("Precision against base rate", width=7.4, height=4.4, caption="Open world, Standard model, at the chosen threshold. Lines: mean over seeds; bands: 1 standard deviation; markers: the four base rates tested.")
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
    fig, ax = new_figure("Outcomes at the chosen threshold", width=7.4, height=3.9, caption="Open world, Standard model, test traces, mean over seeds. Each bar adds up to 100% of the traces of its type.")
    rows = [("Monitored traces", [("right", "Right site", op["strict_tpr"]["mean"]), ("wrong", "Wrong site (misidentified)", op["misidentified"]["mean"]),
                                  ("called_unmonitored", "Called unmonitored", op["called_unmonitored"]["mean"])]),
            ("Unmonitored traces", [("rejected", "Rejected (called unmonitored)", op["rejected"]["mean"]),
                                    ("false_alarm", "False alarm (answered a site)", op["fpr"]["mean"])])]
    seen = {}
    for yi, (title, parts) in enumerate(rows[::-1]):
        left = 0.0
        for key, label, v in parts:
            ax.barh(yi, v, left=left, height=0.55, zorder=3,
                    **bar_style(dict(color=OUTCOME_COLORS[key], hatch=OUTCOME_HATCH[key])))
            seen[key] = (label + f": {100 * v:.2f}%")
            left += v
    ax.set_yticks([0, 1], [rows[1][0], rows[0][0]])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plain_percent())
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    style_axes(ax, "Share of traces (%, mean of seeds)", "Type of test trace")
    handles = [plt_patch(OUTCOME_COLORS[k], seen[k], OUTCOME_HATCH[k]) for k in ("right", "wrong", "called_unmonitored", "rejected", "false_alarm")]
    legend_top(ax, 2, "Outcome (share of traces)", handles=handles)
    return save(fig, out_dir, name)


def plt_patch(color, label, hatch=""):
    from matplotlib.patches import Patch
    return Patch(facecolor=color, edgecolor="white" if hatch else color, hatch=hatch, linewidth=0, label=label)


def fig_tau_tuning(res, out_dir, name=FIGURES[6]):
    """(7) Choosing tau on the validation traces: validation FPR and strict TPR against 1 - tau, the 1% cut marked."""
    fig, ax = new_figure("Tuning the threshold on validation traces", width=7.4, height=4.6, caption="Open world, Standard model, validation traces. Solid lines: strict true positive rate; dashed lines: false positive rate; one colour per seed. Circles mark the chosen threshold.")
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
    ax.axhline(0.01, color=COLORS["black"], ls=":", lw=1.1, zorder=1)
    ax.plot([], [], color=COLORS["black"], ls=":", label="1% false positive rate cap")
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
    fig, ax = new_figure("Accuracy against the age of the test traces", caption="Closed world, 100 sites. Line: mean over seeds; band: 1 standard deviation.")
    st = STYLES[0]
    ax.fill_between(days, m - sd, m + sd, color=st["color"], alpha=0.18, lw=0, zorder=2)
    ax.plot(days, m, color=st["color"], ls=st["ls"], marker=st["marker"], zorder=3, label="Closed-world Deep Fingerprinting (mean of seeds; band = 1 standard deviation)")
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
    fig, ax = new_figure("Outcomes under drift at the fixed threshold", caption="Open world, Standard model, monitored traces. Lines: mean over seeds; bands: 1 standard deviation.")
    for j, (key, label) in enumerate((("right", "Right site"), ("wrong", "Wrong site (misidentified)"), ("called_unmonitored", "Called unmonitored"))):
        st = STYLES[j]
        m = np.array([d[a][key]["mean"] for a in ages])
        sd = np.array([_ms(d[a][key])[1] for a in ages])
        ax.fill_between(days, m - sd, m + sd, color=OUTCOME_COLORS[key], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, m, color=OUTCOME_COLORS[key], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    ax.set_xticks(days, [AGE_LABEL[a] for a in ages], rotation=20, ha="right")
    percent_axis(ax, 1.02)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Share of monitored traces\n(%, mean of seeds)")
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
    fig, ax = new_figure("Accuracy on other crawls", caption="Closed world, 100 classes. Bars: mean over seeds; error bars: 1 standard deviation over seeds.")
    x = np.arange(len(items))
    for xi, (label, st_, g) in zip(x, items):
        m, sd = _ms(st_)
        ax.bar(xi, m, 0.62, yerr=sd, zorder=3, **ERR, **bar_style(STYLES[g]))
    ax.axhline(0.01, color=COLORS["black"], ls=_dashed(), lw=1.2, zorder=4, label="Chance (1 of 100 sites)")
    ax.set_xticks(x, [wrap_label(i[0]) for i in items])
    percent_axis(ax, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style_axes(ax, "Test set (crawl)", "Accuracy (%, mean of seeds)")
    legend_note(ax, "bars", "Error bar: 1 standard deviation over seeds")
    _legend_ax(ax, "Reference", 2)
    return save(fig, out_dir, name)


def fig_drift_error_share(persite, out_dir, name=FIGURES[10]):
    """(11) Share of the errors that comes from the worst 5 sites at each age, against the chance level."""
    d = persite["drift"]
    ages = d["ages"]
    obs = [d["by_age"][a]["summary"]["top5_share"]["mean"] for a in ages]
    even = [d["by_age"][a]["summary"]["even_top5"]["mean"] for a in ages]
    fig, ax = new_figure("Errors from the worst 5 sites under drift", caption="Closed world, 100 sites. Share of all errors that comes from the 5 worst sites, mean over seeds.")
    x = np.arange(len(ages))
    ax.bar(x - 0.2, obs, 0.37, label="Worst 5 sites (observed)", zorder=3, **bar_style(STYLES[0]))
    ax.bar(x + 0.2, even, 0.37, label="Chance (errors spread evenly)", zorder=3, **bar_style(STYLES[4]))
    ax.set_xticks(x, [AGE_LABEL[a] for a in ages])
    percent_axis(ax, 1.0)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Share of all errors (%)")
    _legend_ax(ax, "Share of errors from 5 sites", 2)
    return save(fig, out_dir, name)


# ---------------------------------------------------------------- leakage
CHAIN = (("mi_fano", "Fano bound"), ("mi_ce", "Cross-entropy bound"), ("mi_plugin", "Plug-in mutual information I(X; guess)"),
         ("leakage_acc", "log2(M x accuracy) bound"), ("leakage_cm", "Maximal leakage"))


def _chain_bars(leak, keys, labels, title, caption, out_dir, name, width, height, rotate, xaxis=True):
    """Grouped bars of the whole bound chain for the settings `keys`, with log2 M and bootstrap error bars."""
    fig, ax = new_figure(title, width=width, height=height, caption=caption)
    x = np.arange(len(keys))
    w = 0.84 / len(CHAIN)
    for j, (stat, label) in enumerate(CHAIN):
        st = STYLES[j]
        mean = np.array([leak["settings"][k]["point"][stat]["mean"] for k in keys])
        lo = np.array([leak["settings"][k]["ci"][stat][0] for k in keys])
        hi = np.array([leak["settings"][k]["ci"][stat][1] for k in keys])
        ax.bar(x - 0.42 + w * (j + 0.5), mean, w * 0.92, label=label, zorder=3, yerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], **ERR, **bar_style(st))
    log2m = [leak["settings"][k]["log2M"] for k in keys]
    for xi, v in zip(x, log2m):
        ax.hlines(v, xi - 0.45, xi + 0.45, color=COLORS["black"], ls=_dashed(), lw=1.2, zorder=4)
    ax.plot([], [], color=COLORS["black"], ls=_dashed(), lw=1.2, label="log2 M (most that can be revealed)")
    if rotate:
        ax.set_xticks(x, labels, rotation=20, ha="right")
    else:
        ax.set_xticks(x, labels)
    ax.set_ylim(0, max(log2m) * 1.06)
    style_axes(ax, "Test setting" if xaxis else "", "Bits")
    if not xaxis:
        ax.set_xticks([])
    legend_note(ax, "bars", "Error bar: 95% bootstrap interval")
    _legend_ax(ax, "Quantity", 3)
    return save(fig, out_dir, name)


def fig_leakage_chain(leak, out_dir, name=FIGURES[11]):
    """(12) Closed world: the bound chain (bits) in each test setting, with log2 M."""
    from .leakstudy import ORDER, SHORT
    keys = [k for k in ORDER if k in leak["settings"]]
    return _chain_bars(leak, keys, [SHORT[k] for k in keys], "Bits by test setting",
                       "Closed world, 100 sites. Bars: mean over seeds; error bars: 95% bootstrap interval; dashed lines: log2 of the number of sites, the most that can be revealed.",
                       out_dir, name, 11, 5.6, True)


def fig_leakage_vs_age(leak, out_dir, name=FIGURES[12]):
    """(13) Closed world: leakage against the age of the test traces (same crawl, 10d, 2w, 4w, 6w)."""
    ages = [a for a in ("closed", "10d", "2w", "4w", "6w") if a in leak["settings"]]
    days = [0 if a == "closed" else AGE_DAYS[a] for a in ages]
    fig, ax = new_figure("Bits against the age of the test traces", width=7.4, height=4.6, caption="Closed world, 100 sites. Lines: mean over seeds; bands: 95% bootstrap interval; dotted line: log2 of the number of sites.")
    for j, (stat, label) in enumerate((("leakage_cm", "Maximal leakage"), ("mi_plugin", "Plug-in mutual information I(X; guess)"),
                                       ("mi_ce", "Cross-entropy bound"), ("mi_fano", "Fano bound"))):
        st = STYLES[j]
        m = np.array([leak["settings"][a]["point"][stat]["mean"] for a in ages])
        lo = np.array([leak["settings"][a]["ci"][stat][0] for a in ages])
        hi = np.array([leak["settings"][a]["ci"][stat][1] for a in ages])
        ax.fill_between(days, lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, m, color=st["color"], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    log2m = [leak["settings"][a]["log2M"] for a in ages]
    ax.plot(days, log2m, color=COLORS["black"], ls=":", lw=1.2, label="log2 M", zorder=2)
    ax.set_xticks(days, ["Same crawl" if d == 0 else f"{d} d" for d in days])
    ax.set_ylim(0, max(log2m) * 1.04)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Bits")
    legend_note(ax, "band", "Band: 95% bootstrap interval")
    _legend_ax(ax, "Quantity", 3, -0.2)
    return save(fig, out_dir, name)


def fig_leakage_open_world(leak, out_dir, name=FIGURES[13]):
    """(14) Open world, Standard model: maximal leakage (any prior with the same support) and the mutual-information bounds at
    base rates 1:1 and 100:1. The answer set is 100 sites plus "unmonitored" (101 values)."""
    o = leak["open_world"]
    fig, ax = new_figure("Bits in the open world", width=9, height=5.2, caption="Open world, Standard model. Bars: mean over seeds; error bars: 95% bootstrap interval; dashed lines: the most that can be revealed.")
    ml = o["max_leakage"]
    ax.bar(0, ml["point"]["mean"], 0.6, zorder=3, label="Maximal leakage (any prior)", **bar_style(STYLES[4]),
           yerr=[[max(ml["point"]["mean"] - ml["ci"][0], 0)], [max(ml["ci"][1] - ml["point"]["mean"], 0)]], **ERR)
    ax.hlines(o["log2K"], -0.4, 0.4, color=COLORS["black"], ls=_dashed(), lw=1.2, zorder=4)
    labels, pos = ["Maximal leakage\n(any prior)"], [0]
    bars = (("mi_fano", "Fano bound", 0), ("mi_ce", "Cross-entropy bound", 1), ("mi_plugin", "Plug-in mutual information I(X; guess)", 2))
    for gi, q in enumerate(map(str, o["ratios"])):
        base = 3.2 + gi * 3.8
        e = o["by_ratio"][q]
        for stat, label, j in bars:
            xi = base + j * 0.95 - 0.95
            m, ci = e[stat]["point"]["mean"], e[stat]["ci"]
            ax.bar(xi, m, 0.85, zorder=3, **bar_style(STYLES[j]),
                   label=label if gi == 0 else None, yerr=[[max(m - ci[0], 0)], [max(ci[1] - m, 0)]], **ERR)
        ax.hlines(e["entropy"], base - 1.4, base + 1.4, color=COLORS["vermillion"], ls=_dashed(), lw=1.3, zorder=4)
        labels.append(f"Base rate {q}:1")
        pos.append(base)
    ax.plot([], [], color=COLORS["black"], ls=_dashed(), lw=1.2, label=f"log2 {o['K']} (most that can be revealed, any prior)")
    ax.plot([], [], color=COLORS["vermillion"], ls=_dashed(), lw=1.3, label="Entropy of the prior H(X) (most mutual information)")
    ax.set_xticks(pos, labels)
    ax.set_ylim(0, o["log2K"] * 1.06)
    style_axes(ax, "Prior over the sites (base rate, unmonitored : monitored visits)", "Bits")
    legend_note(ax, "bars", "Error bar: 95% bootstrap interval")
    legend_top(ax, 2, "Quantity")
    return save(fig, out_dir, name)


def fig_leakage_bars(leak, out_dir, name=FIGURES[14]):
    """(15) The bound chain of fig12 in four settings: closed world (AWF), AWF 6 weeks, Drift90 superior, Drift90 inferior."""
    picks = (("closed", "AWF"), ("6w", "AWF 6 weeks"), ("drift90_superior", "Drift90 superior"), ("drift90_inferior", "Drift90 inferior"))
    return _chain_bars(leak, [k for k, _ in picks], [lab for _, lab in picks], "Bits in four settings",
                       "Closed world, AWF and Drift90 test sets. Bars: mean over seeds; error bars: 95% bootstrap interval; dashed lines: log2 of the number of sites, the most that can be revealed.",
                       out_dir, name, 9, 5.2, False)


    "fig15_leakage_bars", "fig16_leakage_vs_base_rate",


    """The PNG and PDF files of every figure in FIGURES a complete run must have under `out_dir`."""


def fig_leakage_vs_base_rate(leak, out_dir, name=FIGURES[15]):
    """(16) Open world, Standard model: the bounds of fig12, fig14 and fig15 against the base rate r (unmonitored : monitored
    visits), 1:1 to 1000:1. Maximal leakage does not depend on the prior, so it is a flat line. log2(M x accuracy) is not defined
    for the open-world prior in `leakage.py`, so it is not drawn."""
    o = leak["open_curve"]
    qs = [str(r) for r in o["ratios"]]
    rs = np.array([float(q) for q in qs])
    fig, ax = new_figure("Bits against the base rate", width=9, height=5.2,
                         caption="Open world, Standard model. Lines: mean over seeds; bands: 95% bootstrap interval. Maximal leakage does not depend on the base rate.")
    ax.plot(rs, [o["by_ratio"][q]["entropy"] for q in qs], color=STYLES[3]["color"], ls=STYLES[3]["ls"], lw=1.6, zorder=2,
            label="Entropy of the prior H(X) (most mutual information)")
    for j, (stat, label) in enumerate((("mi_fano", "Fano bound"), ("mi_ce", "Cross-entropy bound"), ("mi_plugin", "Plug-in mutual information I(X; guess)"))):
        st = STYLES[j]
        m = np.array([o["by_ratio"][q][stat]["point"]["mean"] for q in qs])
        lo = np.array([o["by_ratio"][q][stat]["ci"][0] for q in qs])
        hi = np.array([o["by_ratio"][q][stat]["ci"][1] for q in qs])
        ax.fill_between(rs, lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(rs, m, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, markevery=5, label=label, zorder=3)
    ml = o["max_leakage"]
    st = STYLES[4]
    ax.axhspan(ml["ci"][0], ml["ci"][1], color=st["color"], alpha=0.18, lw=0, zorder=1)
    ax.axhline(ml["point"]["mean"], color=st["color"], ls=st["ls"], zorder=2, label="Maximal leakage (any prior, same at every base rate)")
    ax.axhline(o["log2K"], color=COLORS["black"], ls=_dashed(), lw=1.2, zorder=2, label=f"log2 {o['K']} (most that can be revealed, any prior)")
    ax.set_xscale("log")
    ticks = [1, 10, 100, 1000]
    ax.set_xticks(ticks, [f"{t}:1" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, o["log2K"] * 1.04)
    style_axes(ax, "Base rate (unmonitored : monitored visits)", "Bits")
    legend_note(ax, "band", "Band: 95% bootstrap interval")
    legend_top(ax, 2, "Quantity")
    return save(fig, out_dir, name)


def fig_leakage_closed_world(leak, out_dir, name=FIGURES[16]):
    """(17) The bound chain of fig12 for the closed world, 100-site test split of the run only (the "Same crawl" setting)."""
    return _chain_bars(leak, ["closed"], [""], "Bits in the closed world",
                       "Closed world, 100 sites, test split of the run. Bars: mean over seeds; error bars: 95% bootstrap interval; dashed line: log2 of the number of sites, the most that can be revealed.",
                       out_dir, name, 10, 5.0, False, xaxis=False)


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
        FIGURES[14]: (lambda: fig_leakage_bars(leak, out_dir), leak and leak.get("settings")),
        FIGURES[15]: (lambda: fig_leakage_vs_base_rate(leak, out_dir), leak and leak.get("open_curve")),
        FIGURES[16]: (lambda: fig_leakage_closed_world(leak, out_dir), leak and leak.get("settings", {}).get("closed")),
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
