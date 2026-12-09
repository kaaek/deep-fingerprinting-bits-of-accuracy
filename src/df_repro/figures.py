"""Shared Matplotlib figures for the report, the open-world note and the per-site analysis.

One academic style (`apply_style`), one palette (Okabe-Ito, colorblind safe) and one function per figure.
Every function takes plain numbers (no file reading) and returns the saved paths. Each figure is written as a
PNG for viewing and the HTML report, and as a PDF for vector use, under the same folder and name.

    from df_repro import figures
    figures.drift_accuracy(ages_days, labels, series, "docs/figures")   # -> [docs/figures/drift_accuracy.png, .pdf]

To add a figure, use `new_figure` / `style_axes` / `save` and the `STYLES` list, so it looks like the others.
The numbers plotted are the numbers passed in: nothing is rounded, smoothed or re-computed here, except the
precision curves, which are the closed formula precision = tpr / (tpr + ratio * fpr).
"""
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


def apply_style():
    import matplotlib
    from cycler import cycler
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10.5, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "figure.titlesize": 12.5, "figure.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": "0.78", "grid.linestyle": "-", "grid.linewidth": 0.6,
        "axes.prop_cycle": cycler(color=[s["color"] for s in STYLES]),
        "lines.linewidth": 1.8, "lines.markersize": 6, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def new_figure(title, width=7.0, height=4.4, ncols=1):
    """Figure with one overall title. With ncols > 1 the title is the figure title and each axis needs its own title."""
    plt = pyplot()
    fig, ax = plt.subplots(1, ncols, figsize=(width, height))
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


def legend_below(ax, ncol=3, title=None):
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=ncol, title=title, columnspacing=1.4)


def save(fig, out_dir, name):
    """Write <out_dir>/<name>.png and .pdf. -> [png path, pdf path]."""
    plt = pyplot()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ report figures
def multiseed_bars(seeds, series, out_dir, name="multiseed_detection_precision"):
    """Grouped bars per seed. series: [(label, [value per seed])], values are fractions. Values are printed on the bars."""
    fig, ax = new_figure("Detection rate and precision at 100:1, per seed")
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(seeds))
    for j, (label, vals) in enumerate(series):
        st = STYLES[j]
        pos = x - 0.4 + w * (j + 0.5)
        ax.bar(pos, vals, w * 0.92, label=label, color=st["color"], hatch=st["hatch"], edgecolor="white", linewidth=0.6, zorder=3)
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 0.012, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"Seed {s}" for s in seeds])
    percent_axis(ax, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style_axes(ax, "Random seed", "Share of visits (%)")
    ax.grid(axis="x", visible=False)
    legend_below(ax, ncol=n)
    return save(fig, out_dir, name)


def standard_precision(ratios, series, out_dir, name="standard_precision"):
    """Precision against the base rate. series: [(label, mean per ratio, std per ratio or None)], fractions."""
    fig, ax = new_figure("Precision against the ratio of unmonitored to monitored visits")
    x = np.arange(len(ratios))
    for j, (label, mean, std) in enumerate(series):
        st = STYLES[j]
        ax.errorbar(x, mean, yerr=std, color=st["color"], ls=st["ls"], marker=st["marker"], capsize=3, elinewidth=1.0,
                    label=label, mfc="white" if j == 2 else st["color"], zorder=3)
    ax.set_xticks(x, [f"{r}:1" for r in ratios])
    ax.set_xlim(-0.3, len(ratios) - 0.7)
    percent_axis(ax, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style_axes(ax, "Unmonitored : monitored visits (ratio)", "Precision (%, mean of seeds, bars = 1 std)")
    legend_below(ax, ncol=len(series))
    return save(fig, out_dir, name)


def drift_accuracy(days, labels, series, out_dir, name="drift_accuracy"):
    """Accuracy against the age of the test traces. days: [0, d1, ...] (0 = same-day test set).
    series: [(label, mean list, std list or None)], fractions. The band is mean +/- 1 std over seeds."""
    fig, ax = new_figure("Accuracy falls as the test traces get older")
    low = min(float(np.nanmin(np.asarray(m, dtype=float) - np.nan_to_num(np.asarray(sd if sd is not None else 0, dtype=float))))
              for _, m, sd in series)
    ymin = max(0.0, np.floor((low - 0.03) * 20) / 20)               # zoom in on the range that is drawn
    for j, (label, mean, std) in enumerate(series):
        st = STYLES[j]
        mean = np.asarray(mean, dtype=float)
        if std is not None:
            std = np.nan_to_num(np.asarray(std, dtype=float))
            ax.fill_between(days, mean - std, mean + std, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, mean, color=st["color"], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    ax.set_xticks(days, labels, rotation=30, ha="right")
    percent_axis(ax, 1.01, ymin)
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Accuracy (%, band = 1 std)")
    legend_below(ax, ncol=len(series))
    return save(fig, out_dir, name)


def crossdata_accuracy(labels, mean, std, groups, out_dir, name="crossdata_accuracy"):
    """Accuracy on the same crawl, on a later crawl of the same lab and on another crawl. One bar per label, fractions.
    groups: 0, 1 or 2 per bar (sets the colour and hatch). std: one value per bar (bars = 1 std over seeds)."""
    fig, ax = new_figure("Accuracy on another crawl collapses", width=7.4)
    x = np.arange(len(labels))
    for xi, m, sd, g in zip(x, mean, std, groups):
        st = STYLES[g]
        ax.bar(xi, m, 0.7, yerr=np.nan_to_num(sd), capsize=3, color=st["color"], hatch=st["hatch"], edgecolor="white",
               linewidth=0.6, error_kw={"elinewidth": 1.0}, zorder=3)
        ax.text(xi, m + np.nan_to_num(sd) + 0.015, f"{100 * m:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    percent_axis(ax, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style_axes(ax, "Test set", "Accuracy (%, mean of 3 seeds, bars = 1 std)")
    ax.grid(axis="x", visible=False)
    return save(fig, out_dir, name)


# ------------------------------------------------------------------ open-world figure
def precision_at_ratio(tpr, fpr, ratio):
    """precision = tpr / (tpr + ratio * fpr); nan if no alarm is ever raised (same formula as openworld.py)."""
    alarms = tpr + ratio * fpr
    return tpr / alarms if alarms > 0 else float("nan")


def _mean_precision(points, ratio):
    return float(np.mean([precision_at_ratio(t, f, ratio) for t, f in points]))


def open_world(conf_mon, conf_unm, rows, out_dir, name="open_world", ratios=RATIOS, standard=None):
    """Left: precision against base rate for each tau (and the Standard model if given). Right: precision-recall curves.
    rows: openworld results rows. standard: {"argmax": [(tpr, fpr)...], "tau1": [...]} (one pair per seed)."""
    fig, (a1, a2) = new_figure("Open-world precision of the threshold method", width=12, height=5.2, ncols=2)
    xs = np.logspace(0, 3, 50)
    selected = max(range(len(rows)), key=lambda i: rows[i]["tau"])    # the validation-picked tau is the largest
    for i, r in enumerate(rows):
        sel = i == selected
        label = r"$\tau$ = 0 (closed world)" if r["tau"] == 0 else (
            r"$\tau$ = %.8g (selected)" % r["tau"] if sel else r"$\tau$ = %g" % r["tau"])
        a1.plot(xs, [precision_at_ratio(r["tpr"], r["fpr"], x) for x in xs],
                color=OI["blue"] if sel else TAU_COLORS[min(i, len(TAU_COLORS) - 1)],
                ls=["-", "--", "-.", ":", (0, (5, 1))][i % 5] if not sel else "-",
                lw=2.4 if sel else 1.4, label=label, zorder=3)
    if standard:
        for key, color, marker, label in (("argmax", OI["vermillion"], "s", "Standard model, arg-max"),
                                          ("tau1", OI["purple"], "D", r"Standard model, $\tau$ for 1% FPR")):
            a1.plot(xs, [_mean_precision(standard[key], x) for x in xs], color=color, lw=1.8, ls="--", label=label, zorder=4)
            mx = np.array(ratios, dtype=float)
            a1.plot(mx, [_mean_precision(standard[key], x) for x in mx], color=color, ls="none", marker=marker,
                    ms=6, mec="white", mew=0.6, zorder=5)
    a1.set(xscale="log", xlim=(1, 1000))
    a1.set_xticks(list(ratios), [str(k) for k in ratios])
    a1.minorticks_off()
    percent_axis(a1, 1.02)
    style_axes(a1, "Unmonitored : monitored visits (ratio, log scale)", "Precision (%)", "Precision against base rate")
    legend_below(a1, ncol=2)
    # One operating point per distinct score (sorted counts), not a subsample.
    taus = np.unique(np.concatenate([conf_mon, conf_unm, [0.0]]))
    sm, su = np.sort(conf_mon), np.sort(conf_unm)
    tpr = 1 - np.searchsorted(sm, taus, side="left") / len(sm)
    fpr = 1 - np.searchsorted(su, taus, side="left") / len(su)
    sr = rows[selected]
    for j, k in enumerate(ratios):
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = tpr / (tpr + k * fpr)
        c = RATIO_COLORS[j % len(RATIO_COLORS)]
        a2.plot(tpr, prec, color=c, ls=STYLES[j]["ls"], lw=1.7, label=f"{k}:1", zorder=3)
        a2.plot([sr["tpr"]], [precision_at_ratio(sr["tpr"], sr["fpr"], k)], ls="none", marker="x", ms=9, color=c, mew=1.8, zorder=6)
    a2.plot([], [], ls="none", marker="x", ms=9, color="0.25", mew=1.8, label=r"Selected $\tau$ = %.8g" % sr["tau"])
    lo = float(np.floor(np.nanmin(tpr[(tpr > 0)]) * 20) / 20)       # start at the lowest recall that is drawn
    a2.set_xlim(max(lo - 0.05, 0), 1.005)
    a2.set_xticks(np.arange(max(lo - 0.05, 0), 1.001, 0.05))
    percent_axis(a2, 1.02)
    a2.xaxis.set_major_formatter(a1.yaxis.get_major_formatter())
    style_axes(a2, "Recall (TPR, %)", "Precision (%)", "Precision-recall curves")
    legend_below(a2, ncol=3, title="Unmonitored : monitored visits")
    fig.tight_layout()
    return save(fig, out_dir, name)


# ------------------------------------------------------------------ per-site figures
def persite_error_share(ks, series, out_dir, n_sites=100, name="persite_error_share"):
    """Share of all errors that comes from the worst k sites. series: [(label, [share per k])]. The dashed
    black line is a decoder with no weak sites (k / n_sites)."""
    fig, ax = new_figure("Errors are concentrated on a few sites", width=7.0, height=4.6)
    for st, (label, vals) in zip(STYLES, series):
        ax.plot(ks, vals, color=st["color"], ls=st["ls"], marker=st["marker"], label=label, zorder=3)
    ax.plot(ks, [k / n_sites for k in ks], color=OI["black"], ls=(0, (2, 2)), lw=1.2, label="Even spread (k / %d)" % n_sites, zorder=2)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    percent_axis(ax, 1.02)
    style_axes(ax, "Number of worst sites, k (log scale)", "Share of all errors (%)")
    legend_below(ax, ncol=2)
    return save(fig, out_dir, name)


def persite_drift(labels, observed, chance, out_dir, name="persite_drift"):
    """Share of the errors from the worst 5 sites at each age (bars) against the share expected by chance (hatched)."""
    fig, ax = new_figure("Drift errors sit on a few sites at every age", width=7.0, height=4.4)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, observed, 0.38, color=STYLES[0]["color"], label="Worst 5 sites", zorder=3)
    ax.bar(x + 0.2, chance, 0.38, color="white", edgecolor=OI["black"], hatch=STYLES[1]["hatch"], label="Chance level", zorder=3)
    ax.set_xticks(x, labels)
    percent_axis(ax, 1.0)
    style_axes(ax, "Age of the test traces", "Share of all errors (%)")
    legend_below(ax, ncol=2)
    return save(fig, out_dir, name)


# ------------------------------------------------------------------ leakage figures (bits)
CHAIN = (("mi_fano", "Fano bound on I(X;Y)"), ("mi_ce", "Cross-entropy bound on I(X;Y)"), ("mi_plugin", "Plug-in I(X;X̂)"),
         ("leakage_acc", "log2(M · accuracy)"), ("leakage_cm", "Maximal leakage (confusion matrix)"))


def leak_bits_by_setting(labels, stats, log2m, out_dir, name="leak_bits_by_setting"):
    """Bits leaked in each setting, with the bound chain. stats[key] = (mean list, lo list, hi list) for every key of CHAIN
    (mean over seeds; lo, hi = mean of the 95% bootstrap limits). log2m: log2 of the number of sites per setting."""
    fig, ax = new_figure("Bits leaked by the closed-world model, by test setting", width=9.2, height=4.8)
    x = np.arange(len(labels))
    w = 0.84 / len(CHAIN)
    for j, (key, label) in enumerate(CHAIN):
        st = STYLES[j]
        mean, lo, hi = (np.asarray(v, dtype=float) for v in stats[key])
        pos = x - 0.42 + w * (j + 0.5)
        ax.bar(pos, mean, w * 0.92, color=st["color"], hatch=st["hatch"], edgecolor="white", linewidth=0.5, label=label, zorder=3,
               yerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], capsize=1.5, error_kw={"elinewidth": 0.8})
    for xi, v in zip(x, log2m):
        ax.hlines(v, xi - 0.45, xi + 0.45, color=OI["black"], ls=(0, (2, 2)), lw=1.2, zorder=4)
    ax.plot([], [], color=OI["black"], ls=(0, (2, 2)), lw=1.2, label="log2 M (most that can leak)")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, max(log2m) * 1.06)
    style_axes(ax, "Test setting", "Information leaked (bits; bars = 95% bootstrap interval)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3, columnspacing=1.4)
    return save(fig, out_dir, name)


def leak_guessing_curve(curves, out_dir, name="leak_guessing_curve"):
    """Top-k accuracy against the number of guesses k. curves: [(label, M, top-k accuracy list for k = 1..M)].
    The thin lines are chance, k / M."""
    fig, ax = new_figure("Guessing curve: success within k guesses", width=7.4, height=4.8)
    colors = [OI["blue"], OI["sky"], OI["green"], OI["orange"], OI["vermillion"], OI["purple"], OI["black"]]   # one colour per curve
    marks = "osv^D<>"
    for j, (label, M, topk) in enumerate(curves):
        k = np.arange(1, len(topk) + 1)
        ax.plot(k, topk, color=colors[j % len(colors)], ls=STYLES[j % len(STYLES)]["ls"], marker=marks[j % len(marks)],
                markevery=max(1, len(k) // 8), ms=4.5, label=label, zorder=3)
    for M in sorted({M for _, M, _ in curves}, reverse=True):
        ks = np.arange(1, M + 1)
        ax.plot(ks, ks / M, color=OI["gray"], lw=0.9, ls=":", zorder=1)
    ax.plot([], [], color=OI["gray"], lw=0.9, ls=":", label="Chance (k / M)")
    ax.set_xscale("log")
    percent_axis(ax, 1.02)
    style_axes(ax, "Number of guesses, k (log scale)", "Probability the true site is among the k guesses (%)")
    legend_below(ax, ncol=2)
    return save(fig, out_dir, name)


def leak_vs_age(days, series, log2m, out_dir, name="leak_vs_age"):
    """Leakage against the age of the test traces (0 = same-crawl test). series: [(label, mean, lo, hi, dashed)]."""
    fig, ax = new_figure("Leakage falls as the test traces get older", width=7.2, height=4.6)
    for j, (label, mean, lo, hi, dashed) in enumerate(series):
        st = STYLES[(j // 2) % len(STYLES)]
        mean, lo, hi = (np.asarray(v, dtype=float) for v in (mean, lo, hi))
        ax.fill_between(days, lo, hi, color=st["color"], alpha=0.18, lw=0, zorder=2)
        ax.plot(days, mean, color=st["color"], ls="--" if dashed else "-", marker=st["marker"], label=label, zorder=3)
    ax.plot(days, log2m, color=OI["black"], ls=":", lw=1.2, label="log2 M", zorder=2)
    lo_all = min(float(np.min(s[2])) for s in series)
    ax.set_ylim(max(0.0, np.floor(lo_all - 0.3)), max(log2m) * 1.02)
    ax.set_xticks(days, [("same crawl" if d == 0 else f"{d} d") for d in days])
    style_axes(ax, "Age of the test traces (days after the training crawl)", "Information leaked (bits; band = 95% interval)")
    legend_below(ax, ncol=2)
    return save(fig, out_dir, name)


def leak_per_site(info_bits, recall, log2m, out_dir, name="leak_per_site"):
    """Per-site view, closed world. info_bits and recall: one value per site (mean over seeds).
    Left: sites sorted by bits. Right: per-site recall against per-site bits."""
    fig, (a1, a2) = new_figure("Per-site information, closed world", width=9.6, height=4.4, ncols=2)
    info, rec = np.asarray(info_bits, dtype=float), np.asarray(recall, dtype=float)
    order = np.argsort(info)
    a1.plot(np.arange(len(info)), info[order], ls="none", marker="o", ms=3.5, color=STYLES[0]["color"], zorder=3)
    a1.axhline(log2m, color=OI["black"], ls=(0, (2, 2)), lw=1.2, label="log2 M")
    a1.set_ylim(float(info.min()) - 0.05, log2m + 0.03)
    style_axes(a1, "Site rank (sorted by bits)", "Information about the site (bits)", "Sites sorted by bits")
    a1.legend(loc="lower right")
    a1.grid(axis="x", visible=False)
    a2.scatter(info, rec, s=22, color=STYLES[1]["color"], edgecolor="white", linewidth=0.5, zorder=3)
    a2.axvline(log2m, color=OI["black"], ls=(0, (2, 2)), lw=1.2)
    percent_axis(a2, 1.01, max(0.0, float(rec.min()) - 0.05))
    style_axes(a2, "Information about the site (bits)", "Recall of the site (%)", "Recall against bits")
    return save(fig, out_dir, name)


def leak_base_rate(ratios, precision, leak_mean, leak_lo, leak_hi, log2m, out_dir, name="leak_base_rate"):
    """Precision falls with the base rate, maximal leakage does not use it. ratios: unmonitored per monitored visit."""
    fig, ax = new_figure("Precision depends on the base rate, maximal leakage does not", width=7.2, height=4.6)
    ax.plot(ratios, precision, color=STYLES[0]["color"], ls="-", marker="o", label="Precision, threshold method (left axis)", zorder=3)
    ax.set_xscale("log")
    percent_axis(ax, 1.02)
    style_axes(ax, "Unmonitored visits per monitored visit (log scale)", "Precision (%)")
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax2.axhspan(leak_lo, leak_hi, color=STYLES[1]["color"], alpha=0.25, lw=0)
    ax2.plot(ratios, np.full(len(ratios), leak_mean), color=STYLES[1]["color"], ls="--", marker="s", label="Maximal leakage, closed-world confusion matrix (right axis)", zorder=3)
    ax2.set_ylim(0, log2m * 1.02)
    ax2.set_ylabel("Maximal leakage (bits)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    return save(fig, out_dir, name)
