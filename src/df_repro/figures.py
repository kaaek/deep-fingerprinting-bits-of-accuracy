"""The 14 Matplotlib figures of the report, in one academic style (`apply_style`) and one palette (Okabe-Ito, colorblind safe).

Every function takes the plain result dicts (the files results.py, persite.py and leakstudy.py write) and returns the saved
paths: no file reading, no model. Each figure is written as a PNG for viewing and the report, and as a PDF for vector use,
under the same folder and name. `FIGURES` lists the 14 names in report order; `expected_files` lists the 28 files.

    from df_repro import figures
    figures.make_all(summary, persite, leakage, "docs/figures")      # -> {name: [png, pdf]}

To add a figure, use `new_figure` / `style_axes` / `save` and the `STYLES` list, so it looks like the others.
The numbers plotted are the numbers passed in: nothing is smoothed or re-fitted here, except the precision curves, which
are the closed formulas strict precision = strict TPR / (detection rate + r * FPR) and detection precision =
detection rate / (detection rate + r * FPR).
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


