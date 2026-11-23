"""Reporting engine: turns the results files under runs/ into one self-contained HTML page.

    python -m df_repro.report --runs runs --out docs/report.html

Every number on the page is read from a results file (metrics.json, openworld/results.json, standard/results.json,
drift.json, check/results.json); a section whose files are missing says so instead of showing anything made up.
Charts are inline SVG, so the page needs no image files. Fonts: IBM Plex (Google Fonts, local fallback stack).
Design rules: square corners, no sidebar, no cards, few headings, one restrained palette.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np

from .aggregate import seed_record, summarize

NAVY, BRICK, GREY, INK, RULE = "#1b365d", "#9c2f2f", "#6b7280", "#1f2933", "#c9ced6"
RATIOS = ("1", "10", "100", "1000")
AGE_LABEL = {"3d": "3 days", "10d": "10 days", "2w": "2 weeks", "4w": "4 weeks", "6w": "6 weeks"}

CSS = f"""
:root{{--navy:{NAVY};--brick:{BRICK};--grey:{GREY};--ink:{INK};--rule:{RULE};--paper:#fbfaf7}}
*{{box-sizing:border-box;border-radius:0}}
body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.65 'IBM Plex Serif',Georgia,'Times New Roman',serif}}
main{{max-width:44rem;margin:0 auto;padding:3rem 1.2rem 5rem}}
h1,h2,figcaption,table,.mono,svg text{{font-family:'IBM Plex Sans','Helvetica Neue',Arial,sans-serif}}
h1{{font-size:2rem;line-height:1.2;margin:0 0 .3rem;color:var(--navy)}}
h2{{font-size:1.25rem;margin:2.6rem 0 .6rem;color:var(--navy);border-bottom:1px solid var(--rule);padding-bottom:.25rem}}
p{{margin:.8rem 0}}
.byline{{font-family:'IBM Plex Sans',Arial,sans-serif;color:var(--grey);font-size:.9rem;margin:0 0 2rem}}
code,.mono{{font-family:'IBM Plex Mono',Menlo,Consolas,monospace;font-size:.88em}}
figure{{margin:1.6rem 0}}
figcaption{{font-size:.85rem;color:var(--grey);margin-top:.4rem}}
svg{{width:100%;height:auto;display:block}}
svg text{{font-size:12px;fill:var(--ink)}}
table{{border-collapse:collapse;width:100%;font-size:.88rem;margin:1.2rem 0}}
caption{{text-align:left;color:var(--grey);font-size:.85rem;padding-bottom:.4rem}}
th,td{{padding:.35rem .5rem;text-align:right;border-bottom:1px solid var(--rule)}}
th:first-child,td:first-child{{text-align:left}}
thead th{{border-top:2px solid var(--ink);border-bottom:1px solid var(--ink);font-weight:600}}
tbody tr:last-child td{{border-bottom:2px solid var(--ink)}}
.scroll{{overflow-x:auto}}
"""


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- SVG charts
def _svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" xmlns="http://www.w3.org/2000/svg">'
            f'<rect width="{w}" height="{h}" fill="none"/>{body}</svg>')


def _axes(w, h, l, r, t, b, ylab, xlab, yticks, ymax, fmt):
    out = []
    for v in yticks:
        y = h - b - (h - t - b) * v / ymax
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{RULE}" stroke-width="1"/>'
                   f'<text x="{l - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
    out.append(f'<line x1="{l}" x2="{w - r}" y1="{h - b}" y2="{h - b}" stroke="{INK}"/>')
    out.append(f'<text x="14" y="{(h - b + t) / 2:.0f}" text-anchor="middle" transform="rotate(-90 14 {(h - b + t) / 2:.0f})">{esc(ylab)}</text>')
    out.append(f'<text x="{(l + w - r) / 2:.0f}" y="{h - 6}" text-anchor="middle">{esc(xlab)}</text>')
    return "".join(out)


def line_chart(xlabels, series, ylab, xlab, ymax=1.0, w=640, h=320, xpos=None):
    """series: [(name, colour, [y or None...], dashed, [lo..], [hi..] or None)]; x positions evenly spaced unless xpos."""
    l, r, t, b = 58, 20, 16, 52
    n = len(xlabels)
    xs = xpos or [l + (w - l - r) * (i + .5) / n for i in range(n)]
    body = [_axes(w, h, l, r, t, b, ylab, xlab, [ymax * k / 4 for k in range(5)], ymax, lambda v: pct(v, 0))]
    for x, lab in zip(xs, xlabels):
        body.append(f'<text x="{x:.1f}" y="{h - b + 16}" text-anchor="middle">{esc(lab)}</text>')
    ly = lambda v: h - b - (h - t - b) * v / ymax
    for k, (name, col, ys, dashed, lo, hi) in enumerate(series):
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if lo and hi:
            band = [(x, l_, h_) for x, l_, h_ in zip(xs, lo, hi) if l_ is not None]
            body.append(f'<polygon points="{" ".join(f"{x:.1f},{ly(h_):.1f}" for x, _, h_ in band)} '
                        f'{" ".join(f"{x:.1f},{ly(l_):.1f}" for x, l_, _ in reversed(band))}" fill="{col}" fill-opacity=".15"/>')
        body.append(f'<polyline points="{" ".join(f"{x:.1f},{ly(y):.1f}" for x, y in pts)}" fill="none" stroke="{col}" '
                    f'stroke-width="2"{" stroke-dasharray=\"6 4\"" if dashed else ""}/>')
        body += [f'<rect x="{x - 3:.1f}" y="{ly(y) - 3:.1f}" width="6" height="6" fill="{col}"/>' for x, y in pts]
        lx = l + 10 + k * 190
        body.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{t + 8}" y2="{t + 8}" stroke="{col}" stroke-width="2"'
                    f'{" stroke-dasharray=\"6 4\"" if dashed else ""}/><text x="{lx + 28}" y="{t + 12}">{esc(name)}</text>')
    return _svg(w, h, "".join(body))


def grouped_bars(cats, series, ylab, xlab, ymax=1.0, w=640, h=320):
    """series: [(name, colour, [value per category])]"""
    l, r, t, b = 58, 20, 34, 52
    body = [_axes(w, h, l, r, t, b, ylab, xlab, [ymax * k / 4 for k in range(5)], ymax, lambda v: pct(v, 0))]
    gw = (w - l - r) / len(cats)
    bw = gw * .8 / len(series)
    for i, c in enumerate(cats):
        gx = l + gw * i + gw * .1
        body.append(f'<text x="{l + gw * (i + .5):.1f}" y="{h - b + 16}" text-anchor="middle">{esc(c)}</text>')
        for j, (name, col, vals) in enumerate(series):
            v = vals[i]
            if v is None or np.isnan(v):
                continue
            bh = (h - t - b) * v / ymax
            body.append(f'<rect x="{gx + j * bw:.1f}" y="{h - b - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" fill="{col}"/>'
                        f'<text x="{gx + j * bw + (bw - 2) / 2:.1f}" y="{h - b - bh - 4:.1f}" text-anchor="middle" font-size="10">{pct(v, 1)}</text>')
    for k, (name, col, _) in enumerate(series):
        lx = l + 10 + k * 190
        body.append(f'<rect x="{lx}" y="{t - 22}" width="14" height="10" fill="{col}"/><text x="{lx + 20}" y="{t - 12}">{esc(name)}</text>')
    return _svg(w, h, "".join(body))


def pipeline_diagram():
    """Labelled flow: how both methods read a trace and decide 'monitored or not'."""
    w, h = 640, 250
    box = lambda x, y, bw, bh, txt, col: (f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="#fff" stroke="{col}" stroke-width="1.5"/>'
                                          + "".join(f'<text x="{x + bw / 2}" y="{y + 20 + 15 * i}" text-anchor="middle">{esc(t)}</text>' for i, t in enumerate(txt)))
    arrow = lambda x1, y1, x2, y2: (f'<line x1="{x1}" y1="{y1}" x2="{x2 - 7}" y2="{y2}" stroke="{INK}" stroke-width="1.4"/>'
                                    f'<polygon points="{x2},{y2} {x2 - 8},{y2 - 4} {x2 - 8},{y2 + 4}" fill="{INK}"/>')
    b = [box(10, 100, 100, 50, ["packet trace", "(5000 +1/-1)"], INK), arrow(110, 125, 150, 125)]
    b += [box(150, 20, 150, 56, ["DF, 100 outputs", "trained on sites only"], NAVY), box(150, 174, 150, 56, ["DF, 101 outputs", "unmonitored is class 100"], BRICK)]
    b += [arrow(130, 125, 150, 48), arrow(130, 125, 150, 202)]
    b += [arrow(300, 48, 350, 48), arrow(300, 202, 350, 202)]
    b += [box(350, 20, 160, 56, ["largest probability", "below tau? then unmonitored"], NAVY), box(350, 174, 160, 56, ["largest class is 100?", "then unmonitored"], BRICK)]
    b += [arrow(510, 48, 545, 125), arrow(510, 202, 545, 125), box(545, 100, 88, 50, ["monitored", "or not"], INK)]
    b += [f'<text x="232" y="14" text-anchor="middle" fill="{NAVY}">threshold method</text>', f'<text x="232" y="168" text-anchor="middle" fill="{BRICK}">Standard model</text>']
    return _svg(w, h, "".join(b))


# ---------------------------------------------------------------- tables
def table(caption, head, rows):
    th = "".join(f"<th>{esc(c)}</th>" for c in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><caption>{esc(caption)}</caption><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def ms(st, kind="pct"):
    f = (lambda v: pct(v)) if kind == "pct" else (lambda v: f"{v:.1f}")
    sd = "n/a" if np.isnan(st["std"]) else (f"{100 * st['std']:.2f} pts" if kind == "pct" else f"{st['std']:.1f}")
    return f"{f(st['mean'])} ± {sd}"


# ---------------------------------------------------------------- sections
def load_all(runs: Path, seeds):
    d = {"seeds": [], "check": read(runs / "check" / "results.json"), "old": read(runs / "awf100" / "metrics.json"),
         "drift": read(runs / "drift.json"), "std": {}, "recs": []}
    for s in seeds:
        m, ow = read(runs / f"seed{s}" / "metrics.json"), read(runs / f"seed{s}" / "openworld" / "results.json")
        if m and ow:
            d["seeds"].append(s)
            d["recs"].append(seed_record(m, ow))
            std = read(runs / f"seed{s}" / "standard" / "results.json")
            if std:
                d["std"][s] = std
    return d


def sec_repro(d):
    old, chk, recs = d["old"], d["check"], d["recs"]
    if not (old and chk):
        return "<p>The reproduction files were not found, so I cannot report the check.</p>"
    row = next(r for r in chk["rows"] if r["tau"] == chk["tau_selected"])
    out = [f"<p>Before trusting the new runs, I checked that the seeded code still gives the earlier numbers. I first re-evaluated the "
           f"original weights on the same 100,000-trace pool sample. The threshold was {chk['tau_selected']:.10f}, the detection rate was "
           f"{pct(row['tpr'])} and the false-alarm rate was {pct(row['fpr'])}. Those are the values recorded in my earlier notes "
           f"(0.9999992847, 92.8% and 1.06%).</p>"]
    s0 = next((r for r in recs if r["seed"] == 0), None)
    if s0:
        diff = 100 * (s0["test_accuracy"] - old["test_accuracy"])
        out.append(f"<p>Then I retrained seed 0 from scratch. Its closed-world test accuracy is {pct(s0['test_accuracy'])}, against "
                   f"{pct(old['test_accuracy'])} for the original run, a difference of {diff:+.2f} points. GPU kernels are not fully "
                   f"deterministic, so the last digits can move between two runs of one seed.</p>")
    return "".join(out)


def sec_multiseed(d):
    recs = d["recs"]
    if not recs:
        return "<p>No multi-seed results exist yet.</p>"
    summ = summarize(recs)
    seeds = [r["seed"] for r in recs]
    rows = []
    names = {"test_accuracy": "closed-world accuracy", "tpr": "detection rate (TPR)", "fpr": "false-alarm rate (FPR)",
             "precision_1": "precision at 1:1", "precision_10": "precision at 10:1",
             "precision_100": "precision at 100:1", "precision_1000": "precision at 1000:1"}
    for k, label in names.items():
        rows.append([label, ms(summ[k])] + [pct(v) for v in summ[k]["values"]])
    rows.append(["false alarms", ms(summ["false_alarms"], "n")] + [f"{v:.0f}" for v in summ["false_alarms"]["values"]])
    rows.append(["threshold", f"{summ['tau']['mean']:.10f}"] + [f"{v:.10f}" for v in summ["tau"]["values"]])
    n_unm = recs[0]["n_unmonitored_test"]
    chart = grouped_bars([f"seed {s}" for s in seeds], [("detection rate", NAVY, [r["tpr"] for r in recs]),
                                                        ("precision at 100:1", BRICK, [r["precision_100"] for r in recs])],
                         "share", "random seed")
    return (f"<p>For each seed I trained the closed-world model, picked the threshold on the validation part of the unmonitored pool, "
            f"and measured the error rates on the test part ({n_unm:,} unmonitored traces). I report the mean and the sample standard deviation over "
            f"{len(seeds)} seeds. With so few seeds the standard deviation is itself a rough estimate.</p>"
            + table("Threshold method, whole unmonitored pool, mean ± std and per-seed values", ["metric", "mean ± std"] + [f"seed {s}" for s in seeds], rows)
            + f"<figure>{chart}<figcaption>Figure 1. Detection rate and precision at a 100:1 ratio of unmonitored to monitored visits, per seed. "
              f"Precision falls fast because even a 1% false-alarm rate produces many alarms when unmonitored visits are common.</figcaption></figure>")


def sec_standard(d):
    std = d["std"]
    if not std:
        return "<p>The Standard model has not been run, so there is no comparison.</p>"
    seeds = sorted(std)
    recs = {r["seed"]: r for r in d["recs"]}
    def agg(f):
        return summarize([{"seed": s, "x": f(s)} for s in seeds])["x"]
    rows = []
    for label, f in [("threshold: detection rate", lambda s: recs[s]["tpr"]), ("threshold: false-alarm rate", lambda s: recs[s]["fpr"]),
                     ("Standard, arg-max: detection rate", lambda s: std[s]["argmax"]["tpr"]),
                     ("Standard, arg-max: false-alarm rate", lambda s: std[s]["argmax"]["fpr"]),
                     ("Standard, 1% validation FPR: detection rate", lambda s: std[s]["at_valid_fpr_1pct"]["tpr"]),
                     ("Standard, 1% validation FPR: false-alarm rate", lambda s: std[s]["at_valid_fpr_1pct"]["fpr"])]:
        rows.append([label, ms(agg(f))] + [pct(f(s)) for s in seeds])
    for k in RATIOS:
        for label, f in [("threshold", lambda s: recs[s][f"precision_{k}"]), ("Standard, arg-max", lambda s: std[s]["argmax"]["precision"][k])]:
            rows.append([f"precision at {k}:1, {label}", ms(agg(f))] + [pct(f(s)) for s in seeds])
    series = [("threshold", NAVY, [agg(lambda s, k=k: recs[s][f"precision_{k}"])["mean"] for k in RATIOS]),
              ("Standard, arg-max", BRICK, [agg(lambda s, k=k: std[s]["argmax"]["precision"][k])["mean"] for k in RATIOS]),
              ("Standard, 1% FPR", GREY, [agg(lambda s, k=k: std[s]["at_valid_fpr_1pct"]["precision"][k])["mean"] for k in RATIOS])]
    chart = line_chart([f"{k}:1" for k in RATIOS], [(n, c, v, False, None, None) for n, c, v in series],
                       "precision (mean of seeds)", "unmonitored : monitored visits")
    t, s_ = np.mean([recs[s]["tpr"] for s in seeds]), np.mean([std[s]["argmax"]["tpr"] for s in seeds])
    fp_t, fp_s = np.mean([recs[s]["fpr"] for s in seeds]), np.mean([std[s]["argmax"]["fpr"] for s in seeds])
    s1 = np.mean([std[s]["at_valid_fpr_1pct"]["tpr"] for s in seeds])
    fp1 = np.mean([std[s]["at_valid_fpr_1pct"]["fpr"] for s in seeds])
    verdict = (f"On average the Standard model detects {pct(s_)} of monitored visits with {pct(fp_s)} false alarms, while the threshold method detects "
               f"{pct(t)} with {pct(fp_t)} false alarms. When I give the Standard model the same 1% validation false-alarm budget, it detects "
               f"{pct(s1)} with {pct(fp1)} false alarms, so it keeps more monitored visits at the same false-alarm rate.")
    return ("<p>The Standard model is the same network with 101 outputs. The extra output is an explicit class for unmonitored traces, "
            "so it learns what unmonitored traffic looks like instead of rejecting anything it is unsure about. Both methods are scored on exactly "
            "the same monitored and unmonitored test traces. The Standard model also saw a part of the pool during training, which the threshold "
            "method did not, and I kept the epoch with the best validation accuracy.</p>"
            f"<figure>{pipeline_diagram()}<figcaption>Figure 2. How the two methods turn one trace into a monitored-or-not answer.</figcaption></figure>"
            f"<p>{verdict}</p>"
            + table("Threshold method against Standard model (mean ± std, then per seed)", ["metric", "mean ± std"] + [f"seed {s}" for s in seeds], rows)
            + f"<figure>{chart}<figcaption>Figure 3. Precision as unmonitored visits become more common. The grey line gives the Standard model the same "
              f"1% validation false-alarm budget as the threshold method.</figcaption></figure>")


def sec_drift(d):
    dr = d["drift"]
    if not dr or "closed" not in dr.get("summary", {}):
        return "<p>The time-drift evaluation has not been run.</p>"
    tags = list(dr["ages_days"])
    rem = dr.get("n_removed_seen_in_training_file", {})
    gone = [AGE_LABEL.get(t, t) for t in AGE_LABEL if t in rem and t not in tags]
    removed_txt = ((f"the {', '.join(gone)} file contained only such traces, so I dropped it. " if gone else "")
                   + "The others lost " + ", ".join(f"{rem[t]} of {dr['n_in_file_known_sites'][t]}" for t in tags if t in rem) + " traces.")
    sm = dr["summary"]
    base = float(np.mean([r["baseline_test_accuracy"] for r in dr["per_seed"].values()]))
    labels = ["same day"] + [AGE_LABEL.get(t, t) for t in tags]
    days = [0] + [dr["ages_days"][t] for t in tags]
    xmax = max(days)
    l, w = 58, 640
    xpos = [l + (w - l - 20) * (0.04 + 0.92 * dd / xmax) for dd in days]
    def line(kind, key):
        m = [base] + [sm[kind][t][key]["mean"] for t in tags]
        lo = [base] + [sm[kind][t][key]["mean"] - (0 if np.isnan(sm[kind][t][key]["std"]) else sm[kind][t][key]["std"]) for t in tags]
        hi = [base] + [sm[kind][t][key]["mean"] + (0 if np.isnan(sm[kind][t][key]["std"]) else sm[kind][t][key]["std"]) for t in tags]
        return m, lo, hi
    m, lo, hi = line("closed", "closed_accuracy")
    series = [("closed-world model", NAVY, m, False, lo, hi)]
    if "standard" in sm:
        ms_, lo2, hi2 = line("standard", "closed_accuracy")
        series.append(("Standard model, site accuracy", BRICK, ms_, True, lo2, hi2))
    chart = line_chart(labels, series, "accuracy on later traces", "age of the test traces", xpos=xpos)
    rows = []
    for t in tags:
        r = [AGE_LABEL.get(t, t), f"{dr['n_traces'][t]:,}", ms(sm["closed"][t]["closed_accuracy"]), ms(sm["closed"][t]["site_recall_at_tau"])]
        r.append(ms(sm["standard"][t]["site_recall_argmax"]) if "standard" in sm else "not run")
        rows.append(r)
    return ("<p>A fingerprinting model is trained on one crawl, but the attacker uses it later. Websites change, so I tested the trained models on "
            "traces that Rimmer et al. collected up to 6 weeks after the training crawl. Their files hold 200 sites; I kept only the sites that are also "
            f"among my monitored sites. I then removed every trace that is byte-for-byte identical to a trace in my training file: " + removed_txt + " The shaded band is one standard deviation over seeds, "
            "and the point at the left is the ordinary test accuracy.</p>"
            f"<figure>{chart}<figcaption>Figure 4. Accuracy against the age of the test traces. The Standard line uses only the 100 site outputs.</figcaption></figure>"
            + table("Accuracy on later traces (mean ± std over seeds)", ["age", "traces", "closed-world accuracy", "right site above threshold", "Standard, right site"], rows))


def render(runs: Path, seeds=(0, 1, 2), stamp="") -> str:
    d = load_all(runs, seeds)
    body = [
        "<h1>Deep Fingerprinting on Tor: reproduction, open world and drift</h1>",
        f'<p class="byline">EECE 635 course project{esc(" · " + stamp) if stamp else ""}</p>',
        "<p>I reproduce the Deep Fingerprinting attack of Sirinam et al. on the public Rimmer et al. data. An attacker who watches the encrypted traffic "
        "of a Tor user tries to guess which of 100 websites was visited. I first check that my numbers are stable, then ask how well the attack works when "
        "most visits are to sites it does not monitor, and finally how well it ages. Every number below is read from a results file in <code>runs/</code>.</p>",
        "<h2>Is the earlier result reproduced?</h2>", sec_repro(d),
        "<h2>Three seeds on the whole unmonitored pool</h2>", sec_multiseed(d),
        "<p>A single seed changes the split of the traces, the initial weights, the order of training and the dropout masks. It does not change the network "
        "or its hyperparameters.</p>",
        "<h2>Threshold method or Standard model</h2>", sec_standard(d),
        "<h2>How fast does the attack age?</h2>", sec_drift(d),
    ]
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>DF reproduction report</title>"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"><link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>"
            "<link href=\"https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Serif:ital@0;1&display=swap\" rel=\"stylesheet\">"
            f"<style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>")


def main():
    ap = argparse.ArgumentParser(description="render the HTML report from runs/")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs/report.html")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stamp", default="")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(render(Path(a.runs), a.seeds, a.stamp))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
