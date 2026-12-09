"""Reporting engine: turns the results files under runs/ into one self-contained HTML page.

    python -m df_repro.report --runs runs --out docs/report.html

Every number on the page is read from a results file (metrics.json, openworld/results.json, standard/results.json,
drift.json, check/results.json); a section whose files are missing says so instead of showing anything made up.
Data charts are Matplotlib figures (figures.py) saved as PNG and PDF in a figures/ folder beside the page and shown
with <img>; the pipeline diagram stays inline SVG. Fonts: IBM Plex (Google Fonts, local fallback stack).
Design rules: square corners, no sidebar, no cards, few headings, one restrained palette.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np

from . import figures
from .aggregate import seed_record, summarize

NAVY, BRICK, GREY, INK, RULE = "#1b365d", "#9c2f2f", "#6b7280", "#1f2933", "#c9ced6"
FIG_DIR = "figures"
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
svg,img{{width:100%;height:auto;display:block}}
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


def img(name, alt):
    """<img> for a figure written by figures.py to figures/<name>.png (next to the report)."""
    return f'<a href="{FIG_DIR}/{name}.pdf"><img src="{FIG_DIR}/{name}.png" alt="{esc(alt)}"></a>'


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
    f = (lambda v: pct(v)) if kind == "pct" else (lambda v: f"{v:.2f}") if kind == "bits" else (lambda v: f"{v:.1f}")
    sd = "n/a" if np.isnan(st["std"]) else (f"{100 * st['std']:.2f} pts" if kind == "pct" else f"{st['std']:.2f}" if kind == "bits" else f"{st['std']:.1f}")
    return f"{f(st['mean'])} ± {sd}"


# ---------------------------------------------------------------- sections
def load_all(runs: Path, seeds):
    d = {"seeds": [], "check": read(runs / "check" / "results.json"), "old": read(runs / "awf100" / "metrics.json"),
         "drift": read(runs / "drift.json"), "persite": read(runs / "persite.json"),
         "crossdata": read(runs / "crossdata.json"), "leakage": read(runs / "leakage.json"), "std": {}, "recs": []}
    for s in seeds:
        m, ow = read(runs / f"seed{s}" / "metrics.json"), read(runs / f"seed{s}" / "openworld" / "results.json")
        if m and ow:
            d["seeds"].append(s)
            d["recs"].append(seed_record(m, ow))
            std = read(runs / f"seed{s}" / "standard" / "results.json")
            if std:
                d["std"][s] = std
    return d


def sec_multiseed(d, fig_dir):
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
    figures.multiseed_bars(seeds, [("Detection rate (TPR)", [r["tpr"] for r in recs]),
                                   ("Precision at 100:1", [r["precision_100"] for r in recs])], fig_dir)
    chart = img("multiseed_detection_precision", "Detection rate and precision at 100:1 per seed")
    return (f"<p>For each seed I trained the closed-world model, picked the threshold on the validation part of the unmonitored pool, "
            f"and measured the error rates on the test part ({n_unm:,} unmonitored traces). I report the mean and the sample standard deviation over "
            f"{len(seeds)} seeds. With so few seeds the standard deviation is itself a rough estimate.</p>"
            + table("Threshold method, whole unmonitored pool, mean ± std and per-seed values", ["metric", "mean ± std"] + [f"seed {s}" for s in seeds], rows)
            + f"<figure>{chart}<figcaption>Figure 1. Detection rate and precision at a 100:1 ratio of unmonitored to monitored visits, per seed. "
              f"Precision falls fast because even a 1% false-alarm rate produces many alarms when unmonitored visits are common.</figcaption></figure>")


def sec_standard(d, fig_dir):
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
    def line(label, f):
        return (label, [agg(lambda s, k=k: f(s, k))["mean"] for k in RATIOS], [agg(lambda s, k=k: f(s, k))["std"] for k in RATIOS])
    figures.standard_precision(RATIOS, [
        line("Threshold method", lambda s, k: recs[s][f"precision_{k}"]),
        line("Standard, arg-max", lambda s, k: std[s]["argmax"]["precision"][k]),
        line("Standard, 1% FPR", lambda s, k: std[s]["at_valid_fpr_1pct"]["precision"][k])], fig_dir)
    chart = img("standard_precision", "Precision against the ratio of unmonitored to monitored visits")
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
            + f"<figure>{chart}<figcaption>Figure 3. Precision as unmonitored visits become more common. The third line gives the Standard model the same "
              f"1% validation false-alarm budget as the threshold method.</figcaption></figure>")


def sec_drift(d, fig_dir):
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
    def line(kind, key):
        m = [base] + [sm[kind][t][key]["mean"] for t in tags]
        sd = [0.0] + [sm[kind][t][key]["std"] for t in tags]      # nan (one seed) is drawn as no band
        return m, sd
    series = [("Closed-world model", *line("closed", "closed_accuracy"))]
    if "standard" in sm:
        series.append(("Standard model, site accuracy", *line("standard", "closed_accuracy")))
    figures.drift_accuracy(days, labels, series, fig_dir)
    chart = img("drift_accuracy", "Accuracy against the age of the test traces")
    rows = []
    for t in tags:
        r = [AGE_LABEL.get(t, t), f"{dr['n_traces'][t]:,}", ms(sm["closed"][t]["closed_accuracy"]), ms(sm["closed"][t]["site_recall_at_tau"])]
        r.append(ms(sm["standard"][t]["site_recall_argmax"]) if "standard" in sm else "not run")
        rows.append(r)
    return ("<p>A fingerprinting model is trained on one crawl, but the attacker uses it later. Websites change, so I tested the trained models on "
            "traces that Rimmer et al. collected up to 6 weeks after the training crawl. Their files hold 200 sites; I kept only the sites that are also "
            f"among my monitored sites. I then removed every trace that is byte-for-byte identical to a trace in my training file: " + removed_txt + " The shaded band is one standard deviation over seeds, "
            "and the point at the left is the ordinary test accuracy.</p>"
            f"<figure>{chart}<figcaption>Figure 4. Accuracy against the age of the test traces. The Standard line uses only the 100 site outputs. The vertical axis does not start at zero.</figcaption></figure>"
            + table("Accuracy on later traces (mean ± std over seeds)", ["age", "traces", "closed-world accuracy", "right site above threshold", "Standard, right site"], rows))


def _site(row):
    return esc(row["name"] or f"site {row['site']}")


def _seeds_text(values):
    return " / ".join(f"{v:g}" for v in values)


def sec_persite(d, fig_dir):
    ps = d.get("persite")
    if not ps:
        return "<p>The per-site analysis has not been run.</p>"
    c, o, sm = ps["closed"], ps["open"], ps["closed"]["summary"]
    so = o["summary"]
    m = lambda st, f=pct: f(st["mean"])
    pairs = c["pairs"]
    top = pairs[0]
    ovl = [p["overlap"] for p in c["stability"]["pairs"]]
    same = [esc(r["name"] or f"site {r['site']}") for r in c["worst"] if r["site"] in c["stability"]["in_all_seeds"]]
    parts = [
        f"<p>Closed-world accuracy is {m(sm['accuracy'])}, but the errors are not spread evenly. Each seed makes about {sm['errors']['mean']:.0f} errors on "
        f"{c['per_seed'][str(ps['seeds'][0])]['n_test']:,} test traces. The worst 5 sites carry {m(sm['top5_share'], lambda v: pct(v, 0))} of them, and the worst 10 carry "
        f"{m(sm['top10_share'], lambda v: pct(v, 0))}. If errors fell on sites at random, I would still expect {m(sm['even_top5'], lambda v: pct(v, 0))} and "
        f"{m(sm['even_top10'], lambda v: pct(v, 0))}, so the concentration is real but smaller than the raw shares suggest. Only {sm['sites_with_errors']['mean']:.0f} "
        f"of the {ps['n_sites']} sites have any error in a given seed.</p>"]
    figures.persite_error_share(c["curve"]["k"], [("Closed-world errors", c["curve"]["share"]),
                                                  ("False alarms (threshold)", o["curve_false_alarms"]["share"]),
                                                  ("Misses (threshold)", o["curve_missed"]["share"])], fig_dir, ps["n_sites"])
    parts.append(f"<figure>{img('persite_error_share', 'Share of all errors from the worst k sites')}<figcaption>Figure 5. Share of all errors that comes from the worst k sites, mean of seeds. "
                 f"A decoder without weak sites would follow the dashed line. False alarms and misses are for the threshold method.</figcaption></figure>")
    parts.append(table("Closed world: the 10 sites with the most errors (mean over seeds; recall ± std)",
                       ["site", "recall", "precision", "F1", "errors per seed"],
                       [[_site(r), f"{pct(r['recall'])} ± {100 * r['recall_std']:.2f} pts", pct(r["precision"]), pct(r["f1"]), f"{r['errors']:.1f}"] for r in c["worst"]]))
    n_err = sm["errors"]["mean"]
    parts.append(f"<p>One pair of sites stands out. {esc(top['true_name'] or top['true'])} is called "
                 f"{esc(top['pred_name'] or top['pred'])} {top['mean_count']:.0f} times per seed, which is {pct(top['mean_count'] / n_err, 0)} of all errors. "
                 + (f"The reverse mistake is much rarer ({pairs[1]['mean_count']:.0f} per seed). " if len(pairs) > 1 and pairs[1]["true"] == top["pred"] and pairs[1]["pred"] == top["true"] else "")
                 + f"No other pair averages more than {max([p['mean_count'] for p in pairs[2:]] or [0]):.0f} trace per seed.</p>")
    parts.append(table("Closed world: the most confused pairs (traces per seed, seeds 0 / 1 / 2)", ["true site", "called", "per seed", "mean"],
                       [[esc(p["true_name"] or p["true"]), esc(p["pred_name"] or p["pred"]), _seeds_text(p["counts"]), f"{p['mean_count']:.1f}"] for p in pairs[:6]]))
    parts.append(f"<p>The weak sites are only partly the same from seed to seed. Two seeds share {min(ovl)} to {max(ovl)} of their worst 10 sites, against about "
                 f"{c['stability']['chance_overlap']:.0f} by chance. The sites in the worst 10 of every seed are {', '.join(same) if same else 'none'}. "
                 f"The rest of the list changes with the seed, and each site has only about 250 test traces, so I would not read much into it.</p>")
    # open world
    parts.append(f"<p><strong>Open world.</strong> At the selected threshold the decoder misses {so['missed']['mean']:,.0f} monitored traces and raises "
                 f"{so['false_alarms']['mean']:,.0f} false alarms per seed. The worst 10 sites cause {m(so['miss_top10_share'], lambda v: pct(v, 0))} of the misses "
                 f"(chance: {m(so['miss_even_top10'], lambda v: pct(v, 0))}) and {m(so['fa_top10_share'], lambda v: pct(v, 0))} of the false alarms "
                 f"(chance: {m(so['fa_even_top10'], lambda v: pct(v, 0))}). So false alarms are far more concentrated than closed-world errors. "
                 f"Precision here is per site, at {o['ratio']} unmonitored visits per monitored visit.</p>")
    parts.append(table("Threshold method: the 10 sites that receive the most false alarms (mean over seeds)",
                       ["site", "false alarms per seed", "recall at tau", f"precision at {o['ratio']}:1"],
                       [[_site(r), f"{r['false_alarms']:.0f}", pct(r["recall"]), pct(r["precision"])] for r in o["worst_false_alarms"]]))
    parts.append(table("Threshold method: the 10 sites that are missed most often (mean over seeds)",
                       ["site", "missed per seed", "miss rate", f"precision at {o['ratio']}:1"],
                       [[_site(r), f"{r['missed']:.0f}", pct(r["miss_rate"]), pct(r["precision"])] for r in o["worst_missed"]]))
    sf, sm_ = o["stability_false_alarms"], o["stability_missed"]
    parts.append(f"<p>False alarms are stable across seeds: the worst-10 lists share {min(p['overlap'] for p in sf['pairs'])} to {max(p['overlap'] for p in sf['pairs'])} sites, "
                 f"and the rank correlation of the per-site counts is {min(p['spearman'] for p in sf['pairs']):.2f} to {max(p['spearman'] for p in sf['pairs']):.2f}. "
                 f"Misses are less stable ({min(p['overlap'] for p in sm_['pairs'])} to {max(p['overlap'] for p in sm_['pairs'])} shared sites). "
                 f"A site with a high false-alarm count and a low precision is the one an analyst would stop trusting first.</p>")
    dr = ps.get("drift")
    if dr:
        rows = []
        for a in dr["ages"]:
            b = dr["by_age"][a]
            s_ = b["summary"]
            worst = ", ".join(f"{esc(r['name'] or 'site ' + str(r['site']))} ({pct(r['recall'], 0)})" for r in b["worst"][:3])
            rows.append([AGE_LABEL.get(a, a), pct(s_["accuracy"]["mean"]), f"{s_['errors']['mean']:.0f}",
                         "n/a (no errors)" if s_["top5_share"]["mean"] is None else f"{pct(s_['top5_share']['mean'], 0)} ({pct(s_['even_top5']['mean'], 0)})", f"{s_['sites_below_weak']['mean']:.1f}", worst])
        shown = [a for a in dr["ages"] if dr["by_age"][a]["summary"]["top5_share"]["mean"] is not None]
        figures.persite_drift([AGE_LABEL.get(a, a) for a in shown], [dr["by_age"][a]["summary"]["top5_share"]["mean"] for a in shown],
                              [dr["by_age"][a]["summary"]["even_top5"]["mean"] for a in shown], fig_dir)
        fv = dr["first_vs_last"]
        first = dr["first_below_weak"]
        parts.append(f"<p><strong>Time drift.</strong> Drift is also uneven. After {AGE_LABEL.get(dr['ages'][-1], dr['ages'][-1])}, "
                     f"{len(first['never'])} of {ps['n_sites']} sites never fall below {pct(dr['weak'], 0)} recall in the mean of the seeds. "
                     f"Which sites fall first changes with age: the sites that lose the most at {AGE_LABEL.get(fv['from'], fv['from'])} and at "
                     f"{AGE_LABEL.get(fv['to'], fv['to'])} share {fv['overlap_worst10']} of their worst 10 (chance: {fv['chance_overlap']:.0f}). "
                     f"Sites first fall below {pct(dr['weak'], 0)} recall as follows: "
                     + ", ".join(f"{len(first['sites_by_age'][a])} at {AGE_LABEL.get(a, a)}" for a in dr["ages"]) + ". "
                     f"Within one age two seeds share at least {min(p['overlap'] for a in dr['ages'] for p in dr['by_age'][a]['stability']['pairs'])} of their worst 10 sites, "
                     f"so the seed does not decide which sites are weak. Each site has only about 95 traces per age, so single recalls are rough.</p>"
                     + table("Closed-world model on later traces: where the errors are (mean over seeds; the share in brackets is the chance level)",
                             ["age", "accuracy", "errors per seed", "worst-5 share", f"sites below {pct(dr['weak'], 0)}", "three largest drops (recall)"], rows)
                     + f"<figure>{img('persite_drift', 'Share of drift errors from the worst 5 sites')}<figcaption>Figure 6. Share of the errors that comes from the worst 5 sites at each age, "
                       f"against the share expected if errors fell on sites at random.</figcaption></figure>")
    return "".join(parts)
def crossdata_rows(cd, dr):
    """Rows of the comparison table: (label, group, accuracy stats, right-site-above-tau stats). Group 0 = same crawl,
    1 = later crawl of the same lab (time drift), 2 = another crawl (Drift90)."""
    rows = []
    if dr and "closed" in dr.get("summary", {}):
        base = [r["baseline_test_accuracy"] for r in dr["per_seed"].values()]
        rows.append(("AWF test split (same crawl)", 0, {"mean": float(np.mean(base)), "std": float(np.std(base, ddof=1)) if len(base) > 1 else float("nan")}, None))
        for t, v in dr["summary"]["closed"].items():
            rows.append((f"AWF drift, {AGE_LABEL.get(t, t)}", 1, v["closed_accuracy"], v["site_recall_at_tau"]))
    for k, name in (("superior", "Drift90 superior"), ("inferior", "Drift90 inferior")):
        v = cd["summary"]["sets"][k]
        rows.append((f"{name}, 100 classes", 2, v["closed_accuracy"], v["site_recall_at_tau"]))
        rows.append((f"{name}, {cd['n_sites_shared']} shared classes", 2, v["accuracy_shared_logits"], None))
    return rows


def sec_crossdata(d, fig_dir):
    cd = d["crossdata"]
    if not cd or "sets" not in cd.get("summary", {}):
        return "<p>The cross-dataset evaluation has not been run.</p>"
    sm = cd["summary"]["sets"]
    rows = crossdata_rows(cd, d["drift"])
    keep = [r for r in rows if r[0].startswith(("AWF test", "AWF drift, 6", "Drift90"))]
    figures.crossdata_accuracy([r[0] for r in keep], [r[2]["mean"] for r in keep], [r[2]["std"] for r in keep], [r[1] for r in keep], fig_dir)
    chart = img("crossdata_accuracy", "Accuracy on the same crawl, on a later crawl and on another crawl")
    t1 = table("Accuracy of the same models on four kinds of test traces (mean ± std over seeds)",
               ["test set", "accuracy", "right site above tau"],
               [[esc(r[0]), ms(r[2]), ms(r[3]) if r[3] else "n/a"] for r in rows])
    t2 = table("Drift90, shared sites only (mean ± std over seeds)",
               ["test set", "traces", "100 classes", "57 classes", "predicted a site not in Drift90", "mean max softmax"],
               [[k, f"{cd['n_traces'][k]:,}", ms(sm[k]["closed_accuracy"]), ms(sm[k]["accuracy_shared_logits"]),
                 ms(sm[k]["pred_outside_drift90"]), f"{sm[k]['mean_max_softmax']['mean']:.2f}"] for k in sm])
    return (f"<p>Time drift keeps the same lab and the same tools. Here I change both. I test the same trained models, with no retraining and no fitting, "
            f"on the NetCLR Drift90 crawl, which was collected years later with Tor Browser 11. Only {cd['n_sites_shared']} of the {cd['n_sites_drift90']} "
            f"Drift90 sites are among my 100 monitored sites, so I keep those. I report two accuracies: one over all 100 outputs, and one with the "
            f"logits limited to the {cd['n_sites_shared']} shared classes.</p>"
            f"<figure>{chart}<figcaption>Figure 7. Accuracy on the same crawl, 6 weeks later, and on the Drift90 crawl. "
            f"Chance is 1% over 100 classes and about 1.8% over {cd['n_sites_shared']}.</figcaption></figure>" + t1 + t2
            + "<p>The two crawls differ in more than time: the crawler, the browser version and the way cells are counted. "
              "I cannot separate these causes, so I call this a cross-crawl test and not a drift test.</p>")


def sec_leakage(d, fig_dir):
    lk = d.get("leakage")
    if not lk or "closed/threshold" not in lk.get("settings", {}):
        return "<p>The leakage metrics have not been computed.</p>"
    from . import leakstudy
    leakstudy.make_figures(lk, fig_dir)
    S, ow = lk["settings"], lk["open_world"]
    f2 = lambda v: f"{v:.2f}"
    cell = lambda e, k: ms(e["point"][k], "bits")
    rows = []
    for key in [k for k in S if k.endswith("/threshold")]:
        e = S[key]
        rows.append([esc(leakstudy.row_name(key)), str(e["M"]), pct(e["point"]["accuracy"]["mean"], 1), cell(e, "mi_fano"), cell(e, "mi_ce"),
                     cell(e, "mi_plugin"), cell(e, "leakage_cm"), f"[{f2(e['ci']['leakage_cm'][0])}, {f2(e['ci']['leakage_cm'][1])}]",
                     f2(e["null"]["leakage_cm"]), pct(e["fraction_of_log2M"]["leakage_cm"]["mean"], 1)])
    t = table("Bits leaked by the closed-world model (mean ± std over seeds; interval = 95% bootstrap; null = value for a guesser with no information)",
              ["setting", "M", "accuracy", "Fano", "cross-entropy", "plug-in", "maximal leakage", "interval", "null", "share of log2 M"], rows)
    cl, d6 = S["closed/threshold"], S["6w/threshold"]
    d90 = S.get("drift90_superior/threshold")
    fig = lambda n, alt, cap: f"<figure>{img(n, alt)}<figcaption>{cap}</figcaption></figure>"
    parts = [
        "<p>In EECE 635 I studied entropy, mutual information, guessing and maximal leakage. Here I measure them on the traces. "
        "X is the visited site and Y is the trace. DF turns Y into a guess, so every value is a lower bound on what the trace leaks. "
        f"The unit is the bit, and the most that can leak is log2 M, which is {f2(cl['log2M'])} bits for 100 sites.</p>",
        f"<p>In the closed world the models leak {ms(cl['point']['leakage_cm'], 'bits')} bits of maximal leakage, which is {pct(cl['fraction_of_log2M']['leakage_cm']['mean'], 1)} of log2 M. "
        f"The Fano bound is {ms(cl['point']['mi_fano'], 'bits')} bits and the cross-entropy bound is {ms(cl['point']['mi_ce'], 'bits')} bits. "
        f"After 6 weeks of drift the cross-entropy bound is {ms(d6['point']['mi_ce'], 'bits')} bits, and the maximal leakage is {ms(d6['point']['leakage_cm'], 'bits')} bits.</p>",
        fig("leak_bits_by_setting", "Bits leaked per setting with the bound chain",
            "Figure 8. Bound chain per setting. Bars show the 95% bootstrap interval. The dashed line is log2 M."), t,
        fig("leak_vs_age", "Leakage against the age of the test traces",
            "Figure 9. Maximal leakage and the cross-entropy bound for both models, against the age of the test traces."),
        fig("leak_guessing_curve", "Top-k accuracy in every setting", "Figure 10. Probability that the true site is within the first k guesses. Dotted lines show chance."),
    ]
    if d90:
        s2 = S["drift90_inferior/threshold"]
        parts.append(f"<p>On Drift90 the accuracy is {pct(d90['point']['accuracy']['mean'], 1)}, and Fano and the cross-entropy bound give about 0 bits. "
                     f"Yet the maximal leakage is {ms(d90['point']['leakage_cm'], 'bits')} bits and the plug-in value is {ms(d90['point']['mi_plugin'], 'bits')} bits, against nulls of "
                     f"{f2(d90['null']['leakage_cm'])} and {f2(d90['null']['mi_plugin'])} bits. The model's answers depend on the site, but not in the way its labels say. "
                     f"So I cannot say that the leakage is near zero. The inferior set has few traces per site (median {s2['n_per_site']['median']:.0f}), so its null is larger.</p>")
    if ow:
        parts.append(fig("leak_base_rate", "Precision and maximal leakage against the base rate",
                         "Figure 11. Open world, threshold method. Precision falls with the base rate. Maximal leakage of the closed-world confusion matrix does not use it.")
                     + f"<p>Precision falls from {pct(ow['precision_stored']['1']['mean'], 1)} at 1:1 to {pct(ow['precision_stored']['100']['mean'], 1)} at 100:1. "
                       f"The maximal leakage stays at {ms(ow['leakage_cm'], 'bits')} bits. I keep the open world out of the 100-site numbers above.</p>")
    ps = lk["per_site"]
    parts.append(fig("leak_per_site", "Per-site information in the closed world",
                     "Figure 12. Left: bits of information about each site. Right: recall against those bits.")
                 + f"<p>{int((np.asarray(ps['info_bits']) >= cl['log2M'] - 0.2).sum())} of {len(ps['info_bits'])} sites are within 0.2 bits of log2 M.</p>")
    parts.append("<p>All values are lower bounds from a finite test set and one guesser. A lower measured leakage does not prove that the traces leak less, "
                 "because a better guesser might recover it. Maximal leakage is biased upward on small test sets, so I show the null value. "
                 "Definitions and all numbers are in <code>docs/leakage.md</code>.</p>")
    return "".join(parts)


def render(runs: Path, seeds=(0, 1, 2), stamp="", fig_dir=None) -> str:
    """The page as a string. The figures are written to fig_dir (default: <runs>/figures) as PNG and PDF."""
    fig_dir = Path(fig_dir) if fig_dir else Path(runs) / FIG_DIR
    d = load_all(runs, seeds)
    body = [
        "<h1>Deep Fingerprinting on Tor: reproduction, open world and drift</h1>",
        f'<p class="byline">EECE 635 course project{esc(" · " + stamp) if stamp else ""}</p>',
        "<p>I reproduce the Deep Fingerprinting attack of Sirinam et al. on the public Rimmer et al. data. An attacker who watches the encrypted traffic "
        "of a Tor user tries to guess which of 100 websites was visited. I ask how well the attack works when "
        "most visits are to sites it does not monitor, and how well it ages. Every number below is read from a results file in <code>runs/</code>.</p>",
        "<h2>Three seeds on the whole unmonitored pool</h2>", sec_multiseed(d, fig_dir),
        "<h2>Threshold method or Standard model</h2>", sec_standard(d, fig_dir),
        "<h2>How fast does the attack age?</h2>", sec_drift(d, fig_dir),
        "<h2>Which sites carry the errors?</h2>", sec_persite(d, fig_dir),
        "<h2>Does it work on another crawl?</h2>", sec_crossdata(d, fig_dir),
        "<h2>How many bits does the trace leak?</h2>", sec_leakage(d, fig_dir),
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
    Path(a.out).write_text(render(Path(a.runs), a.seeds, a.stamp, Path(a.out).parent / FIG_DIR))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
