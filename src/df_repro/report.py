"""Fill the docs with the numbers of a run and write the report pages. Offline: reads only the results files.

    python -m df_repro.report --root runs/v2

The files docs/open-world.md, docs/results.md, docs/leakage.md and docs/full-report.md are templates. Each number in them is a
placeholder like {{ow.strict_tpr}}. This step reads results/summary.json, persite.json and leakage.json (and the score manifests
for trace counts) of one run root, builds a table of `key -> text` (`values`) and writes the filled copies to
<root>/report/ together with full-report.html (a plain HTML page, figures included from report/figures/). In the repository the
placeholders stay as they are, so no number in the docs can be older than a run. A placeholder with no value is listed in
<root>/report/unfilled.txt and the pipeline treats it as an error.

Keys (percent values are fractions shown as %; `.sd` is the sample standard deviation over seeds, in points; `.sN` the value of seed N):
    ow.*, am.*       Standard model at the chosen tau (ow) and at tau = 0, the plain arg-max (am): strict_tpr, detection,
                     misidentified, called_unmonitored, fpr, rejected, prec.strict.<r>, prec.det.<r> for r in 1, 10, 100, 1000
    ow.tau.sN, ow.omt.sN   tau of seed N and 1 - tau;  ow.valid.fpr, ow.valid.strict_tpr   validation rates at that tau
    f32.*            what a float32 comparison would change
    closed.acc, drift.closed.<age>, drift.std.<age>.right|wrong|called, drift.n.<age>, d90.<set>, d90.n.<set>, d90.sites.<set>
    ps.*             per-site error concentration
    lk.<setting>.cm|ce|fano|plugin|acc|M|log2M, lk.open.*   leakage in bits
"""
import argparse
import html
import json
import re
from pathlib import Path

from .crossdata import SETS as D90_SETS
from .drift import DRIFT_AGES

DOCS = ("open-world.md", "results.md", "leakage.md", "full-report.md")
RATIOS = ("1", "10", "100", "1000")
AGES = ("same",) + DRIFT_AGES
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*\}\}")


def _p(x, d=2):
    return f"{100 * x:.{d}f}%"


def _sd(s, d=2):
    return "n/a" if s != s else f"{100 * s:.{d}f}"


def _bits(x):
    return f"{x:.2f}"


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _stat(v, key, st, fmt=_p):
    """key = mean; key.sd = std in points; key.sN = each seed."""
    v[key] = fmt(st["mean"])
    v[key + ".sd"] = _sd(st["std"]) if fmt is _p else (f"{st['std']:.2f}" if st["std"] == st["std"] else "n/a")
    for i, x in enumerate(st["values"]):
        v[f"{key}.s{i}"] = fmt(x)


def values(root, summary, ps, leak):
    """The `key -> text` table for one run."""
    v = {}
    s = summary["summary"]
    seeds = summary["seeds"]
    v["seeds"] = ", ".join(map(str, seeds))
    v["n_seeds"] = str(len(seeds))
    _stat(v, "closed.acc", s["closed"]["accuracy"])
    v["closed.n_test"] = f"{summary['per_seed'][str(seeds[0])]['closed']['n_test']:,}"
    for pre, name in (("ow", "operating_point"), ("am", "argmax")):
        o = s["openworld"][name]
        for k in ("strict_tpr", "detection", "misidentified", "called_unmonitored", "fpr", "rejected"):
            _stat(v, f"{pre}.{k}", o[k])
        for kind, tag in (("strict", "strict"), ("detection", "det")):
            for r in RATIOS:
                _stat(v, f"{pre}.prec.{tag}.{r}", o["precision"][kind][r])
        for k, st in o["counts"].items():
            v[f"{pre}.n.{k}"] = f"{st['mean']:,.0f}"
    for i, sd in enumerate(seeds):
        o = summary["per_seed"][str(sd)]["openworld"]
        v[f"ow.tau.s{i}"] = f"{o['tau']:.10f}"
        v[f"ow.omt.s{i}"] = f"{o['one_minus_tau']:.2e}"
    v["ow.valid.fpr"] = _p(s["openworld"]["valid_at_operating_point"]["fpr"]["mean"], 3)
    v["ow.valid.strict_tpr"] = _p(s["openworld"]["valid_at_operating_point"]["strict_tpr"]["mean"])
    first = summary["per_seed"][str(seeds[0])]["openworld"]
    v["ow.n_valid_unmonitored"] = f"{first['n_valid_unmonitored']:,}"
    v["ow.fpr_cap"] = _p(first["target_fpr"], 0)
    f = s["openworld"]["float32_check"]
    v["f32.answers_changed"] = ", ".join(map(str, f["answers_changed"]))
    v["f32.p1_unmonitored"] = _p(f["p_max_equals_1_unmonitored_test"]["mean"])
    v["f32.tau32"] = ", ".join(f"{t:.10f}" for t in f["tau_float32"])
    v["f32.tau64"] = ", ".join(f"{t:.10f}" for t in f["tau_float64"])
    v["f32.verdict"] = ("A float32 comparison changes at least one answer in at least one seed, so the float64 comparison matters here."
                        if f["changes_results_in_any_seed"] else
                        "A float32 comparison changes no answer in any seed, so the two ways give the same results here.")
    d = s["drift"]
    for a in AGES:
        if a in d["closed"]:
            _stat(v, f"drift.closed.{a}", d["closed"][a]["accuracy"])
            v[f"drift.n.{a}"] = f"{summary['per_seed'][str(seeds[0])]['drift']['closed'][a]['n']:,}"
        if a in d["standard"]:
            for k, tag in (("right", "right"), ("wrong", "wrong"), ("called_unmonitored", "called")):
                _stat(v, f"drift.std.{a}.{tag}", d["standard"][a][k])
    for k in D90_SETS:
        if k in s["crossdata"]:
            _stat(v, f"d90.{k}", s["crossdata"][k]["accuracy"])
            v[f"d90.n.{k}"] = f"{s['crossdata'][k]['n']:,}"
            v[f"d90.sites.{k}"] = str(s['crossdata'][k]["n_sites_present"])
    man = _read(Path(root) / f"seed{seeds[0]}" / "scores" / "closed.json") or {}
    dr = man.get("drift") or {}
    for a in DRIFT_AGES:
        v[f"drift.removed.{a}"] = f"{dr.get('n_removed_seen_in_training_file', {}).get(a, 'n/a')}"
    # per-site error concentration
    if ps and ps.get("closed"):
        c = ps["closed"]["summary"]
        for key, tag in (("top5_share", "top5"), ("even_top5", "even5"), ("top10_share", "top10"), ("even_top10", "even10")):
            v[f"ps.{tag}"] = _p(c[key]["mean"], 1)
        v["ps.errors"] = f"{c['errors']['mean']:,.0f}"
        pairs = ps["closed"].get("pairs") or []
        v["ps.pair"], v["ps.pair.share"] = "undefined here, because no site pair has a repeated confusion", "0%"
        if pairs:
            p0 = pairs[0]
            nm = lambda n, i: n if n else f"site {i}"
            v["ps.pair"] = f"{nm(p0['true_name'], p0['true'])} called {nm(p0['pred_name'], p0['pred'])}"
            v["ps.pair.share"] = _p(p0["mean_count"] / max(c["errors"]["mean"], 1e-9), 0)
    if ps and ps.get("drift"):
        for a in ps["drift"]["ages"]:
            sm = ps["drift"]["by_age"][a]["summary"]
            v[f"ps.drift.top5.{a}"] = _p(sm["top5_share"]["mean"], 1)
            v[f"ps.drift.even5.{a}"] = _p(sm["even_top5"]["mean"], 1)
    # leakage
    for key, e in (leak.get("settings") or {}).items():
        v[f"lk.{key}.M"] = str(e["M"])
        v[f"lk.{key}.log2M"] = _bits(e["log2M"])
        for stat, tag in (("leakage_cm", "cm"), ("mi_ce", "ce"), ("mi_fano", "fano"), ("mi_plugin", "plugin"), ("leakage_acc", "acc")):
            v[f"lk.{key}.{tag}"] = _bits(e["point"][stat]["mean"])
        v[f"lk.{key}.null"] = _bits(e["null"]["leakage_cm"])
    o = leak.get("open_world")
    if o:
        v["lk.open.K"] = str(o["K"])
        v["lk.open.log2K"] = _bits(o["log2K"])
        v["lk.open.cm"] = _bits(o["max_leakage"]["point"]["mean"])
        v["lk.open.null"] = _bits(o["max_leakage"]["null"])
        for q, e in o["by_ratio"].items():
            v[f"lk.open.{q}.entropy"] = _bits(e["entropy"])
            v[f"lk.open.{q}.acc"] = _p(e["accuracy"]["mean"])
            for stat in ("mi_fano", "mi_ce", "mi_plugin"):
                v[f"lk.open.{q}.{stat[3:]}"] = _bits(e[stat]["point"]["mean"])
    for k in [k for k in v if k.endswith(".s0")]:          # the docs name three seeds; a run with fewer seeds shows n/a
        for i in (1, 2):
            v.setdefault(f"{k[:-3]}.s{i}", "n/a")
    return v


def fill(text, vals):
    """Replace every {{key}} by its text. -> (filled text, sorted list of keys with no value)."""
    missing = set()

    def sub(m):
        k = m.group(1)
        if k in vals:
            return vals[k]
        missing.add(k)
        return m.group(0)
    return PLACEHOLDER.sub(sub, text), sorted(missing)


# ---------------------------------------------------------------- Markdown to HTML (the small subset the docs use)
CSS = """
body{margin:0;background:#fbfaf7;color:#1f2933;font:17px/1.65 Georgia,'Times New Roman',serif}
main{max-width:46rem;margin:0 auto;padding:3rem 1.2rem 5rem}
h1,h2,h3,table,figcaption{font-family:'Helvetica Neue',Arial,sans-serif}
h1{font-size:2rem;line-height:1.2;color:#1b365d}
h2{font-size:1.3rem;margin:2.4rem 0 .6rem;color:#1b365d;border-bottom:1px solid #c9ced6;padding-bottom:.25rem}
h3{font-size:1.05rem;margin:1.6rem 0 .4rem;color:#1b365d}
code,pre{font-family:Menlo,Consolas,monospace;font-size:.88em;background:#f0eee8}
pre{padding:.7rem;overflow-x:auto}
img{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:.88rem;margin:1.2rem 0}
th,td{padding:.35rem .5rem;text-align:right;border-bottom:1px solid #c9ced6}
th:first-child,td:first-child{text-align:left}
thead th{border-top:2px solid #1f2933;border-bottom:1px solid #1f2933}
"""


def _inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: f'<a href="{m.group(2)[:-4]}.pdf"><img src="{m.group(2)}" alt="{m.group(1)}"></a>'
               if m.group(2).endswith(".png") else f'<img src="{m.group(2)}" alt="{m.group(1)}">', s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<em>\1</em>", s)


def md_to_html(md):
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
        elif re.match(r"#{1,4} ", ln):
            n = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{n}>{_inline(ln[n + 1:])}</h{n}>")
            i += 1
        elif ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in lines[i:j]]
            head, body = rows[0], [r for r in rows[2:]]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>")
            i = j
        elif re.match(r"(\s*[-*] |\d+\. )", ln):
            ordered = bool(re.match(r"\d+\. ", ln))
            j, items = i, []
            while j < len(lines) and re.match(r"(\s*[-*] |\d+\. )", lines[j]):
                items.append(re.sub(r"^\s*([-*]|\d+\.) ", "", lines[j]))
                j += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(t)}</li>" for t in items) + f"</{tag}>")
            i = j
        elif ln.strip() == "":
            i += 1
        else:
            j = i
            while j < len(lines) and lines[j].strip() and not re.match(r"(#{1,4} |\||```|\s*[-*] |\d+\. )", lines[j]):
                j += 1
            out.append("<p>" + _inline(" ".join(lines[i:j])) + "</p>")
            i = j
    return "\n".join(out)


def page(md, title):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>{md_to_html(md)}</main></body></html>")


def docs_dir():
    here = Path(__file__).resolve().parents[2] / "docs"
    return here if here.exists() else Path("docs")


def build(root, summary, ps, leak, docs=None):
    """Write the filled docs and the HTML page under <root>/report. -> list of unfilled keys (empty when complete)."""
    root, docs = Path(root), Path(docs) if docs else docs_dir()
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    vals = values(root, summary, ps, leak)
    unfilled = []
    for name in DOCS:
        text, miss = fill((docs / name).read_text(), vals)
        unfilled += [f"{name}: {k}" for k in miss]
        (out / name).write_text(text)
        if name == "full-report.md":
            (out / "full-report.html").write_text(page(text, "Deep Fingerprinting: reproduction, open world, drift and leakage"))
    (out / "unfilled.txt").write_text("\n".join(unfilled) + ("\n" if unfilled else ""))
    if unfilled:
        print("UNFILLED PLACEHOLDERS:\n  " + "\n  ".join(unfilled))
    return unfilled


def main():
    ap = argparse.ArgumentParser(description="fill the docs with the numbers of a run")
    ap.add_argument("--root", default="runs/v2")
    ap.add_argument("--docs", help="folder with the template docs (default: docs/ of the repository)")
    ap.add_argument("--template-html", action="store_true",
                    help="only rewrite docs/full-report.html from the template, placeholders left unfilled (no run needed)")
    a = ap.parse_args()
    if a.template_html:
        d = Path(a.docs) if a.docs else docs_dir()
        (d / "full-report.html").write_text(page((d / "full-report.md").read_text(), "Deep Fingerprinting: reproduction, open world, drift and leakage"))
        return
    r = Path(a.root) / "results"
    summary, ps, leak = (json.loads((r / n).read_text()) for n in ("summary.json", "persite.json", "leakage.json"))
    build(a.root, summary, ps, leak, a.docs)


if __name__ == "__main__":
    main()
