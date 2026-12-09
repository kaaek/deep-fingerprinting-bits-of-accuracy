"""Results, figures and the filled docs/defenses.md of the defended experiment. Offline: reads only the saved scores.

    python -m df_repro.defreport --root runs/v2 [--open-world]

docs/defenses.md is a template whose numbers are placeholders like {{df.wt.ad.acc}}. This step runs `defresults.derive`, draws the
figures (`defense_figures`) and fills the template with the same machinery as `report.py` (`report.fill`, `report.page`). Output under
<root>/defended/: results/defended.json, report/figures/*.png|pdf, report/defenses.md, report/defenses.html, report/unfilled.txt.

Keys (percent values are fractions shown as %; `.sd` is the sample standard deviation over seeds, in points):
    df.seeds, df.n_seeds, df.log2M
    df.undef.<m>          undefended reference; m = acc, acc.sd, cm (maximal leakage), ce, fano, plugin, accbound (log2(M x accuracy)), null
    df.<k>.bw, .bw.sd, .bw.cut, .lat, .cut      defense k (wtfpad, wt): bandwidth overhead, after the cut at 5000 cells, latency proxy,
                                                share of traces cut at 5000 cells
    df.<k>.paper, df.<k>.gap                    the DF paper's accuracy for the adaptive attacker, and ours minus the paper's (points)
    df.<k>.<a>.<m>        attacker a (ad adaptive, na naive); m as for undef, plus drop (points below the undefended accuracy)
    df.<k>.<a>.open.<m>   open world (tpr, det, mis, fpr, tau, prec.<r> for r in 1, 10, 100, 1000, cm, plugin.1, plugin.100): "not run" without --open-world
    df.undef.open.<m>     the same for the undefended Standard model
"""
import argparse
import json
from pathlib import Path

from . import defense_figures, defresults
from .defenses import NAMES, PAPER_ACCURACY
from .report import _bits, _p, _sd, docs_dir, fill, page

KEY = {"wtfpad": "wtfpad", "walkietalkie": "wt"}
ATT = {"adaptive": "ad", "naive": "na"}
NOT_RUN = "not run"
RATIOS = ("1", "10", "100", "1000")


def _closed(v, pre, c, acc_ref=None):
    acc = c["point"]["accuracy"]
    v[f"{pre}.acc"], v[f"{pre}.acc.sd"] = _p(acc["mean"]), _sd(acc["std"])
    for stat, tag in (("leakage_cm", "cm"), ("mi_ce", "ce"), ("mi_fano", "fano"), ("mi_plugin", "plugin"), ("leakage_acc", "accbound")):
        v[f"{pre}.{tag}"] = _bits(c["point"][stat]["mean"])
    v[f"{pre}.null"] = _bits(c["null"]["leakage_cm"])
    if acc_ref is not None:
        v[f"{pre}.drop"] = f"{100 * (acc_ref - acc['mean']):.1f}"


def _open(v, pre, o):
    keys = ["tpr", "det", "mis", "fpr", "tau", "cm", "plugin.1", "plugin.100"] + [f"prec.{r}" for r in RATIOS]
    if not o:
        v.update({f"{pre}.{k}": NOT_RUN for k in keys})
        return
    r = o["rates"]
    for tag, k in (("tpr", "strict_tpr"), ("det", "detection"), ("mis", "misidentified"), ("fpr", "fpr")):
        v[f"{pre}.{tag}"] = _p(r[k]["mean"], 3 if k == "fpr" else 2)
    for q in RATIOS:
        v[f"{pre}.prec.{q}"] = _p(o["precision"]["strict"][q]["mean"])
    lk = o["leakage"]
    v[f"{pre}.tau"] = f"{lk['tau']['mean']:.10f}"
    v[f"{pre}.cm"] = _bits(lk["max_leakage"]["point"]["mean"])
    for q in ("1", "100"):
        v[f"{pre}.plugin.{q}"] = _bits(lk["by_ratio"][q]["mi_plugin"]["point"]["mean"])


def values(res):
    """The `key -> text` table of the defended docs."""
    v = {"df.seeds": ", ".join(map(str, res["seeds"])), "df.n_seeds": str(len(res["seeds"]))}
    u = res["undefended"]["closed"]
    v["df.log2M"] = _bits(u["log2M"])
    _closed(v, "df.undef", u)
    _open(v, "df.undef.open", res["undefended"]["open"])
    ref = u["point"]["accuracy"]["mean"]
    for d in NAMES:
        k = KEY[d]
        e = res["by_defense"].get(d)
        if e is None:                                   # a defense that was not run: every key says so
            for key in [f"df.{k}.{s}" for s in ("bw", "bw.sd", "bw.cut", "lat", "cut", "paper", "gap")]:
                v[key] = NOT_RUN
            for a in ATT.values():
                for m in ("acc", "acc.sd", "drop", "cm", "ce", "fano", "plugin", "accbound", "null"):
                    v[f"df.{k}.{a}.{m}"] = NOT_RUN
                _open(v, f"df.{k}.{a}.open", None)
            continue
        o = e["overhead"]
        v[f"df.{k}.bw"], v[f"df.{k}.bw.sd"] = _p(o["bandwidth_overhead"]["mean"], 1), _sd(o["bandwidth_overhead"]["std"], 1)
        v[f"df.{k}.bw.cut"] = _p(o["bandwidth_overhead_after_cut"]["mean"], 1)
        v[f"df.{k}.lat"] = f"{o['latency_proxy']['mean']:.2f}"
        v[f"df.{k}.cut"] = _p(o["share_cut_at_5000"]["mean"], 1)
        v[f"df.{k}.paper"] = _p(PAPER_ACCURACY[d], 0)
        for att, a in ATT.items():
            _closed(v, f"df.{k}.{a}", e["closed"][att], ref)
            _open(v, f"df.{k}.{a}.open", None if e["open"] is None else e["open"][att])
        v[f"df.{k}.gap"] = f"{100 * (e['closed']['adaptive']['point']['accuracy']['mean'] - PAPER_ACCURACY[d]):+.1f}"
    return v


def build(root, res, docs=None):
    """Write the filled docs/defenses.md and its HTML page under <root>/defended/report. -> list of unfilled keys."""
    out = Path(root) / "defended" / "report"
    out.mkdir(parents=True, exist_ok=True)
    text, miss = fill((Path(docs) if docs else docs_dir()).joinpath("defenses.md").read_text(), values(res))
    (out / "defenses.md").write_text(text)
    (out / "defenses.html").write_text(page(text, "Defenses against website fingerprinting: Walkie-Talkie and a WTF-PAD approximation"))
    (out / "unfilled.txt").write_text("\n".join(f"defenses.md: {k}" for k in miss) + ("\n" if miss else ""))
    if miss:
        print("UNFILLED PLACEHOLDERS:\n  " + "\n  ".join(miss))
    return miss


def main(argv=None):
    ap = argparse.ArgumentParser(description="results, figures and docs of the defended experiment")
    ap.add_argument("--root", default="runs/v2")
    ap.add_argument("--defenses", nargs="+", choices=NAMES, default=list(NAMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--open-world", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--docs", help="folder with docs/defenses.md (default: docs/ of the repository)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    res = defresults.derive(root, a.defenses, a.seeds, a.open_world, n_boot=a.n_boot)
    (root / "defended" / "results").mkdir(parents=True, exist_ok=True)
    (root / "defended" / "results" / "defended.json").write_text(json.dumps(res, indent=2, allow_nan=True))
    bad = defresults.verify(res)
    if bad:
        print("MISMATCH:\n  " + "\n  ".join(bad))
    _, failed = defense_figures.make_all(res, root / "defended" / "report" / "figures")
    for f in failed:
        print("FIGURE FAILED:", f)
    build(root, res, a.docs)


if __name__ == "__main__":
    main()
