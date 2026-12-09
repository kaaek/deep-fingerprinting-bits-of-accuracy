"""Offline regeneration: rebuild results, tables, figures and report from the saved per-trace scores only.

    python -m df_repro.regen --run-dir runs/seed0              # one seed -> runs/seed0/regen/
    python -m df_repro.regen --runs runs --seeds 0 1 2         # every seed, drift.json, multiseed.json, persite.json, leakage.json, report.html
    python -m df_repro.regen --runs runs --report docs/report.html   # + docs/figures/*.png and *.pdf

No model, no weights, no GPU and no dataset are read: only runs/seedN/scores/*.npz (incl. leakage.npz, which holds the
full log-softmax for the leakage metrics) (+ manifests) and the training
histories. Nothing stored is overwritten (output goes to <run-dir>/regen or --out-dir); every regenerated number is
compared with the stored results.json and any difference is printed. Exit code 1 on a mismatch.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import openworld as ow
from . import runlog
from .aggregate import markdown, seed_record as agg_record, summarize
from .crossdata import build_result as cross_result, seed_record as cross_record
from .drift import AGES, seed_record as drift_record, summarize_drift
from .standard import results_from_scores


def threshold_results(sc, info):
    """openworld/results.json, rebuilt exactly as openworld.main builds it."""
    mon_v, unm_v, mon, unm = sc["mon_valid"], sc["unm_valid"], sc["mon_test"], sc["unm_test"]
    tau_star = ow.pick_tau(mon_v["conf"], unm_v["conf"], info["target_fpr"])
    rows = ow.evaluate_open(mon["conf"], mon["pred"], mon["y"], unm["conf"], ow.select_taus(tau_star))
    return {"seed": info["seed"], "exclude_overlap": info["exclude_overlap"], "max_unmonitored": info["max_unmonitored"],
            "n_pool": info["n_pool"], "n_unmonitored_valid": len(unm_v["conf"]), "tau_selected": tau_star,
            "target_fpr": info["target_fpr"], "n_monitored_test": len(mon["conf"]),
            "n_unmonitored_test": len(unm["conf"]), "rows": rows}


def diff(new, old, path=""):
    """Differences between regenerated `new` and stored `old` (only keys present in `old`; floats compared exactly,
    except `train_seconds`-style timings that regen copies)."""
    out = []
    if isinstance(old, dict):
        for k, v in old.items():
            if not isinstance(new, dict) or k not in new:
                out.append(f"{path}/{k}: missing in regenerated")
            else:
                out += diff(new[k], v, f"{path}/{k}")
    elif isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            out.append(f"{path}: length differs")
        else:
            for i, (a, b) in enumerate(zip(new, old)):
                out += diff(a, b, f"{path}[{i}]")
    elif isinstance(old, float) and old != old:
        if not (isinstance(new, float) and new != new):
            out.append(f"{path}: {new!r} vs stored nan")
    elif new != old:
        out.append(f"{path}: regenerated {new!r} vs stored {old!r}")
    return out


def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def plot_threshold(run_dir, out_dir, standard_results=None):
    """Draw open_world.png (and .pdf) from runs/seedN/scores/threshold.npz (left panel rows, right panel PR curves) and, if
    given, the Standard model lines (list of per-seed Standard results dicts, averaged over seeds)."""
    run = Path(run_dir)
    thr = run / "scores" / "threshold.npz"
    sc, info = runlog.load_scores(thr), _read(thr.with_suffix(".json"))
    rows = threshold_results(sc, info)["rows"]
    ow.plot(sc["mon_test"]["conf"], sc["unm_test"]["conf"], rows, Path(out_dir) / "open_world.png",
            standard=ow.standard_points(standard_results) if standard_results else None)


def regen_run(run_dir, out_dir=None, plot=True, quiet=False, standard_results=None):
    """Regenerate one seed. -> (regenerated dict, list of mismatches vs the stored files)."""
    run, mismatches = Path(run_dir), []
    out = Path(out_dir) if out_dir else run / "regen"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    thr = run / "scores" / "threshold.npz"
    if thr.exists():
        sc, info = runlog.load_scores(thr), _read(thr.with_suffix(".json"))
        r = threshold_results(sc, info)
        res["openworld"] = r
        (out / "openworld").mkdir(exist_ok=True)
        (out / "openworld" / "results.json").write_text(json.dumps(r, indent=2))
        (out / "openworld" / "table.md").write_text(ow.table_markdown(r["rows"]) + "\n")
        if plot:
            try:
                ow.plot(sc["mon_test"]["conf"], sc["unm_test"]["conf"], r["rows"], out / "openworld" / "open_world.png",
                        standard=ow.standard_points(standard_results) if standard_results else None)
            except ImportError:
                print("matplotlib not installed: skipped the plot", file=sys.stderr)
        stored = _read(run / "openworld" / "results.json")
        if stored:
            mismatches += [f"openworld {m}" for m in diff(r, stored)]
        tbl = run / "openworld" / "table.md"
        if tbl.exists() and tbl.read_text() != (out / "openworld" / "table.md").read_text():
            mismatches.append("openworld table.md differs")
    std = run / "scores" / "standard.npz"
    if std.exists():
        sc, info = runlog.load_scores(std), _read(std.with_suffix(".json"))
        hist = _read(run / "standard" / "train_history.json") or {}
        r = results_from_scores(sc, {**info["extra"], "history": hist.get("history", [])})
        res["standard"] = r
        (out / "standard").mkdir(exist_ok=True)
        (out / "standard" / "results.json").write_text(json.dumps(r, indent=2))
        stored = _read(run / "standard" / "results.json")
        if stored:
            mismatches += [f"standard {m}" for m in diff(r, {k: v for k, v in stored.items() if k != "history"})]
    drift = run / "scores" / "drift.npz"
    if drift.exists() and "openworld" in res:
        d, info = runlog.load_scores(drift), _read(drift.with_suffix(".json"))
        tags = [t for t in AGES if any(k.startswith(t + "__") for k in d)]
        per = {t: {k.split("__", 1)[1]: v for k, v in d.items() if k.startswith(t + "__")} for t in tags}
        base = _read(run / "metrics.json")
        res["drift"] = drift_record(per, res["openworld"]["tau_selected"], base["test_accuracy"] if base else None, tags)
        (out / "drift_seed.json").write_text(json.dumps(res["drift"], indent=2))
    cd = run / "scores" / "crossdata.npz"
    if cd.exists() and "openworld" in res:
        c, res["crossdata_info"] = runlog.load_scores(cd), _read(cd.with_suffix(".json"))
        base = _read(run / "metrics.json")
        res["crossdata"] = cross_record(c, res["openworld"]["tau_selected"], base["test_accuracy"] if base else None,
                                        res["crossdata_info"]["shared"])
    return res, mismatches


def regen_all(runs, seeds, out_dir=None, report_out=None, plot=True, npz=None):
    runs = Path(runs)
    out = Path(out_dir) if out_dir else runs / "regen"
    out.mkdir(parents=True, exist_ok=True)
    mismatches, recs, per_seed_drift, std_results, per_seed_cross, cross_info = [], [], {}, [], {}, None
    persite_names = None
    for s in seeds:       # Standard model lines on the figure are the mean over all seeds, so plot after the loop
        res, mm = regen_run(runs / f"seed{s}", out / f"seed{s}", plot=False)
        if "standard" in res:
            std_results.append(res["standard"])
        mismatches += [f"seed{s}: {m}" for m in mm]
        m = _read(runs / f"seed{s}" / "metrics.json")
        if m and "openworld" in res:
            recs.append(agg_record(m, res["openworld"]))
        if "drift" in res:
            per_seed_drift[str(s)] = res["drift"]
        if "crossdata" in res:
            per_seed_cross[str(s)], cross_info = res["crossdata"], res["crossdata_info"]
    if plot:
        for s in seeds:
            if (runs / f"seed{s}" / "scores" / "threshold.npz").exists():
                try:
                    plot_threshold(runs / f"seed{s}", out / f"seed{s}" / "openworld", std_results or None)
                except ImportError:
                    print("matplotlib not installed: skipped the plot", file=sys.stderr)
                    break
    if recs:
        summ = summarize(recs)
        (out / "multiseed.json").write_text(json.dumps({"seeds": list(seeds), "records": recs, "summary": summ}, indent=2))
        (out / "multiseed.md").write_text(markdown(recs, summ) + "\n")
        stored = _read(runs / "multiseed.json")
        if stored:
            mismatches += [f"multiseed {m}" for m in diff({"records": recs, "summary": summ}, {k: stored[k] for k in ("records", "summary")})]
    if per_seed_drift:
        tags = list(next(iter(per_seed_drift.values()))["closed"])
        result = {"per_seed": per_seed_drift, "summary": summarize_drift(per_seed_drift, tags)}
        (out / "drift_summary.json").write_text(json.dumps(result, indent=2))
        stored = _read(runs / "drift.json")
        if stored:
            mismatches += [f"drift {m}" for m in diff(result, {k: stored[k] for k in ("per_seed", "summary")})]
    if all((runs / f"seed{s}" / "scores" / "threshold.npz").exists() for s in seeds):
        from . import persite
        stored = _read(runs / "persite.json")
        persite_names = persite.load_names(npz) if npz else (stored.get("names") if stored else None)
        res = persite.analyze(runs, seeds, names=persite_names)
        persite.write(res, out / "persite.json")
        mismatches += [f"persite {m}" for m in persite.verify(res, runs)]
        if stored:
            mismatches += [f"persite {m}" for m in diff(_read(out / "persite.json"), stored)]
    if all((runs / f"seed{s}" / "scores" / "leakage.npz").exists() for s in seeds):
        from . import leakstudy
        res = leakstudy.analyze(runs, seeds, names=persite_names)
        (out / "leakage.json").write_text(json.dumps(res, indent=2))
        mismatches += [f"leakage {m}" for m in leakstudy.verify(res, runs)]
        stored = _read(runs / "leakage.json")
        if stored:
            mismatches += [f"leakage {m}" for m in diff(json.loads(json.dumps(res)), stored)]
    if per_seed_cross:
        result = cross_result(cross_info, per_seed_cross)
        (out / "crossdata.json").write_text(json.dumps(result, indent=2))
        stored = _read(runs / "crossdata.json")
        if stored:
            mismatches += [f"crossdata {m}" for m in diff(result, stored)]
    if report_out:
        from .report import FIG_DIR, render
        fig_dir = Path(report_out).parent / FIG_DIR
        Path(report_out).write_text(render(out_view(runs, out), seeds, fig_dir=fig_dir))
        if (out / "leakage.json").exists():            # docs/leakage.md beside the report, numbers from the JSON just written
            from . import leakstudy
            (Path(report_out).parent / "leakage.md").write_text(leakstudy.markdown(_read(out / "leakage.json"), FIG_DIR))
        if plot and (runs / f"seed{seeds[0]}" / "scores" / "threshold.npz").exists():     # open-world figure, seed 0
            plot_threshold(runs / f"seed{seeds[0]}", fig_dir, std_results or None)
    return mismatches


def out_view(runs, out):
    """The report reads results files under one root; regen output is arranged like runs/ would be, with the
    original metrics/drift copied in beside it (small JSON only)."""
    import shutil
    for s in [p for p in runs.glob("seed*") if p.is_dir()]:
        (out / s.name).mkdir(exist_ok=True)
        if (s / "metrics.json").exists():
            shutil.copy(s / "metrics.json", out / s.name / "metrics.json")
    for name in ("check", "awf100"):
        if (runs / name).exists():
            shutil.copytree(runs / name, out / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pt", "*.png"))
    if (out / "drift_summary.json").exists():
        old = _read(runs / "drift.json") or {}
        (out / "drift.json").write_text(json.dumps({**old, **_read(out / "drift_summary.json")}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description="regenerate results, tables, figure and report from saved scores")
    ap.add_argument("--run-dir", help="one run directory, e.g. runs/seed0")
    ap.add_argument("--runs", help="a runs/ directory: regenerate every seed + drift + multiseed (+ report)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out-dir", help="default: <run-dir>/regen or <runs>/regen")
    ap.add_argument("--report", help="with --runs: also write the HTML report here")
    ap.add_argument("--npz", help="the closed-world dataset, only to read the site names (per-site tables)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    if bool(a.run_dir) == bool(a.runs):
        ap.error("give exactly one of --run-dir / --runs")
    if a.run_dir:
        _, mm = regen_run(a.run_dir, a.out_dir, plot=not a.no_plot)
    else:
        mm = regen_all(a.runs, a.seeds, a.out_dir, a.report, plot=not a.no_plot, npz=a.npz)
    print("MISMATCH:\n  " + "\n  ".join(mm) if mm else "regenerated numbers equal the stored files")
    sys.exit(1 if mm else 0)


if __name__ == "__main__":
    main()
