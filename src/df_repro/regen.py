"""Offline regeneration: every result, figure and report page from the saved per-trace scores only.

    python -m df_repro.regen --root runs/v2                      # three seeds
    python -m df_repro.regen --root runs/v2 --npz data/awf/tor_100w_2500tr.npz   # also put site names in persite.json

Reads <root>/seedN/scores/closed.npz and standard.npz (made by `score.py`) and metrics.json. It reads no model, no weights,
no GPU and no dataset (the dataset is touched only with --npz, to read the site names). Writes
    <root>/results/summary.json    closed world, Standard model open world, drift, Drift90 (results.py)
    <root>/results/persite.json    per-site error analysis of the closed-world model (persite.py)
    <root>/results/leakage.json    leakage of the closed-world model and of the Standard model (leakstudy.py)
    <root>/report/figures/*.png|pdf   the 14 figures (figures.py)
    <root>/report/*.md, full-report.html   the docs filled with the numbers (report.py)
Exit code 1 if a figure file is missing afterwards, with the list on stderr.
"""
import argparse
import json
import sys
from pathlib import Path

from . import figures, leakstudy, persite, results


def _write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=True))


def derive(root, seeds, names=None, n_boot=1000, n_perm=20, open_boot=leakstudy.OPEN_BOOT):
    """Write results/*.json under `root`. -> (summary, persite result, leakage result)."""
    root = Path(root)
    out = root / "results"
    summary = results.derive(root, seeds)
    _write(out / "summary.json", summary)
    ps = persite.analyze(root, seeds, names)
    persite.write(ps, out / "persite.json")
    leak = leakstudy.analyze(root, seeds, n_boot=n_boot, n_perm=n_perm, open_boot=open_boot)
    _write(out / "leakage.json", leak)
    bad = persite.verify(ps, root) + leakstudy.verify(leak, root)
    if bad:
        print("MISMATCH with the stored files:\n  " + "\n  ".join(bad), file=sys.stderr)
    return summary, json.loads((out / "persite.json").read_text()), leak, bad


def regenerate(root, seeds=(0, 1, 2), names=None, n_boot=1000, n_perm=20, open_boot=leakstudy.OPEN_BOOT, report=True):
    """Everything offline. -> (list of missing figure files, list of figure errors, list of mismatches)."""
    root = Path(root)
    summary, ps, leak, bad = derive(root, list(seeds), names, n_boot, n_perm, open_boot)
    fig_dir = root / "report" / "figures"
    _, failed = figures.make_all(summary, ps, leak, fig_dir)
    if report:
        from . import report as rp
        rp.build(root, summary, ps, leak)
    return figures.missing_files(fig_dir), failed, bad


def main():
    ap = argparse.ArgumentParser(description="regenerate results, figures and report from the saved scores")
    ap.add_argument("--root", default="runs/v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--npz", help="the closed-world dataset, only to read the site names")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap draws of the closed-world leakage")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    names = persite.load_names(a.npz) if a.npz else None
    missing, failed, bad = regenerate(a.root, a.seeds, names, n_boot=a.n_boot, report=not a.no_report)
    for f in failed:
        print("FIGURE FAILED:", f, file=sys.stderr)
    if missing:
        print("MISSING FIGURE FILES:\n  " + "\n  ".join(missing), file=sys.stderr)
        sys.exit(1)
    print(f"all {len(figures.FIGURES)} figures written under {Path(a.root) / 'report' / 'figures'}")


if __name__ == "__main__":
    main()
