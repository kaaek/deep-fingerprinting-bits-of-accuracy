"""Open-world evaluation of the closed-world DF model (see docs/open-world.md).

Decision rule: run the closed-world model, take its largest softmax probability. If it is
below a threshold tau, answer "unmonitored" (label -1), otherwise answer the arg-max site.
The model is trained on monitored sites only; unmonitored traces are used to pick tau
(validation part) and to measure error rates (test part).

Metrics follow the DF paper (appendix B.2): the question is binary, "monitored or not?".
    TP = monitored trace flagged monitored      FN = monitored trace flagged unmonitored
    FP = unmonitored trace flagged monitored    TN = unmonitored trace flagged unmonitored
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .data import (DEFAULT_NPZ, DEFAULT_OPEN_NPZ, UNMONITORED, load_labels, load_splits,
                   load_unmonitored, overlapping_sites, split_unmonitored)
from .model import DF
from .train import to_input
from . import runlog

RATIOS = (1, 10, 100, 1000)                 # unmonitored : monitored visits
TAUS = (0.0, 0.5, 0.9, 0.99, 0.999)         # tau = 0 never rejects (plain closed-world model)


@torch.no_grad()
def softmax_scores(model, x, device, batch_size=256):
    """-> (confidence float [n], predicted site int [n]): max softmax probability and its arg-max."""
    model.eval()
    conf, pred = [], []
    for i in range(0, len(x), batch_size):
        p = model(to_input(torch.from_numpy(x[i:i + batch_size]), device)).softmax(1)
        c, k = p.max(1)
        conf.append(c.cpu().numpy())
        pred.append(k.cpu().numpy())
    return np.concatenate(conf), np.concatenate(pred)


def decide(conf, pred, tau):
    """Open-world answer per trace: the site, or UNMONITORED (-1) if confidence < tau."""
    return np.where(conf >= tau, pred, UNMONITORED)


def counts(tau, conf_mon, pred_mon, y_mon, conf_unm):
    """Confusion counts for the binary monitored/unmonitored question at threshold tau,
    plus `site_ok`: monitored traces flagged monitored AND given the right site."""
    ans = decide(conf_mon, pred_mon, tau)
    flagged_m = ans != UNMONITORED
    fp = int((conf_unm >= tau).sum())
    return {"tp": int(flagged_m.sum()), "fn": int((~flagged_m).sum()),
            "fp": fp, "tn": len(conf_unm) - fp, "site_ok": int((ans == y_mon).sum())}


def rates(c):
    """TPR = TP/(TP+FN), FPR = FP/(FP+TN), exact-site recall = site_ok/(TP+FN)."""
    n_mon, n_unm = c["tp"] + c["fn"], c["fp"] + c["tn"]
    return {"tpr": c["tp"] / n_mon, "fpr": c["fp"] / n_unm, "site_recall": c["site_ok"] / n_mon}


def precision_at_ratio(tpr, fpr, ratio):
    """Precision when `ratio` unmonitored visits occur per monitored visit.

    Per 1 monitored visit we expect `tpr` true alarms and `ratio * fpr` false alarms, so
    precision = tpr / (tpr + ratio * fpr). nan if the classifier never raises an alarm.
    """
    alarms = tpr + ratio * fpr
    return tpr / alarms if alarms > 0 else float("nan")


def evaluate_open(conf_mon, pred_mon, y_mon, conf_unm, taus=TAUS, ratios=RATIOS):
    """One row per tau: TPR, FPR, exact-site recall, and precision at each ratio."""
    rows = []
    for tau in taus:
        c = counts(tau, conf_mon, pred_mon, y_mon, conf_unm)
        r = rates(c)
        precision = {str(k): precision_at_ratio(r["tpr"], r["fpr"], k) for k in ratios}
        rows.append({"tau": float(tau), **r, "precision": precision, "false_alarms": c["fp"], "counts": c})
    return rows


def pick_tau(conf_mon, conf_unm, target_fpr=0.01):
    """Smallest tau whose FPR on the *validation* unmonitored traces is <= target_fpr.
    (Candidates are the observed confidences; the smaller tau, the more monitored traces kept.)"""
    cands = np.unique(np.concatenate([conf_mon, conf_unm]))
    for tau in cands:
        if (conf_unm >= tau).mean() <= target_fpr:
            return float(tau)
    return float(cands[-1]) + 1e-9  # nothing reaches the target: reject everything


def select_taus(tau_star):
    """Fixed grid plus the exact selected threshold (not a rounded copy of it)."""
    return sorted({*TAUS, float(tau_star)})


def table_markdown(rows, ratios=RATIOS):
    head = "| tau | TPR | FPR | site recall | " + " | ".join(f"prec {k}:1" for k in ratios) + " |"
    lines = [head, "|" + "---|" * (4 + len(ratios))]
    for r in rows:
        lines.append(f"| {r['tau']:.10g} | {r['tpr']:.4f} | {r['fpr']:.5f} | {r['site_recall']:.4f} | "
                     + " | ".join(f"{r['precision'][str(k)]:.3f}" for k in ratios) + " |")
    return "\n".join(lines)


# Okabe-Ito colorblind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7", "gray": "#7F7F7F"}
TAU_COLORS = [OI["gray"], OI["sky"], OI["green"], OI["black"], OI["orange"]]   # grid taus, in order
RATIO_COLORS = [OI["blue"], OI["green"], OI["orange"], OI["purple"]]


def load_standard_lines(paths):
    """Mean over seeds of the Standard model's stored operating points.

    Returns {"argmax": [(tpr, fpr), ...per seed], "tau1": [...]} read from
    runs/seedS/standard/results.json ('argmax' and 'at_valid_fpr_1pct'). Precision is evaluated per seed with
    precision_at_ratio and then averaged, which is how docs/results.md reports it.
    """
    return standard_points([json.loads(Path(p).read_text()) for p in paths])


def standard_points(results):
    """Same, from already-loaded Standard results dicts (one per seed)."""
    pts = {"argmax": [], "tau1": []}
    for d in results:
        pts["argmax"].append((d["argmax"]["tpr"], d["argmax"]["fpr"]))
        pts["tau1"].append((d["at_valid_fpr_1pct"]["tpr"], d["at_valid_fpr_1pct"]["fpr"]))
    return pts


def mean_precision(points, ratio):
    return float(np.mean([precision_at_ratio(t, f, ratio) for t, f in points]))


def plot(conf_mon, conf_unm, rows, path, ratios=RATIOS, standard=None):
    """Left: precision vs ratio for each tau (plus the Standard model if given). Right: PR curve per ratio."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5,
        "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    })
    grid_kw = dict(color="0.6", linestyle="--", linewidth=0.5, alpha=0.5)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    xs = np.logspace(0, 3, 50)
    selected = max(range(len(rows)), key=lambda i: rows[i]["tau"])   # the exact validation-picked tau is the largest
    for i, r in enumerate(rows):
        sel = i == selected
        color = OI["blue"] if sel else TAU_COLORS[min(i, len(TAU_COLORS) - 1)]
        label = r"$\tau$ = 0 (closed world)" if r["tau"] == 0 else (
            r"$\tau$ = %.8g (selected)" % r["tau"] if sel else r"$\tau$ = %g" % r["tau"])
        a1.plot(xs, [precision_at_ratio(r["tpr"], r["fpr"], x) for x in xs], color=color,
                lw=2.2 if sel else 1.4, label=label, zorder=3)
    if standard:
        for key, color, marker, label in (("argmax", OI["vermillion"], "s", "Standard model, arg-max"),
                                          ("tau1", OI["purple"], "D", r"Standard model, $\tau$ for 1% FPR")):
            a1.plot(xs, [mean_precision(standard[key], x) for x in xs], color=color, lw=1.8, ls="--",
                    label=label, zorder=4)
            mx = np.array(ratios, dtype=float)
            a1.plot(mx, [mean_precision(standard[key], x) for x in mx], color=color, ls="none", marker=marker,
                    ms=6, mec="white", mew=0.6, zorder=5)
    a1.set(xscale="log", ylim=(0, 1.02), xlim=(1, 1000))
    a1.set_xlabel("Ratio of Unmonitored to Monitored Visits")
    a1.set_ylabel("Precision")
    a1.set_title("Precision versus Base Rate", loc="left", fontweight="bold")
    a1.grid(True, which="major", **grid_kw)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, columnspacing=1.5,
              handlelength=2.2, labelspacing=0.4)
    # Full threshold sweep: one operating point per distinct score (TPR/FPR via sorted counts), not a subsample.
    # Scores are float32 and saturate at exactly 1.0, so TPR cannot go below the share of monitored traces at 1.0.
    taus = np.unique(np.concatenate([conf_mon, conf_unm, [0.0]]))
    sm, su = np.sort(conf_mon), np.sort(conf_unm)
    tpr = 1 - np.searchsorted(sm, taus, side="left") / len(sm)       # share with conf >= tau
    fpr = 1 - np.searchsorted(su, taus, side="left") / len(su)
    for j, k in enumerate(ratios):
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = tpr / (tpr + k * fpr)
        a2.plot(tpr, prec, color=RATIO_COLORS[j % len(RATIO_COLORS)], lw=1.6, label=f"{k}:1", zorder=3)
        sr = rows[selected]
        a2.plot([sr["tpr"]], [precision_at_ratio(sr["tpr"], sr["fpr"], k)], ls="none", marker="x", ms=9,
                color=RATIO_COLORS[j % len(RATIO_COLORS)], mew=1.8, zorder=6)
    a2.plot([], [], ls="none", marker="x", ms=9, color="0.25", mew=1.8,
            label=r"Selected $\tau$ = %.8g" % rows[selected]["tau"])
    a2.set(ylim=(0, 1.02))
    a2.set_xlabel("Recall (TPR)")
    a2.set_ylabel("Precision")
    a2.set_title("Precision-Recall Curves", loc="left", fontweight="bold")
    a2.grid(True, **grid_kw)
    a2.legend(title="Unmonitored : Monitored visits", loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5,
              frameon=False, columnspacing=1.2)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description="open-world evaluation of the DF model")
    ap.add_argument("--npz", default=DEFAULT_NPZ, help="closed-world file (monitored sites)")
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ, help="unmonitored pool")
    ap.add_argument("--weights", default="runs/awf100/df_awf100.pt")
    ap.add_argument("--out-dir", default="runs/openworld")
    ap.add_argument("--max-unmonitored", type=int, default=0,
                    help="0 = whole pool (default); N = random sample of N pool traces")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the monitored split (must match training) and of the unmonitored valid/test split")
    ap.add_argument("--target-fpr", type=float, default=0.01, help="validation FPR used to pick tau")
    ap.add_argument("--exclude-overlap", action="store_true",
                    help="drop pool traces whose site is one of the monitored sites")
    ap.add_argument("--standard-results", nargs="*", default=None,
                    help="runs/seedS/standard/results.json files; adds the Standard model lines to the plot "
                         "(default: runs/seed*/standard/results.json if present)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    state = torch.load(a.weights, map_location=device, weights_only=True)
    model = DF(n_classes=state["classifier.8.weight"].shape[0]).to(device)
    model.load_state_dict(state)
    meta = Path(a.weights).with_name("metrics.json")   # written by train.py next to the weights
    if meta.exists() and json.loads(meta.read_text()).get("seed") != a.seed:
        raise SystemExit(f"--seed {a.seed} does not match the seed these weights were trained with "
                         f"({json.loads(meta.read_text()).get('seed')}): the monitored split would leak")

    splits = load_splits(a.npz, seed=a.seed)
    x_valid = splits["valid"][0]
    x_mon, y_mon = splits["test"]
    pool, keep = load_unmonitored(a.open_npz, max_traces=a.max_unmonitored, return_index=True)
    i_val, i_test = split_unmonitored(len(pool), seed=a.seed)      # same split as without the option
    if a.exclude_overlap:                             # then drop overlapping-site traces from it
        bad = overlapping_sites(load_labels(a.open_npz)[keep], load_labels(a.npz))
        print(f"excluding {int(bad.sum())} of {len(pool)} sampled pool traces from monitored sites "
              f"({int(bad[i_val].sum())} validation, {int(bad[i_test].sum())} test)")
        i_val, i_test = i_val[~bad[i_val]], i_test[~bad[i_test]]
    sc = {"mon_valid": runlog.threshold_scores(model, x_valid, device),
          "unm_valid": runlog.threshold_scores(model, pool[i_val], device),
          "mon_test": runlog.threshold_scores(model, x_mon, device),
          "unm_test": runlog.threshold_scores(model, pool[i_test], device)}
    sc["mon_valid"]["y"], sc["mon_test"]["y"] = splits["valid"][1], y_mon
    sc["unm_valid"]["pool_index"], sc["unm_test"]["pool_index"] = keep[i_val], keep[i_test]
    cm_val, cu_val, cm, pm, cu = (sc["mon_valid"]["conf"], sc["unm_valid"]["conf"], sc["mon_test"]["conf"],
                                  sc["mon_test"]["pred"], sc["unm_test"]["conf"])

    tau_star = pick_tau(cm_val, cu_val, a.target_fpr)
    taus = select_taus(tau_star)
    rows = evaluate_open(cm, pm, y_mon, cu, taus)
    print(f"monitored test traces {len(cm)}, unmonitored test traces {len(cu)}; "
          f"tau picked on validation for FPR<={a.target_fpr}: {tau_star:.6f}")
    print(table_markdown(rows))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"seed": a.seed, "exclude_overlap": a.exclude_overlap, "max_unmonitored": a.max_unmonitored,
         "n_pool": len(pool), "n_unmonitored_valid": len(i_val), "tau_selected": tau_star, "target_fpr": a.target_fpr, "n_monitored_test": len(cm),
         "n_unmonitored_test": len(cu), "rows": rows}, indent=2))
    runlog.save_scores(out.parent / "scores" / "threshold.npz" if out.name == "openworld" else out / "threshold_scores.npz",
                       sc, seed=a.seed, weights=str(a.weights), weights_sha256=runlog.sha256_file(a.weights),
                       exclude_overlap=a.exclude_overlap, max_unmonitored=a.max_unmonitored, n_pool=len(pool),
                       target_fpr=a.target_fpr)
    (out / "table.md").write_text(table_markdown(rows) + "\n")
    try:
        std_paths = a.standard_results if a.standard_results is not None else sorted(
            glob.glob("runs/seed*/standard/results.json"))
        plot(cm, cu, rows, out / "open_world.png", standard=load_standard_lines(std_paths) if std_paths else None)
    except ImportError:
        print("matplotlib not installed: skipped the plot (uv pip install matplotlib)")


if __name__ == "__main__":
    main()
