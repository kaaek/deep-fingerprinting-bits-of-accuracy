"""Aggregate per-seed runs into mean / std tables (see docs/results.md, "Multi-seed").

Expects, for each seed N, `runs/seedN/metrics.json` (train.py) and
`runs/seedN/openworld/results.json` (openworld.py). Std is the sample standard deviation
(ddof=1) across seeds; with 3 seeds it is itself a rough estimate.
"""
import argparse
import json
from pathlib import Path

import numpy as np

RATIOS = ("1", "10", "100", "1000")


def seed_record(metrics: dict, ow: dict) -> dict:
    """One seed's headline numbers, read at the exact selected tau."""
    row = next(r for r in ow["rows"] if r["tau"] == ow["tau_selected"])
    n_unm = ow["n_unmonitored_test"]
    return {"seed": metrics["seed"], "test_accuracy": metrics["test_accuracy"],
            "tau": ow["tau_selected"], "tpr": row["tpr"], "fpr": row["fpr"],
            "false_alarms": int(round(row["fpr"] * n_unm)), "n_unmonitored_test": n_unm,
            **{f"precision_{k}": row["precision"][k] for k in RATIOS}}


def summarize(records: list[dict]) -> dict:
    """metric -> {mean, std, values} over seeds."""
    out = {}
    for key in records[0]:
        if key in ("seed", "n_unmonitored_test"):
            continue
        v = np.array([r[key] for r in records], dtype=float)
        out[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                    "values": v.tolist()}
    return out


def markdown(records: list[dict], summ: dict) -> str:
    seeds = [r["seed"] for r in records]
    head = "| metric | mean | std | " + " | ".join(f"seed {s}" for s in seeds) + " |"
    lines = [head, "|" + "---|" * (3 + len(seeds))]
    for key, st in summ.items():
        if key == "tau":
            fmt = lambda x: f"{x:.10f}"
        elif key == "false_alarms":
            fmt = lambda x: f"{x:.0f}" if key == "false_alarms" else ""
        else:
            fmt = lambda x: f"{100 * x:.2f}%"
        std = "n/a" if np.isnan(st["std"]) else (f"{st['std']:.2e}" if key == "tau" else
              f"{st['std']:.1f}" if key == "false_alarms" else f"{100 * st['std']:.2f} pts")
        mean = f"{st['mean']:.1f}" if key == "false_alarms" else fmt(st["mean"])
        lines.append(f"| {key} | {mean} | {std} | " + " | ".join(fmt(x) for x in st["values"]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="aggregate multi-seed runs")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/multiseed.json")
    a = ap.parse_args()
    recs = []
    for s in a.seeds:
        d = Path(a.runs) / f"seed{s}"
        recs.append(seed_record(json.loads((d / "metrics.json").read_text()),
                                json.loads((d / "openworld" / "results.json").read_text())))
    summ = summarize(recs)
    Path(a.out).write_text(json.dumps({"seeds": a.seeds, "records": recs, "summary": summ}, indent=2))
    print(markdown(recs, summ))


if __name__ == "__main__":
    main()
