"""Write the new run logs for an EXISTING run (trained before logging was added), without retraining.

    python -m df_repro.backfill --src-run runs/seed0 --run-dir /data/runs/seed0 --seed 0

Reads the saved weights (df_awf100.pt, standard/df_standard.pt) from --src-run, runs inference once on GPU, and writes
into --run-dir: openworld/{results.json,table.md,open_world.png}, scores/{threshold,standard}.npz (+ manifests) and
train_history.json (the per-epoch history that the old metrics.json already holds; the old runs never recorded learning
rate, train accuracy or epoch time, so those fields are absent, flagged in the file). Stored results are compared with the
recomputed ones; differences are printed. Drift: `python -m df_repro.drift --runs <run root>` after backfilling.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from . import openworld, runlog
from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ, load_splits, load_unmonitored
from .model import DF
from .regen import diff
from .standard import N_SITES, UNM_CLASS, results_from_scores, split_pool_for_standard


def backfill_history(src: Path, dst: Path, key_file, out_name, **meta):
    d = json.loads((src / key_file).read_text())
    hist = d["history"]
    runlog.write_history(dst / out_name, hist, backfilled=True,
                         missing_fields=["train_acc_first10k", "lr", "epoch_seconds"], **meta)


def main():
    ap = argparse.ArgumentParser(description="backfill run logs from saved weights")
    ap.add_argument("--src-run", required=True)
    ap.add_argument("--run-dir", required=True, help="where the new logs go (use the big partition)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    src, dst, seed = Path(a.src_run), Path(a.run_dir), a.seed
    stored_ow = json.loads((src / "openworld" / "results.json").read_text())
    if stored_ow["exclude_overlap"] or stored_ow["max_unmonitored"]:
        raise SystemExit("backfill supports whole-pool runs without --exclude-overlap only")
    (dst / "standard").mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "metrics.json", dst / "metrics.json")
    mismatches = []

    # threshold model: the live evaluation command itself, so the logging path is the one new runs use
    sys.argv = ["openworld", "--npz", a.npz, "--open-npz", a.open_npz, "--weights", str(src / "df_awf100.pt"),
                "--out-dir", str(dst / "openworld"), "--seed", str(seed), "--target-fpr", str(stored_ow["target_fpr"]),
                "--device", a.device]
    openworld.main()
    new = json.loads((dst / "openworld" / "results.json").read_text())
    mismatches += [f"openworld {m}" for m in diff(new, stored_ow)]
    # the metrics file's weights checksum must match what the manifest recorded
    backfill_history(src, dst, "metrics.json", "train_history.json", seed=seed,
                     weights_sha256=runlog.sha256_file(src / "df_awf100.pt"))

    sp = src / "standard" / "df_standard.pt"
    if sp.exists():
        device = torch.device(a.device)
        stored_std = json.loads((src / "standard" / "results.json").read_text())
        splits = load_splits(a.npz, seed=seed)
        pool = load_unmonitored(a.open_npz, seed=seed)
        i_tr, i_va, i_te = split_pool_for_standard(len(pool), seed)
        model = DF(n_classes=N_SITES + 1).to(device)
        model.load_state_dict(torch.load(sp, map_location=device, weights_only=True))
        sc = {"mon_test": runlog.standard_scores(model, splits["test"][0], device, N_SITES),
              "unm_test": runlog.standard_scores(model, pool[i_te], device, N_SITES),
              "mon_valid": runlog.standard_scores(model, splits["valid"][0], device, N_SITES),
              "unm_valid": runlog.standard_scores(model, pool[i_va], device, N_SITES)}
        sc["mon_test"]["y"], sc["mon_valid"]["y"] = splits["test"][1], splits["valid"][1]
        sc["unm_test"]["pool_index"], sc["unm_valid"]["pool_index"] = i_te, i_va
        extra = {k: stored_std[k] for k in ("seed", "best_epoch", "best_valid_acc", "n_train_unmonitored",
                                            "n_valid_unmonitored", "train_seconds")}
        res = results_from_scores(sc, {**extra, "history": stored_std["history"]})
        runlog.save_scores(dst / "scores" / "standard.npz", sc, seed=seed, weights_sha256=runlog.sha256_file(sp),
                           max_unmonitored=0, n_pool=len(pool), extra=extra, backfilled=True)
        (dst / "standard" / "results.json").write_text(json.dumps(res, indent=2))
        shutil.copy(sp, dst / "standard" / "df_standard.pt")
        backfill_history(src, dst, "standard/results.json", "standard/train_history.json", seed=seed,
                         weights_sha256=runlog.sha256_file(sp), best_epoch=stored_std["best_epoch"])
        mismatches += [f"standard {m}" for m in diff(res, {k: v for k, v in stored_std.items() if k != "history"})]
    shutil.copy(src / "df_awf100.pt", dst / "df_awf100.pt")
    print("BACKFILL MISMATCHES:\n  " + "\n  ".join(mismatches) if mismatches else "backfill: recomputed values equal the stored results.json")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
