"""DF "Standard" model: 101 outputs, the unmonitored traces are an explicit extra class (label 100).

Same network and hyperparameters as the closed-world DF (`model.DF`, Adamax, lr 0.002, batch 128, 30 epochs);
only the output layer has one more unit and the training set contains unmonitored traces.

Pool split for one seed (the 80% test part is identical to the threshold method's test part, so both methods
are scored on the very same traces):
    test  = `split_unmonitored(n, seed)[1]`  (80%)
    the other 20% is cut again: 8/9 -> training class, 1/9 -> validation (mirrors the 8:1:1 monitored split).
The checkpoint with the best validation accuracy (monitored valid + unmonitored valid) is kept.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ, load_splits, load_unmonitored, split_unmonitored
from .model import DF
from .openworld import RATIOS, pick_tau, precision_at_ratio
from . import runlog
from .train import evaluate, seed_everything, to_input, train_step

N_SITES = 100
UNM_CLASS = N_SITES  # label of the explicit "unmonitored" class (the 101st output)


def split_pool_for_standard(n: int, seed: int):
    """-> (train, valid, test) index arrays into the pool. `test` equals the threshold method's test part."""
    rest, test = split_unmonitored(n, valid_frac=0.2, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    rest = rng.permutation(rest)
    k = int(round(len(rest) * 8 / 9))
    return np.sort(rest[:k]), np.sort(rest[k:]), test


@torch.no_grad()
def probs(model, x, device, batch_size=256):
    """softmax matrix float32 [n, 101]."""
    model.eval()
    out = [model(to_input(torch.from_numpy(x[i:i + batch_size]), device)).softmax(1).cpu().numpy()
           for i in range(0, len(x), batch_size)]
    return np.concatenate(out)


def evaluate_standard(p_mon, y_mon, p_unm, ratios=RATIOS):
    """Operating point 'argmax': flagged monitored iff the arg-max class is a site. TPR on monitored test, FPR on unmonitored test."""
    flag_m = p_mon.argmax(1) != UNM_CLASS
    tpr = float(flag_m.mean())
    fpr = float((p_unm.argmax(1) != UNM_CLASS).mean())
    site = float((p_mon.argmax(1) == y_mon).mean())
    return {"tpr": tpr, "fpr": fpr, "false_alarms": int((p_unm.argmax(1) != UNM_CLASS).sum()),
            "site_recall": site, "precision": {str(k): precision_at_ratio(tpr, fpr, k) for k in ratios}}


def site_score(p):
    """Confidence that a trace is a monitored site: 1 - P(unmonitored), computed as the sum of the 100 site probabilities."""
    return p[:, :N_SITES].sum(1)


def evaluate_standard_at_fpr(p_mon_val, p_unm_val, p_mon, y_mon, p_unm, target=0.01, ratios=RATIOS):
    """Second operating point: flag monitored iff score >= tau, tau = smallest value with validation FPR <= target
    (same rule as the threshold method). Site answer is the arg-max over the 100 sites."""
    tau = pick_tau(site_score(p_mon_val), site_score(p_unm_val), target)
    flag = site_score(p_mon) >= tau
    tpr = float(flag.mean())
    fa = int((site_score(p_unm) >= tau).sum())
    fpr = fa / len(p_unm)
    site = float(((p_mon[:, :N_SITES].argmax(1) == y_mon) & flag).mean())
    return {"tau": tau, "tpr": tpr, "fpr": fpr, "false_alarms": fa, "site_recall": site,
            "precision": {str(k): precision_at_ratio(tpr, fpr, k) for k in ratios}}


def _std_counts(flag_m, flag_u):
    tp, fp = int(flag_m.sum()), int(flag_u.sum())
    return {"tp": tp, "fn": len(flag_m) - tp, "fp": fp, "tn": len(flag_u) - fp}


def evaluate_standard_scores(mon, unm, ratios=RATIOS):
    """`evaluate_standard` from saved per-trace scores (runlog.standard_scores dicts; `mon` also holds `y`)."""
    flag_m, flag_u = mon["pred"] != UNM_CLASS, unm["pred"] != UNM_CLASS
    tpr, fpr = float(flag_m.mean()), float(flag_u.mean())
    return {"tpr": tpr, "fpr": fpr, "false_alarms": int(flag_u.sum()),
            "site_recall": float((mon["pred"] == mon["y"]).mean()),
            "precision": {str(k): precision_at_ratio(tpr, fpr, k) for k in ratios}, "counts": _std_counts(flag_m, flag_u)}


def evaluate_standard_at_fpr_scores(mon_val, unm_val, mon, unm, target=0.01, ratios=RATIOS):
    """`evaluate_standard_at_fpr` from saved per-trace scores."""
    tau = pick_tau(mon_val["site_score"], unm_val["site_score"], target)
    flag, flag_u = mon["site_score"] >= tau, unm["site_score"] >= tau
    tpr = float(flag.mean())
    fa = int(flag_u.sum())
    fpr = fa / len(flag_u)
    site = float(((mon["site_pred"] == mon["y"]) & flag).mean())
    return {"tau": tau, "tpr": tpr, "fpr": fpr, "false_alarms": fa, "site_recall": site,
            "precision": {str(k): precision_at_ratio(tpr, fpr, k) for k in ratios}, "counts": _std_counts(flag, flag_u)}


def results_from_scores(sc, extra):
    """The derived numbers of standard/results.json from the four splits' scores (`extra` = non-derived fields)."""
    mon, unm = sc["mon_test"], sc["unm_test"]
    return {**extra, "n_monitored_test": len(mon["pred"]), "n_unmonitored_test": len(unm["pred"]),
            "argmax": evaluate_standard_scores(mon, unm),
            "at_valid_fpr_1pct": evaluate_standard_at_fpr_scores(sc["mon_valid"], sc["unm_valid"], mon, unm),
            "monitored_closed_accuracy": float((mon["site_pred"] == mon["y"]).mean())}


def main():
    ap = argparse.ArgumentParser(description="train and evaluate the DF Standard model (101 classes)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--out-dir", default="runs/seed0/standard")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-unmonitored", type=int, default=0, help="0 = whole pool")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    seed_everything(a.seed)
    splits = load_splits(a.npz, seed=a.seed)
    pool = load_unmonitored(a.open_npz, max_traces=a.max_unmonitored, seed=a.seed)
    i_tr, i_va, i_te = split_pool_for_standard(len(pool), a.seed)
    (xtr_m, ytr_m), (xva_m, yva_m), (xte_m, yte_m) = splits["train"], splits["valid"], splits["test"]
    xtr = np.concatenate([xtr_m, pool[i_tr]])
    ytr = np.concatenate([ytr_m, np.full(len(i_tr), UNM_CLASS, dtype=np.int64)])
    xva = np.concatenate([xva_m, pool[i_va]])
    yva = np.concatenate([yva_m, np.full(len(i_va), UNM_CLASS, dtype=np.int64)])
    x_unm_te = pool[i_te]
    print(f"train {len(xtr)} ({len(i_tr)} unmonitored)  valid {len(xva)} ({len(i_va)} unmonitored)  "
          f"unmonitored test {len(i_te)}", flush=True)

    device = torch.device(a.device)
    model = DF(n_classes=N_SITES + 1).to(device)
    opt = torch.optim.Adamax(model.parameters(), lr=a.lr)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, best, best_state, t0 = [], -1.0, None, time.time()
    for epoch in range(1, a.epochs + 1):
        t_ep = time.time()
        perm = np.random.permutation(len(xtr))
        losses = []
        for i in range(0, len(perm), a.batch_size):
            idx = np.sort(perm[i:i + a.batch_size])
            if len(idx) < 2:
                continue
            losses.append(train_step(model, opt, to_input(torch.from_numpy(xtr[idx]), device),
                                     torch.from_numpy(ytr[idx]).to(device)))
        va_acc, va_loss = evaluate(model, xva, yva, device)
        tr_acc, tr_loss = evaluate(model, xtr[:10000], ytr[:10000], device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_acc": va_acc, "valid_loss": va_loss,
                        "train_acc_first10k": tr_acc, "train_loss_first10k_eval": tr_loss,
                        "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t_ep})
        if va_acc > best:
            best, best_epoch = va_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d} train_loss={np.mean(losses):.4f} valid_acc={va_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    torch.save(best_state, out / "df_standard.pt")

    sc = {"mon_test": runlog.standard_scores(model, xte_m, device, N_SITES),
          "unm_test": runlog.standard_scores(model, x_unm_te, device, N_SITES),
          "mon_valid": runlog.standard_scores(model, xva_m, device, N_SITES),
          "unm_valid": runlog.standard_scores(model, pool[i_va], device, N_SITES)}
    sc["mon_test"]["y"], sc["mon_valid"]["y"] = yte_m, yva_m
    sc["unm_test"]["pool_index"], sc["unm_valid"]["pool_index"] = i_te, i_va   # row numbers into the loaded pool
    res = results_from_scores(sc, {"seed": a.seed, "best_epoch": best_epoch, "best_valid_acc": best,
                                   "n_train_unmonitored": len(i_tr), "n_valid_unmonitored": len(i_va),
                                   "train_seconds": time.time() - t0, "history": history})
    runlog.save_scores(out.parent / "scores" / "standard.npz" if out.name == "standard" else out / "standard_scores.npz",
                       sc, seed=a.seed, weights_sha256=runlog.sha256_file(out / "df_standard.pt"),
                       max_unmonitored=a.max_unmonitored, n_pool=len(pool),
                       extra={k: res[k] for k in ("seed", "best_epoch", "best_valid_acc", "n_train_unmonitored",
                                                  "n_valid_unmonitored", "train_seconds")})
    runlog.write_history(out / "train_history.json", history, seed=a.seed,
                         weights_sha256=runlog.sha256_file(out / "df_standard.pt"), best_epoch=best_epoch)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print("done", json.dumps({k: res[k] for k in ("argmax", "at_valid_fpr_1pct")}))


if __name__ == "__main__":
    main()
