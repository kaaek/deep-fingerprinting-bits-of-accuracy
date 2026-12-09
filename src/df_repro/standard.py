"""DF "Standard" model: 101 outputs, the unmonitored traces are an explicit extra class (label 100).

This is the model of the DF paper's open-world section ("Standard" model): the same network and hyperparameters as the
closed-world DF (`model.DF`, Adamax, lr 0.002, batch 128, 30 epochs). Only the output layer has one more unit and the
training set contains unmonitored traces as that extra class. The training code is the closed-world code. This file only
trains and saves the weights (and the per-epoch history, written last, so its presence marks a finished run). The scoring
of the traces is `score.py`, and the decision rule is `openworld.py`.

Pool split for one seed (`split_pool_for_standard`):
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

from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ, load_splits, load_unmonitored, split_unmonitored
from .model import DF
from . import runlog
from .train import evaluate, seed_everything, to_input, train_step

N_SITES = 100
UNM_CLASS = N_SITES  # label of the explicit "unmonitored" class (the 101st output)


def split_pool_for_standard(n: int, seed: int):
    """-> (train, valid, test) index arrays into the pool: 80% test, and the other 20% cut 8/9 train, 1/9 valid."""
    rest, test = split_unmonitored(n, valid_frac=0.2, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    rest = rng.permutation(rest)
    k = int(round(len(rest) * 8 / 9))
    return np.sort(rest[:k]), np.sort(rest[k:]), test


def main():
    ap = argparse.ArgumentParser(description="train and evaluate the DF Standard model (101 classes)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--out-dir", default="runs/v2/seed0/standard")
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
    # the history is written last: its presence marks a finished run (the pipeline skips a finished stage)
    runlog.write_history(out / "train_history.json", history, seed=a.seed, best_epoch=best_epoch, best_valid_acc=best,
                         n_train_monitored=len(xtr_m), n_train_unmonitored=len(i_tr), n_valid_unmonitored=len(i_va),
                         max_unmonitored=a.max_unmonitored, n_pool=len(pool), train_seconds=time.time() - t0,
                         weights_sha256=runlog.sha256_file(out / "df_standard.pt"))
    print(f"done: best epoch {best_epoch}, valid accuracy {best:.4f}")


if __name__ == "__main__":
    main()
