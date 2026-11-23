"""Closed-world DF training: Adamax, lr 0.002, batch 128, 30 epochs (Table 1)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DEFAULT_NPZ, load_splits, print_stats
from .model import DF
from .runlog import sha256_file, write_history

PAPER_ACCURACY = 0.983  # DF paper Table 2 (its own 95-site dataset; comparison is approximate)


def to_input(xb: torch.Tensor, device) -> torch.Tensor:
    """int8 [b, 5000] -> float [b, 1, 5000] (one channel, as in the 1 x 5000 input)."""
    return xb.to(device).float().unsqueeze(1)


def train_step(model, opt, xb, yb):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, x, y, device, batch_size=256):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), batch_size):
        xb = to_input(torch.from_numpy(x[i:i + batch_size]), device)
        yb = torch.from_numpy(y[i:i + batch_size]).to(device)
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return correct / len(x), loss / len(x)


def seed_everything(seed: int) -> None:
    """torch.manual_seed fixes the initial weights and dropout masks (CPU and CUDA);
    np.random.seed fixes the per-epoch shuffle (`np.random.permutation` in the training loop)."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--out-dir", default="runs/awf100")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs: use only N traces per split")
    ap.add_argument("--seed", type=int, default=0,
                    help="one seed drives the 8:1:1 split, initial weights, epoch shuffling and dropout")
    a = ap.parse_args()

    seed_everything(a.seed)
    splits = load_splits(a.npz, seed=a.seed)
    if a.limit:
        rng = np.random.default_rng(a.seed)
        splits = {k: (x[i], y[i]) for k, (x, y) in splits.items()
                  for i in [np.sort(rng.permutation(len(x))[:a.limit])]}
    print_stats(splits)
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["valid"], splits["test"]

    device = torch.device(a.device)
    n_classes = int(max(ytr.max(), yva.max(), yte.max())) + 1
    model = DF(n_classes=n_classes).to(device)
    opt = torch.optim.Adamax(model.parameters(), lr=a.lr)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    history, t0 = [], time.time()
    for epoch in range(1, a.epochs + 1):
        t_ep = time.time()
        perm = np.random.permutation(len(xtr))
        losses = []
        for i in range(0, len(perm), a.batch_size):
            idx = np.sort(perm[i:i + a.batch_size])
            if len(idx) < 2:  # BatchNorm cannot train on a single sample
                continue
            xb = to_input(torch.from_numpy(xtr[idx]), device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            losses.append(train_step(model, opt, xb, yb))
        va_acc, va_loss = evaluate(model, xva, yva, device)
        tr_acc, tr_loss = evaluate(model, xtr[:10000], ytr[:10000], device)   # eval mode, first 10k training traces
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "valid_acc": va_acc, "valid_loss": va_loss,
                        "train_acc_first10k": tr_acc, "train_loss_first10k_eval": tr_loss,
                        "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t_ep})
        print(f"epoch {epoch:2d}  train_loss={np.mean(losses):.4f}  "
              f"valid_acc={va_acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    # Test set is touched once, with the final-epoch weights (no checkpoint picking).
    test_acc, test_loss = evaluate(model, xte, yte, device)
    train_acc, _ = evaluate(model, xtr[:10000], ytr[:10000], device)
    metrics = {"test_accuracy": test_acc, "paper_accuracy": PAPER_ACCURACY,
               "train_accuracy_first10k": train_acc, "test_loss": test_loss,
               "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr,
               "seed": a.seed, "n_train": len(xtr), "n_valid": len(xva), "n_test": len(xte),
               "device": str(device), "train_seconds": time.time() - t0,
               "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2**20
                                   if device.type == "cuda" else None),
               "history": history}
    torch.save(model.state_dict(), out / "df_awf100.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_history(out / "train_history.json", history, seed=a.seed, weights_sha256=sha256_file(out / "df_awf100.pt"))
    print(f"TEST accuracy {test_acc:.4f}   (paper: {PAPER_ACCURACY})")


if __name__ == "__main__":
    main()
