"""One stage of the defended experiment, run as a child process by `defended.py` (one process at a time, one GPU).

    python -m df_repro.defstage <stage> --defense wtfpad --seed 0 --out-dir runs/v2/defended/wtfpad/seed0 --undef-dir runs/v2/seed0 ...

Stages and their last output file (a finished stage is skipped by the orchestrator):
    defend          build the defended closed-world set once, write the overhead statistics        -> defense_stats.json
    train-closed    DF trained on the defended traces (adaptive attacker), same recipe as train.py -> train_history.json
    score-closed    the defended test traces scored by the adaptive model and by the undefended model of the same seed
                    (naive attacker, read from <undef-dir>/df_awf100.pt, never retrained)         -> scores/closed.json (+ .npz)
    train-standard  the Standard model trained on defended monitored and unmonitored traces       -> standard/train_history.json
    score-standard  adaptive and naive Standard models on the defended validation and test traces -> scores/standard_naive.json
The defended data is rebuilt inside every stage from (seed, defense): it is deterministic and the disk is too small to keep it.
The undefended files are only read. Nothing here writes outside --out-dir.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import defenses, runlog
from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ, load_npz, load_unmonitored, stratified_split
from .model import DF
from .score import _load_model
from .standard import N_SITES, UNM_CLASS, split_pool_for_standard
from .train import evaluate, seed_everything, to_input, train_step
from .wtfpad_approx import PARAMS as WTFPAD_PARAMS

STAGES = ("defend", "train-closed", "score-closed", "train-standard", "score-standard")


def closed_defended(a):
    """-> (x_undefended, x_defended, y, (train, valid, test) rows, stats). The seed fixes the split and the defense."""
    x, y, _ = load_npz(a.npz)
    rows = stratified_split(y, seed=a.seed)
    xd, st = defenses.defend_closed(a.defense, x, y, a.seed, rows[0], N_SITES)
    return x, xd, y, rows, st


def fit(xtr, ytr, xva, yva, n_classes, epochs, seed, device, keep_best=False, batch_size=128, lr=0.002, tag=""):
    """The training loop of train.py and standard.py (Adamax, batch 128, lr 0.002) on given arrays.
    -> (model, history, best_epoch, best_valid_acc). With keep_best the weights of the best validation epoch are returned."""
    seed_everything(seed)
    device = torch.device(device)
    model = DF(n_classes=n_classes).to(device)
    opt = torch.optim.Adamax(model.parameters(), lr=lr)
    history, best, best_state, best_epoch, t0 = [], -1.0, None, 0, time.time()
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        perm = np.random.permutation(len(xtr))
        losses = []
        for i in range(0, len(perm), batch_size):
            idx = np.sort(perm[i:i + batch_size])
            if len(idx) < 2:
                continue
            losses.append(train_step(model, opt, to_input(torch.from_numpy(xtr[idx]), device), torch.from_numpy(ytr[idx]).to(device)))
        va_acc, va_loss = evaluate(model, xva, yva, device)
        tr_acc, tr_loss = evaluate(model, xtr[:10000], ytr[:10000], device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_acc": va_acc, "valid_loss": va_loss,
                        "train_acc_first10k": tr_acc, "train_loss_first10k_eval": tr_loss,
                        "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t_ep})
        if va_acc > best:
            best, best_epoch = va_acc, epoch
            if keep_best:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d} {tag}train_loss={np.mean(losses):.4f} valid_acc={va_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if keep_best:
        model.load_state_dict(best_state)
    return model, history, best_epoch, best


# ------------------------------------------------------------------ closed world
def stage_defend(a):
    x, xd, y, rows, st = closed_defended(a)
    te = rows[2]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    test_stats = {"test_mean_defended_cells": float((xd[te] != 0).sum(1).mean()), "test_mean_real_cells": float((x[te] != 0).sum(1).mean())}
    print(f"defense {a.defense} seed {a.seed}: bandwidth overhead {st['bandwidth_overhead']:.3f}, latency proxy {st['latency_proxy']:.3f}, "
          f"share cut at 5000 {st['share_cut_at_5000']:.3f}", flush=True)
    (out / "defense_stats.json").write_text(json.dumps({
        "defense": a.defense, "label": defenses.LABEL[a.defense], "seed": a.seed, "stats": st, **test_stats,
        "defended_test_sha256": hashlib.sha256(np.ascontiguousarray(xd[te]).tobytes()).hexdigest(),
        "wtfpad_params": WTFPAD_PARAMS if a.defense == "wtfpad" else None,
        "is_approximation": a.defense == "wtfpad", "git": runlog.git_info()}, indent=2))


def stage_train_closed(a):
    _, xd, y, (tr, va, te), _ = closed_defended(a)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, hist, _, _ = fit(xd[tr], y[tr], xd[va], y[va], N_SITES, a.epochs, a.seed, a.device)
    test_acc, test_loss = evaluate(model, xd[te], y[te], torch.device(a.device))
    torch.save(model.state_dict(), out / "df_defended.pt")
    (out / "metrics.json").write_text(json.dumps({"test_accuracy": test_acc, "test_loss": test_loss, "defense": a.defense, "seed": a.seed,
                                                  "epochs": a.epochs, "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
                                                  "train_seconds": time.time() - t0}, indent=2))
    runlog.write_history(out / "train_history.json", hist, seed=a.seed, defense=a.defense, weights_sha256=runlog.sha256_file(out / "df_defended.pt"))
    print(f"TEST accuracy {test_acc:.4f}  (adaptive attacker, {a.defense})")


def stage_score_closed(a):
    _, xd, y, (_, _, te), _ = closed_defended(a)
    out, undef = Path(a.out_dir), Path(a.undef_dir)
    device = torch.device(a.device)
    sets = {}
    for name, path in (("adaptive", out / "df_defended.pt"), ("naive", undef / "df_awf100.pt")):
        lp = runlog.logp_scores(_load_model(path, N_SITES, device), xd[te], device)
        sets[name] = {"y": y[te], "logp": lp}
        print(f"seed {a.seed} {a.defense} {name} attacker: {len(te)} defended test traces, accuracy {(lp.argmax(1) == y[te]).mean():.4f}", flush=True)
    runlog.save_scores(out / "scores" / "closed.npz", sets, seed=a.seed, defense=a.defense,
                       adaptive_weights_sha256=runlog.sha256_file(out / "df_defended.pt"),
                       naive_weights_sha256=runlog.sha256_file(undef / "df_awf100.pt"))


# ------------------------------------------------------------------ open world (Standard model)
def open_sets(a):
    """Defended monitored validation and test traces and the defended unmonitored pool split. -> (sets dict, info dict)."""
    x, xd, y, (tr, va, te), _ = closed_defended(a)
    pool = load_unmonitored(a.open_npz, max_traces=a.max_unmonitored, seed=a.seed)
    i_tr, i_va, i_te = split_pool_for_standard(len(pool), a.seed)
    pd, _ = defenses.defend_pool(a.defense, pool, x, tr, a.seed)
    del pool, x
    sets = {"mon_train": (xd[tr], y[tr]), "mon_valid": (xd[va], y[va]), "mon_test": (xd[te], y[te]),
            "unm_train": (pd[i_tr], np.full(len(i_tr), UNM_CLASS, dtype=np.int64)),
            "unm_valid": (pd[i_va], np.full(len(i_va), UNM_CLASS, dtype=np.int64)),
            "unm_test": (pd[i_te], np.full(len(i_te), UNM_CLASS, dtype=np.int64))}
    return sets, {"i_va": i_va, "i_te": i_te, "n_pool": len(pd)}


def stage_train_standard(a):
    sets, info = open_sets(a)
    out = Path(a.out_dir) / "standard"
    out.mkdir(parents=True, exist_ok=True)
    xtr = np.concatenate([sets["mon_train"][0], sets["unm_train"][0]])
    ytr = np.concatenate([sets["mon_train"][1], sets["unm_train"][1]])
    xva = np.concatenate([sets["mon_valid"][0], sets["unm_valid"][0]])
    yva = np.concatenate([sets["mon_valid"][1], sets["unm_valid"][1]])
    t0 = time.time()
    model, hist, best_epoch, best = fit(xtr, ytr, xva, yva, N_SITES + 1, a.epochs, a.seed, a.device, keep_best=True, tag="standard ")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "df_standard.pt")
    runlog.write_history(out / "train_history.json", hist, seed=a.seed, defense=a.defense, best_epoch=best_epoch, best_valid_acc=best,
                         n_train_monitored=len(sets["mon_train"][0]), n_train_unmonitored=len(sets["unm_train"][0]),
                         max_unmonitored=a.max_unmonitored, n_pool=info["n_pool"], train_seconds=time.time() - t0,
                         weights_sha256=runlog.sha256_file(out / "df_standard.pt"))
    print(f"done: best epoch {best_epoch}, valid accuracy {best:.4f}")


def stage_score_standard(a):
    sets, info = open_sets(a)
    out, undef = Path(a.out_dir), Path(a.undef_dir)
    device = torch.device(a.device)
    hist = json.loads((out / "standard" / "train_history.json").read_text())
    for name, path in (("adaptive", out / "standard" / "df_standard.pt"), ("naive", undef / "standard" / "df_standard.pt")):
        model = _load_model(path, N_SITES + 1, device)
        res = {}
        for part in ("mon_valid", "mon_test", "unm_valid", "unm_test"):
            x, y = sets[part]
            res[part] = runlog.standard_scores(model, x, device, y=y)
            res[part]["y"] = y
            print(f"seed {a.seed} {a.defense} {name} standard model: {part} {len(y)} traces", flush=True)
        res["unm_valid"]["pool_index"], res["unm_test"]["pool_index"] = info["i_va"], info["i_te"]
        runlog.save_scores(out / "scores" / f"standard_{name}.npz", res, seed=a.seed, defense=a.defense, which=name,
                           weights_sha256=runlog.sha256_file(path), n_train_monitored=int(hist["n_train_monitored"]),
                           n_train_unmonitored=int(hist["n_train_unmonitored"]), n_pool=int(info["n_pool"]),
                           max_unmonitored=int(a.max_unmonitored))


RUN = {"defend": stage_defend, "train-closed": stage_train_closed, "score-closed": stage_score_closed,
       "train-standard": stage_train_standard, "score-standard": stage_score_standard}


def main(argv=None):
    ap = argparse.ArgumentParser(description="one stage of the defended experiment")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--defense", required=True, choices=defenses.NAMES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True, help="<root>/defended/<defense>/seed<s>")
    ap.add_argument("--undef-dir", required=True, help="<root>/seed<s> of the undefended run (read only)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--max-unmonitored", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    RUN[a.stage](a)


if __name__ == "__main__":
    main()
