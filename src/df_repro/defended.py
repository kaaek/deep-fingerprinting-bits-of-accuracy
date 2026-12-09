"""The defended experiment, resumable, as an add-on to a finished (or running) undefended run. Separate entry point: the
undefended pipeline (`pipeline.py`), its stages, its command and its completion check are not touched.

    uv run python -m df_repro.defended --root runs/v2                       # closed world, both defenses, seeds 0 1 2
    uv run python -m df_repro.defended --root runs/v2 --open-world         # also the Standard model (open world)
    uv run python -m df_repro.defended --root runs/v2 --defenses walkietalkie --seeds 0   # a part of it

`--root` is the root of the undefended run. It is only read: `<root>/seed<s>/df_awf100.pt` (the naive attacker), and with
--open-world also `<root>/seed<s>/standard/df_standard.pt` and `scores/*.npz` (the undefended reference). The settings of
`<root>/run_config.json` (data files, epochs, unmonitored pool size) are taken over, so the defended numbers are comparable.
Everything new goes under `<root>/defended/`:
    defended/run_config.json
    defended/<defense>/seed<s>/        defense_stats.json, df_defended.pt, metrics.json, train_history.json, scores/closed.npz,
                                       standard/ (open world), scores/standard_adaptive.npz, standard_naive.npz
    defended/results/defended.json     all numbers (offline, from the scores)
    defended/report/                   figures (PNG and PDF), defenses.md, defenses.html
    defended/pipeline.log, logs/<stage>.log
Stages, one process at a time, in this order, for each defense and each seed:
    defend-<d>-<s>, train-closed-<d>-<s>, score-closed-<d>-<s>, and with --open-world train-standard-<d>-<s>, score-standard-<d>-<s>,
then one `report` stage. A stage whose last output file exists is skipped, so the same command resumes after an interruption.
Exit code: 0 when every stage is done and the defended figures and report exist; 1 a stage failed, 2 bad input or settings, 3 an output
file is missing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ
from .defenses import NAMES
from .pipeline import Fail, Log, SEEDS, run_stage

CONFIG_KEYS = ("epochs", "max_unmonitored", "npz", "open_npz", "open_world", "defenses")


def undefended_config(root):
    p = Path(root) / "run_config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def stage_list(root, a):
    """[(name, command, done file)] in run order."""
    root = Path(root)
    py = [sys.executable, "-m"]
    out = []
    for d in a.defenses:
        for s in a.seeds:
            here, undef = root / "defended" / d / f"seed{s}", root / f"seed{s}"
            common = ["--defense", d, "--seed", str(s), "--out-dir", str(here), "--undef-dir", str(undef), "--npz", a.npz,
                      "--open-npz", a.open_npz, "--max-unmonitored", str(a.max_unmonitored), "--epochs", str(a.epochs), "--device", a.device]
            cmd = lambda stage: py + ["df_repro.defstage", stage, *common]
            out += [(f"defend-{d}-{s}", cmd("defend"), here / "defense_stats.json"),
                    (f"train-closed-{d}-{s}", cmd("train-closed"), here / "train_history.json"),
                    (f"score-closed-{d}-{s}", cmd("score-closed"), here / "scores" / "closed.json")]
            if a.open_world:
                out += [(f"train-standard-{d}-{s}", cmd("train-standard"), here / "standard" / "train_history.json"),
                        (f"score-standard-{d}-{s}", cmd("score-standard"), here / "scores" / "standard_naive.json")]
    rep = py + ["df_repro.defreport", "--root", str(root), "--defenses", *a.defenses, "--seeds", *map(str, a.seeds)] + (["--open-world"] if a.open_world else [])
    out.append(("report", rep, root / "defended" / "report" / "defenses.html"))
    return out


def preflight(root, a):
    """Check the undefended files that are read, before the first hour is spent. Raises Fail(code 2)."""
    need = [a.npz] + [str(Path(root) / f"seed{s}" / "df_awf100.pt") for s in a.seeds]
    if a.open_world:
        need += [a.open_npz] + [str(Path(root) / f"seed{s}" / "standard" / "df_standard.pt") for s in a.seeds]
    missing = [p for p in need if not Path(p).exists()]
    if missing:
        raise Fail("input files are missing (is --root the undefended run, and is it trained?):\n  " + "\n  ".join(missing), 2)
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise Fail("--device cuda was asked for but torch sees no GPU", 2)


def check_config(root, a):
    """Write defended/run_config.json on the first start; on a restart refuse if a result-changing setting differs."""
    p = Path(root) / "defended" / "run_config.json"
    now = {k: (list(getattr(a, k)) if k == "defenses" else getattr(a, k)) for k in CONFIG_KEYS}
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k: (old.get(k), now[k]) for k in ("epochs", "max_unmonitored", "npz", "open_npz") if old.get(k) != now[k]}
        if diff:
            raise Fail(f"{p} was written with other settings (old, new): {diff}. Use another root, or delete {p.parent} to start over.", 2)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**now, "seeds": list(a.seeds), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))


def run(a):
    root = Path(a.root)
    log = Log(root / "defended" / "pipeline.log")
    log(f"defended start: root {root}, defenses {a.defenses}, seeds {a.seeds}, epochs {a.epochs}, open world {a.open_world}, device {a.device}")
    preflight(root, a)
    check_config(root, a)
    only = set(a.only or [])
    for name, cmd, done in stage_list(root, a):
        if only and not any(name.startswith(o) for o in only):
            continue
        if done.exists() and name not in (a.force or []):
            log(f"skip {name}: {done} exists")
            continue
        log(f"start {name}")
        secs = run_stage(name, cmd, log, root / "defended")
        if not done.exists():
            raise Fail(f"stage {name} ended without writing {done}", 1)
        log(f"done  {name} in {secs / 60:.1f} min")
    return finish(root, a, log)


def finish(root, a, log=print):
    """Final gate: results, report and the defended figures must exist, with no unfilled placeholder."""
    from . import defense_figures
    root = Path(root)
    rep = root / "defended" / "report"
    need = [root / "defended" / "results" / "defended.json", rep / "defenses.md", rep / "defenses.html"]
    missing = [str(p) for p in need if not p.exists()] + defense_figures.missing_files(rep / "figures", a.open_world)
    unfilled = rep / "unfilled.txt"
    if unfilled.exists() and unfilled.read_text().strip():
        missing.append(f"{unfilled} lists doc placeholders with no value")
    if missing:
        raise Fail("MISSING OUTPUT FILES (the defended run is not complete):\n  " + "\n  ".join(missing), 3)
    log(f"DEFENDED RUN COMPLETE: results and report under {root / 'defended'}")
    return 0


def parse(argv=None):
    ap = argparse.ArgumentParser(description="run the defended experiment (Walkie-Talkie, WTF-PAD approximation), resumable")
    ap.add_argument("--root", default="runs/v2", help="root of the undefended run (read only); output goes to <root>/defended/")
    ap.add_argument("--defenses", nargs="+", choices=NAMES, default=list(NAMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--open-world", action="store_true", help="also train and score the Standard model on defended traces")
    ap.add_argument("--epochs", type=int, default=None, help="default: the undefended run's value")
    ap.add_argument("--max-unmonitored", type=int, default=None, help="default: the undefended run's value")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--open-npz", default=None)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--only", nargs="+", help="run only the stages whose name starts with one of these (e.g. defend train-closed)")
    ap.add_argument("--force", nargs="+", help="run these stages again even if their output exists")
    a = ap.parse_args(argv)
    cfg = undefended_config(a.root)
    a.epochs = a.epochs if a.epochs is not None else cfg.get("epochs", 30)
    a.max_unmonitored = a.max_unmonitored if a.max_unmonitored is not None else cfg.get("max_unmonitored", 0)
    a.npz = a.npz or cfg.get("npz", DEFAULT_NPZ)
    a.open_npz = a.open_npz or cfg.get("open_npz", DEFAULT_OPEN_NPZ)
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    return a


def main(argv=None):
    a = parse(argv)
    try:
        code = run(a)
    except Fail as e:
        msg = f"DEFENDED RUN STOPPED: {e}"
        print(msg, file=sys.stderr)
        try:
            Log(Path(a.root) / "defended" / "pipeline.log")(msg.replace("\n", " | "))
        except OSError:
            pass
        code = e.code
    except KeyboardInterrupt:
        print("DEFENDED RUN INTERRUPTED: run the same command again to resume", file=sys.stderr)
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
