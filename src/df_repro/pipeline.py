"""The whole experiment from raw data to the report, in one resumable command.

    uv run python -m df_repro.pipeline                       # runs/v2, seeds 0 1 2, 30 epochs, whole unmonitored pool
    uv run python -m df_repro.pipeline --root runs/v2        # the same; run it again after an interruption to resume

Stages, in this order, one after the other (one process at a time, so the single 4 GB GPU is never shared):
    for each seed s in 0, 1, 2:
        train-closed-s    closed-world DF, 100 outputs        -> <root>/seed<s>/df_awf100.pt, metrics.json, train_history.json
        train-standard-s  Standard model, 101 outputs         -> <root>/seed<s>/standard/df_standard.pt, train_history.json
        score-closed-s    closed-world model on the closed test split, the 4 drift ages and the 2 Drift90 sets
                                                              -> <root>/seed<s>/scores/closed.npz (+ .json)
        score-standard-s  Standard model on the validation and test traces and the 4 drift ages
                                                              -> <root>/seed<s>/scores/standard.npz (+ .json)
    report            offline, from the scores only: results (summary, per-site, leakage), the 15 figures, the report pages
                                                              -> <root>/results/*.json, <root>/report/
Resuming: a stage whose last output file exists is skipped (that file is always written last). A stage that was cut off
is run again from its start, so a training run that dies at epoch 20 restarts at epoch 1. The pipeline refuses to resume
into a root that was started with other settings (epochs, unmonitored pool size, data files).
Logs: <root>/pipeline.log (stage starts, ends, durations, epoch lines, errors) and <root>/logs/<stage>.log (full output).
Exit code: 0 only if every stage is done and all 30 figure files (15 figures, PNG and PDF) exist. Otherwise non-zero with
the reason on stderr: 1 a stage failed, 2 bad input or settings, 3 a figure or result file is missing.
Never run it on a root that holds the old runs: use a new folder (runs/ is not tracked by git).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import figures
from .data import DEFAULT_NPZ, DEFAULT_OPEN_NPZ
from .drift import DRIFT_AGES, FILE
from .crossdata import DEFAULT_FILE

SEEDS = (0, 1, 2)
CONFIG_KEYS = ("epochs", "max_unmonitored", "npz", "open_npz", "time_dir", "drift90")


class Fail(Exception):
    def __init__(self, msg, code=1):
        super().__init__(msg)
        self.code = code


class Log:
    """Timestamped lines to <root>/pipeline.log and to the terminal."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(self.path, "a") as fh:
            fh.write(line + "\n")


def stage_list(root, seeds, a):
    """[(name, command list, done-file path)] in run order. The done file is the last file the stage writes."""
    root = Path(root)
    py = [sys.executable, "-m"]
    out = []
    for s in seeds:
        d = root / f"seed{s}"
        train = py + ["df_repro.train", "--npz", a.npz, "--out-dir", str(d), "--epochs", str(a.epochs), "--seed", str(s), "--device", a.device]
        std = py + ["df_repro.standard", "--npz", a.npz, "--open-npz", a.open_npz, "--out-dir", str(d / "standard"), "--epochs", str(a.epochs),
                    "--seed", str(s), "--max-unmonitored", str(a.max_unmonitored), "--device", a.device]
        common = ["--run-dir", str(d), "--seed", str(s), "--npz", a.npz, "--open-npz", a.open_npz, "--time-dir", a.time_dir,
                  "--drift90", a.drift90, "--max-unmonitored", str(a.max_unmonitored), "--device", a.device]
        out += [(f"train-closed-{s}", train, d / "train_history.json"),
                (f"train-standard-{s}", std, d / "standard" / "train_history.json"),
                (f"score-closed-{s}", py + ["df_repro.score", *common, "--which", "closed"], d / "scores" / "closed.json"),
                (f"score-standard-{s}", py + ["df_repro.score", *common, "--which", "standard"], d / "scores" / "standard.json")]
    report = py + ["df_repro.regen", "--root", str(root), "--seeds", *map(str, seeds), "--npz", a.npz]
    out.append(("report", report, root / "report" / "full-report.html"))
    return out


def preflight(a, seeds):
    """Check the input files and the settings before the first hour is spent. Raises Fail(code 2)."""
    need = [a.npz, a.open_npz, a.drift90] + [str(Path(a.time_dir) / FILE.format(tag=t)) for t in DRIFT_AGES]
    missing = [p for p in need if not Path(p).exists()]
    if missing:
        raise Fail("input files are missing:\n  " + "\n  ".join(missing), 2)
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise Fail("--device cuda was asked for but torch sees no GPU", 2)


def check_config(root, a):
    """Write <root>/run_config.json on the first start. On a restart, refuse if a result-changing setting differs."""
    p = Path(root) / "run_config.json"
    now = {k: getattr(a, k) for k in CONFIG_KEYS}
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k: (old.get(k), now[k]) for k in CONFIG_KEYS if old.get(k) != now[k]}
        if diff:
            raise Fail(f"{p} was written with other settings (old, new): {diff}. Use a new --root, or delete the folder to start over.", 2)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**now, "seeds": list(a.seeds), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))


def run_stage(name, cmd, log, root):
    """Run one stage as a child process, stream its output to <root>/logs/<name>.log, copy progress lines to the main log."""
    logfile = Path(root) / "logs" / f"{name}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logfile, "a") as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                if line.startswith(("epoch", "done", "TEST", "train ", "seed ", "all ")):
                    log(f"  [{name}] {line.rstrip()}")
            code = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if code != 0:
        raise Fail(f"stage {name} failed with exit code {code}; see {logfile}", 1)
    return time.time() - t0


def run(a):
    seeds = list(a.seeds)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    log = Log(root / "pipeline.log")
    log(f"pipeline start: root {root}, seeds {seeds}, epochs {a.epochs}, max_unmonitored {a.max_unmonitored}, device {a.device}")
    preflight(a, seeds)
    check_config(root, a)
    stages = stage_list(root, seeds, a)
    only = set(a.only or [])
    for name, cmd, done in stages:
        if only and not any(name.startswith(o) for o in only):
            continue
        if done.exists() and name not in (a.force or []):
            log(f"skip {name}: {done} exists")
            continue
        log(f"start {name}")
        secs = run_stage(name, cmd, log, root)
        if not done.exists():
            raise Fail(f"stage {name} ended without writing {done}", 1)
        log(f"done  {name} in {secs / 60:.1f} min")
    return finish(root, log, seeds)


def finish(root, log, seeds):
    """Final gate: every result file and all figure files must exist, else exit 3 with the list."""
    root = Path(root)
    need = [root / "results" / n for n in ("summary.json", "persite.json", "leakage.json")]
    need += [root / "report" / n for n in ("full-report.md", "full-report.html")]
    need += [root / f"seed{s}" / "scores" / f for s in seeds for f in ("closed.npz", "standard.npz")]
    missing = [str(p) for p in need if not p.exists()] + figures.missing_files(root / "report" / "figures")
    unfilled = root / "report" / "unfilled.txt"
    if unfilled.exists() and unfilled.read_text().strip():
        missing.append(f"{unfilled} lists doc placeholders with no value (regenerate offline with: python -m df_repro.report --root {root})")
    if missing:
        raise Fail("MISSING OUTPUT FILES (the run is not complete):\n  " + "\n  ".join(missing), 3)
    log(f"PIPELINE COMPLETE: {len(figures.FIGURES)} figures (PNG and PDF), results and report under {root}")
    return 0


def parse(argv=None):
    ap = argparse.ArgumentParser(description="run the whole experiment, resumable")
    ap.add_argument("--root", default="runs/v2", help="new run root (inside the gitignored runs/ folder)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-unmonitored", type=int, default=0, help="0 = the whole unmonitored pool (the real run)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--open-npz", default=DEFAULT_OPEN_NPZ)
    ap.add_argument("--time-dir", default="data/awf")
    ap.add_argument("--drift90", default=DEFAULT_FILE)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--only", nargs="+", help="run only the stages whose name starts with one of these (e.g. score report)")
    ap.add_argument("--force", nargs="+", help="run these stages again even if their output exists (e.g. report)")
    a = ap.parse_args(argv)
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    return a


def main(argv=None):
    a = parse(argv)
    try:
        code = run(a)
    except Fail as e:
        msg = f"PIPELINE STOPPED: {e}"
        print(msg, file=sys.stderr)
        try:
            Log(Path(a.root) / "pipeline.log")(msg.replace("\n", " | "))
        except OSError:
            pass
        code = e.code
    except KeyboardInterrupt:
        print("PIPELINE INTERRUPTED: run the same command again to resume", file=sys.stderr)
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
