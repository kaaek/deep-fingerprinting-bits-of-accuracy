"""The pipeline end to end on SYNTHETIC data (tiny, CPU, 1 epoch): stages, resume, logs, final gate. No real data, no GPU."""
import json

import numpy as np
import pytest

from df_repro import figures, pipeline
from df_repro.drift import DRIFT_AGES, FILE
from df_repro.synthetic import make_synthetic, make_synthetic_drift90, make_synthetic_time, make_synthetic_unmonitored


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make_synthetic(d / "m.npz", n_classes=100, per_class=10)
    make_synthetic_unmonitored(d / "u.npz", n=400)
    names = [f"synthetic-site-{c:03d}" for c in range(100)]
    for t in DRIFT_AGES:
        make_synthetic_time(d / FILE.format(tag=t), names)
    make_synthetic_drift90(d / "Drift90.npz", names)
    return d


def args(data, root, *extra):
    return pipeline.parse(["--root", str(root), "--seeds", "0", "--epochs", "1", "--max-unmonitored", "400", "--device", "cpu",
                           "--npz", str(data / "m.npz"), "--open-npz", str(data / "u.npz"), "--time-dir", str(data),
                           "--drift90", str(data / "Drift90.npz"), *extra])


def test_smoke_run_resume_and_gate(data, tmp_path):
    root = tmp_path / "v2"
    a = args(data, root)
    # the regen stage of the smoke run uses fewer bootstrap draws through the same code path as the real one: only the
    # data sizes are tiny, no stage is skipped or faked
    assert pipeline.run(a) == 0
    log = (root / "pipeline.log").read_text()
    for stage in ("train-closed-0", "train-standard-0", "score-closed-0", "score-standard-0", "report"):
        assert f"done  {stage}" in log
    assert not figures.missing_files(root / "report" / "figures")
    assert (root / "results" / "summary.json").exists() and (root / "run_config.json").exists()
    s = json.loads((root / "results" / "summary.json").read_text())
    assert 0 <= s["per_seed"]["0"]["openworld"]["operating_point"]["fpr"] <= 1
    # resume: every stage is skipped, nothing is rewritten
    stamp = (root / "seed0" / "scores" / "standard.npz").stat().st_mtime_ns
    assert pipeline.run(args(data, root)) == 0
    assert "skip train-closed-0" in (root / "pipeline.log").read_text()
    assert (root / "seed0" / "scores" / "standard.npz").stat().st_mtime_ns == stamp
    # an interrupted run: remove a late output, the earlier stages are skipped and the later ones are redone
    (root / "seed0" / "scores" / "standard.json").unlink()
    (root / "report" / "full-report.html").unlink()
    assert pipeline.run(args(data, root)) == 0
    assert (root / "report" / "full-report.html").exists()
    # the final gate: a missing figure file is a non-zero exit with a clear message
    (root / "report" / "figures" / "fig07_tau_tuning.pdf").unlink()
    with pytest.raises(pipeline.Fail) as e:
        pipeline.finish(root, lambda m: None, [0])
    assert e.value.code == 3 and "fig07_tau_tuning.pdf" in str(e.value)
    # other settings on the same root are refused
    with pytest.raises(pipeline.Fail) as e2:
        pipeline.run(args(data, root, "--epochs", "2"))
    assert e2.value.code == 2


def test_preflight_names_missing_files(tmp_path):
    a = pipeline.parse(["--root", str(tmp_path / "r"), "--device", "cpu", "--npz", str(tmp_path / "none.npz"), "--open-npz",
                        str(tmp_path / "none2.npz"), "--time-dir", str(tmp_path), "--drift90", str(tmp_path / "d.npz")])
    with pytest.raises(pipeline.Fail) as e:
        pipeline.preflight(a, [0, 1, 2])
    assert e.value.code == 2 and "none.npz" in str(e.value)
