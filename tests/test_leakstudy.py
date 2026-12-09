"""Leakage study on synthetic saved scores: layout, numbers, regen hook, report section. No GPU, no dataset."""
import json

import numpy as np
import pytest

import matplotlib

matplotlib.use("Agg")

from df_repro import leakage as lk, leakstudy, regen, runlog
from df_repro.report import render


def synth(y, sharp, K, rng):
    z = rng.normal(size=(len(y), K))
    z[np.arange(len(y)), y] += sharp
    return lk.log_softmax(z).astype(np.float32)


def fake_runs(root, seeds=(0, 1)):
    """runs/seedN/scores/leakage.npz with the real layout and the stored files that verify() compares with."""
    rng = np.random.default_rng(0)
    K, M_drift = 20, 18
    for s in seeds:
        d = root / f"seed{s}"
        (d / "openworld").mkdir(parents=True)
        y_c = np.repeat(np.arange(K), 40)
        y_d = np.repeat(np.arange(M_drift), 25)
        y_x = np.repeat(np.arange(8), 30)
        sets = {"closed": {"y": y_c, "threshold_logp": synth(y_c, 6, K, rng), "standard_logp": synth(y_c, 6, K + 1, rng)}}
        for a, sh in (("10d", 4), ("2w", 3), ("4w", 2.5), ("6w", 2)):
            sets[a] = {"y": y_d, "threshold_logp": synth(y_d, sh, K, rng), "standard_logp": synth(y_d, sh, K + 1, rng)}
        for n in ("superior", "inferior"):
            sets[f"drift90_{n}"] = {"y": y_x, "threshold_logp": synth(y_x, 0.0, K, rng)}
        runlog.save_scores(d / "scores" / "leakage.npz", sets, seed=s, argmax_differences={})
        (d / "metrics.json").write_text(json.dumps({"seed": s, "test_accuracy": float((sets["closed"]["threshold_logp"].argmax(1) == y_c).mean())}))
        rows = [{"tau": 0.99, "tpr": 0.9, "fpr": 0.01, "site_recall": 0.9, "precision": {"1": .98, "10": .9, "100": .47, "1000": .08}}]
        (d / "openworld" / "results.json").write_text(json.dumps({"tau_selected": 0.99, "n_unmonitored_test": 1000, "rows": rows}))
    return root


def test_analyze_layout_and_orders(tmp_path):
    fake_runs(tmp_path)
    res = leakstudy.analyze(tmp_path, [0, 1], n_boot=20, n_perm=2)
    assert "closed/threshold" in res["settings"] and "6w/standard" in res["settings"] and "drift90_superior/threshold" in res["settings"]
    assert "drift90_superior/standard" not in res["settings"]            # the Standard model is not run on Drift90
    for k, e in res["settings"].items():
        assert all(e["orders_hold_in_all_seeds"].values()), k
        assert 0 <= e["point"]["leakage_cm"]["mean"] <= e["log2M"] + 1e-9
        assert len(e["topk"]) == e["M"]
    assert res["settings"]["closed/threshold"]["M"] == 20 and res["settings"]["10d/threshold"]["M"] == 18
    assert res["settings"]["drift90_superior/threshold"]["M"] == 8
    leak = [res["settings"][f"{a}/threshold"]["point"]["leakage_cm"]["mean"] for a in ("closed", "10d", "6w")]
    assert leak[0] > leak[1] > leak[2]                                     # weaker scores leak less
    assert len(res["per_site"]["recall"]) == 20
    ow = res["open_world"]
    assert ow["precision"][0] > ow["precision"][-1]                        # precision falls with the ratio
    assert ow["leakage_cm"]["mean"] == res["settings"]["closed/threshold"]["point"]["leakage_cm"]["mean"]
    json.dumps(res)                                                         # JSON-ready


def test_verify_reports_a_wrong_stored_accuracy(tmp_path):
    fake_runs(tmp_path)
    res = leakstudy.analyze(tmp_path, [0, 1], n_boot=5, n_perm=1)
    assert leakstudy.verify(res, tmp_path) == []
    m = json.loads((tmp_path / "seed0" / "metrics.json").read_text())
    m["test_accuracy"] += 0.01
    (tmp_path / "seed0" / "metrics.json").write_text(json.dumps(m))
    assert any("closed accuracy" in b for b in leakstudy.verify(res, tmp_path))


def test_markdown_and_report_use_the_json_numbers(tmp_path):
    fake_runs(tmp_path)
    res = leakstudy.analyze(tmp_path, [0, 1], n_boot=10, n_perm=2)
    md = leakstudy.markdown(res)
    cl = res["settings"]["closed/threshold"]["point"]["leakage_cm"]
    assert f"{cl['mean']:.2f} ± {cl['std']:.2f}" in md and "—" not in md
    (tmp_path / "leakage.json").write_text(json.dumps(res))
    page = render(tmp_path, seeds=(0, 1), fig_dir=tmp_path / "out" / "figures")
    assert "How many bits does the trace leak?" in page and "leak_bits_by_setting.png" in page
    for n in ("leak_bits_by_setting", "leak_guessing_curve", "leak_vs_age", "leak_per_site", "leak_base_rate"):
        for ext in ("png", "pdf"):
            assert (tmp_path / "out" / "figures" / f"{n}.{ext}").stat().st_size > 1000


def test_report_without_leakage_says_so(tmp_path):
    assert "leakage metrics have not been computed" in render(tmp_path, fig_dir=tmp_path / "figures")


def test_regen_rebuilds_leakage_from_saved_scores_and_flags_a_change(tmp_path):
    runs = fake_runs(tmp_path / "runs")
    out = tmp_path / "out"
    mm = regen.regen_all(runs, [0, 1], out, plot=False)
    assert (out / "leakage.json").exists() and not [m for m in mm if m.startswith("leakage")]
    (runs / "leakage.json").write_text((out / "leakage.json").read_text())
    assert not [m for m in regen.regen_all(runs, [0, 1], tmp_path / "out2", plot=False) if m.startswith("leakage")]
    stored = json.loads((runs / "leakage.json").read_text())
    stored["settings"]["closed/threshold"]["point"]["leakage_cm"]["mean"] += 1e-9
    (runs / "leakage.json").write_text(json.dumps(stored))
    assert any(m.startswith("leakage") for m in regen.regen_all(runs, [0, 1], tmp_path / "out3", plot=False))
