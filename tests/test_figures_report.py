"""Offline regeneration from synthetic saved scores: all 14 figures exist, the docs fill with no placeholder left."""
import json

import pytest

from df_repro import figures, regen, report
import synth_scores


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return synth_scores.make_run_root(tmp_path_factory.mktemp("runs"), seeds=(0, 1, 2))


@pytest.fixture(scope="module")
def done(root):
    return regen.regenerate(root, (0, 1, 2), n_boot=20, n_perm=2, open_boot=20)


def test_fourteen_figures_in_both_formats(root, done):
    missing, failed, bad = done
    assert len(figures.FIGURES) == 14 and len(figures.expected_files("x")) == 28
    assert missing == [] and failed == [] and bad == []
    for p in figures.expected_files(root / "report" / "figures"):
        assert p.stat().st_size > 1000, p


def test_a_missing_figure_is_detected(root, done):
    victim = root / "report" / "figures" / "fig09_drift_standard.png"
    data = victim.read_bytes()
    victim.unlink()
    try:
        assert figures.missing_files(root / "report" / "figures") == [str(victim)]
    finally:
        victim.write_bytes(data)


def test_figure_with_missing_input_is_reported_not_hidden(root, tmp_path):
    summary = json.loads((root / "results" / "summary.json").read_text())
    leak = json.loads((root / "results" / "leakage.json").read_text())
    leak["open_world"] = None
    _, failed = figures.make_all(summary, json.loads((root / "results" / "persite.json").read_text()), leak, tmp_path)
    assert failed == ["fig14_leakage_open_world: input missing"]
    assert len(figures.missing_files(tmp_path)) == 2


def test_docs_fill_without_placeholders(root, done):
    out = root / "report"
    assert (out / "unfilled.txt").read_text() == ""
    for name in report.DOCS:
        text = (out / name).read_text()
        assert "{{" not in text and "nan" not in text.lower().replace("finance", ""), name
    html = (out / "full-report.html").read_text()
    assert "<h1>" in html and "fig03_roc.png" in html and "<table>" in html


def test_docs_templates_use_only_known_keys(root, done):
    # the repository templates must be fillable by the report step; a typo in a key shows up here
    docs = report.docs_dir()
    summary = json.loads((root / "results" / "summary.json").read_text())
    ps = json.loads((root / "results" / "persite.json").read_text())
    leak = json.loads((root / "results" / "leakage.json").read_text())
    vals = report.values(root, summary, ps, leak)
    for name in report.DOCS:
        _, missing = report.fill((docs / name).read_text(), vals)
        assert missing == [], (name, missing)


def test_docs_follow_the_writing_rules():
    docs = report.docs_dir()
    for name in report.DOCS + ("../README.md",):
        text = (docs / name).read_text()
        assert "—" not in text, f"em dash in {name}"                     # no em dashes
        assert "recall" not in text.lower(), f"'recall' in {name}"           # TPR, never recall


def test_regenerated_values_are_exact(root, done):
    summary = json.loads((root / "results" / "summary.json").read_text())
    op = summary["per_seed"]["0"]["openworld"]
    c = op["operating_point"]["counts"]
    assert op["valid"]["fpr"] <= 0.01
    assert c["right"] / c["n_monitored"] == pytest.approx(op["operating_point"]["strict_tpr"])
    assert c["false_alarms"] / c["n_unmonitored"] == pytest.approx(op["operating_point"]["fpr"])
