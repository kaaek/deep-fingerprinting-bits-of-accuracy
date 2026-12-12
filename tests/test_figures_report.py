"""Offline regeneration from synthetic saved scores: all 16 figures exist, the docs fill with no placeholder left."""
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
    assert len(figures.FIGURES) == 16 and len(figures.expected_files("x")) == 32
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
    leak["open_world"] = leak["open_curve"] = None
    _, failed = figures.make_all(summary, json.loads((root / "results" / "persite.json").read_text()), leak, tmp_path)
    assert failed == ["fig14_leakage_open_world: input missing", "fig16_leakage_vs_base_rate: input missing"]
    assert len(figures.missing_files(tmp_path)) == 4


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


# ---------------------------------------------------------------- every figure carries a title, labels and legend titles
def _good_figure():
    fig, ax = figures.new_figure("Closed world: accuracy against the age of the test traces")
    ax.plot([0, 1], [0.5, 0.6], label="Model")
    figures.style_axes(ax, "Age of the test traces (days)", "Accuracy (%)")
    ax.legend(title="Series")
    return fig


def test_check_figure_accepts_a_complete_figure():
    figures.check_figure(_good_figure())


@pytest.mark.parametrize("breakage, expected", [
    (lambda f, a: f.suptitle(""), "no figure title"),
    (lambda f, a: a.set_xlabel(""), "no x label"),
    (lambda f, a: a.set_ylabel(""), "no y label"),
    (lambda f, a: a.legend(title=None), "legend without a title"),
    (lambda f, a: a.set_ylabel("TPR (%)"), "short form 'TPR'"),
    (lambda f, a: a.set_xlabel("1 - tau"), "short form 'tau'"),
])
def test_check_figure_rejects_a_missing_title_label_or_short_form(breakage, expected):
    fig = _good_figure()
    breakage(fig, fig.axes[0])
    with pytest.raises(ValueError, match=expected):
        figures.check_figure(fig)


def test_short_form_is_allowed_in_parentheses_after_the_full_name():
    fig = _good_figure()
    fig.axes[0].set_ylabel("True positive rate (TPR) (%)")
    figures.check_figure(fig)


def test_every_panel_needs_its_own_title():
    fig, axs = figures.new_figure("Two panels", ncols=2)
    for a in axs:
        figures.style_axes(a, "Age (days)", "Accuracy (%)")
    with pytest.raises(ValueError, match="no panel title"):
        figures.check_figure(fig)
    for i, a in enumerate(axs):
        a.set_title(f"Panel {i}")
    figures.check_figure(fig)


def test_save_refuses_a_figure_without_a_title(tmp_path):
    fig = _good_figure()
    fig.suptitle("")
    with pytest.raises(ValueError, match="no figure title"):
        figures.save(fig, tmp_path, "bad")
    assert list(tmp_path.iterdir()) == []


def test_every_regenerated_figure_passes_the_check(root, done):
    # make_all saves through `save`, which runs check_figure: none may be reported as failed, and each has its two files
    summary = json.loads((root / "results" / "summary.json").read_text())
    ps = json.loads((root / "results" / "persite.json").read_text())
    leak = json.loads((root / "results" / "leakage.json").read_text())
    made, failed = figures.make_all(summary, ps, leak, root / "report" / "figures_check")
    assert failed == [] and sorted(made) == sorted(figures.FIGURES)
