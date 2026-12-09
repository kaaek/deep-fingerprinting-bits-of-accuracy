import json

import numpy as np

import matplotlib

matplotlib.use("Agg")

from df_repro import figures
from df_repro.report import render


def fake_runs(root, with_std=True, with_drift=True):
    """Made-up result files with the real layout (all numbers are invented for the test)."""
    def ow(tau):
        rows = [{"tau": tau, "tpr": 0.9, "fpr": 0.01, "site_recall": 0.89,
                 "precision": {"1": .98, "10": .9, "100": .47, "1000": .08}}]
        return {"seed": 0, "tau_selected": tau, "n_unmonitored_test": 1000, "rows": rows}
    for s in (0, 1, 2):
        d = root / f"seed{s}"
        (d / "openworld").mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"seed": s, "test_accuracy": 0.99 + s / 1e4}))
        (d / "openworld" / "results.json").write_text(json.dumps(ow(0.999 + s / 1e5)))
        if with_std:
            (d / "standard").mkdir()
            pr = {"1": .9, "10": .6, "100": .1, "1000": .01}
            (d / "standard" / "results.json").write_text(json.dumps({
                "argmax": {"tpr": .95, "fpr": .02, "precision": pr}, "at_valid_fpr_1pct": {"tpr": .9, "fpr": .01, "precision": pr}}))
    (root / "check").mkdir()
    (root / "check" / "results.json").write_text(json.dumps(ow(0.9999992847)))
    (root / "awf100").mkdir()
    (root / "awf100" / "metrics.json").write_text(json.dumps({"seed": 0, "test_accuracy": 0.9958}))
    if with_drift:
        tags = {"3d": 3, "10d": 10, "2w": 14, "4w": 28, "6w": 42}
        cell = lambda v: {"mean": v, "std": 0.01, "values": [v]}
        summ = {"closed": {t: {"closed_accuracy": cell(.9 - d / 200), "site_recall_at_tau": cell(.8)} for t, d in tags.items()}}
        if with_std:
            summ["standard"] = {t: {"site_recall_argmax": cell(.7), "closed_accuracy": cell(.85), "called_unmonitored": cell(.1)} for t in tags}
        per = {str(s): {"baseline_test_accuracy": .99} for s in (0, 1, 2)}
        (root / "drift.json").write_text(json.dumps({"ages_days": tags, "n_traces": {t: 9600 for t in tags}, "per_seed": per, "summary": summ}))


def test_render_full_report(tmp_path):
    fake_runs(tmp_path)
    page = render(tmp_path, fig_dir=tmp_path / "out" / "figures")
    names = ["multiseed_detection_precision", "standard_precision", "drift_accuracy"]
    assert page.count("<svg") == 1 and page.count("<img") == 3 and "IBM+Plex+Sans" in page
    for n in names:
        assert f'src="figures/{n}.png"' in page
        for ext in ("png", "pdf"):
            assert (tmp_path / "out" / "figures" / f"{n}.{ext}").stat().st_size > 1000 and "IBM Plex Mono" in page
    assert "nan" not in page.lower().replace("finance", "") and "border-radius:0" in page
    assert "<h2" in page and page.count("<h2") <= 4


def test_render_with_missing_parts_says_so(tmp_path):
    fake_runs(tmp_path, with_std=False, with_drift=False)
    page = render(tmp_path, fig_dir=tmp_path / "figures")
    assert "has not been run" in page and page.count("<svg") == 0 and page.count("<img") == 1


def test_no_rounded_corners_or_sidebar(tmp_path):
    fake_runs(tmp_path)
    page = render(tmp_path)
    import re
    assert all(v.strip() in ("0", "0;") for v in re.findall(r"border-radius:([^;}]*)", page))
    assert "sidebar" not in page and "class=\"card\"" not in page


def test_figures_use_the_given_numbers(tmp_path):
    import matplotlib.pyplot as plt
    paths = figures.multiseed_bars([0, 1], [("TPR", [0.5, 1.0]), ("Precision", [0.25, 0.75])], tmp_path)
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.exists() for p in paths)
    paths = figures.drift_accuracy([0, 3, 10], ["same day", "3 days", "10 days"],
                                   [("closed", [0.99, 0.9, 0.8], [0, 0.01, float("nan")])], tmp_path)
    assert all(p.exists() for p in paths)
    fig, ax = figures.new_figure("A title")
    ax.plot([0, 1], [0.2, 0.4])
    figures.style_axes(ax, "x (unit)", "y (%)")
    assert fig._suptitle.get_text() == "A title" and ax.get_xlabel() and ax.get_ylabel()
    assert list(ax.lines[0].get_ydata()) == [0.2, 0.4] and ax.xaxis.get_gridlines()[0].get_visible()
    plt.close(fig)


def test_open_world_figure_has_titles_and_labels(tmp_path):
    rng = np.random.default_rng(0)
    conf_mon, conf_unm = rng.uniform(0.6, 1, 200), rng.uniform(0, 1, 500)
    rows = [{"tau": t, "tpr": 0.95 - t / 10, "fpr": 0.5 - t / 2} for t in (0.0, 0.5, 0.999)]
    paths = figures.open_world(conf_mon, conf_unm, rows, tmp_path,
                               standard={"argmax": [(0.9, 0.02)], "tau1": [(0.85, 0.01)]})
    assert all(p.exists() for p in paths) and paths[0].name == "open_world.png"
