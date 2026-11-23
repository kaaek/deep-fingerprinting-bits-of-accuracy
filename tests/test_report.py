import json

import numpy as np

from df_repro.report import grouped_bars, line_chart, render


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
    page = render(tmp_path)
    assert page.count("<svg") == 4 and "IBM+Plex+Sans" in page and "IBM Plex Mono" in page
    assert "nan" not in page.lower().replace("finance", "") and "border-radius:0" in page
    assert "<h2" in page and page.count("<h2") <= 4


def test_render_with_missing_parts_says_so(tmp_path):
    fake_runs(tmp_path, with_std=False, with_drift=False)
    page = render(tmp_path)
    assert "has not been run" in page and page.count("<svg") == 1


def test_no_rounded_corners_or_sidebar(tmp_path):
    fake_runs(tmp_path)
    page = render(tmp_path)
    import re
    assert all(v.strip() in ("0", "0;") for v in re.findall(r"border-radius:([^;}]*)", page))
    assert "sidebar" not in page and "class=\"card\"" not in page


def test_charts_place_values_inside_axes():
    svg = grouped_bars(["a", "b"], [("x", "#000", [0.5, 1.0])], "y", "x")
    assert "height=\"" in svg and "50.0%" in svg
    svg = line_chart(["a", "b"], [("s", "#000", [0.2, None], False, None, None)], "y", "x")
    assert svg.count("<rect") >= 2
