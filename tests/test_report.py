"""Tests for HTML report rendering."""

from __future__ import annotations

from nightwatch.metrics import compute_metrics
from nightwatch.plots import build_plots
from nightwatch.report import render
from tests.conftest_helpers import make_full_result


def test_render_produces_self_contained_html() -> None:
    result = make_full_result(n=256 * 60)
    metrics = compute_metrics(result)
    plots = build_plots(result)

    html = render(metrics, plots)

    assert "<!DOCTYPE html>" in html
    assert "/tmp/recording" in html
    assert "Total sleep time (TST)" in html
    assert "data:image/png;base64," in html
    assert "Sleep" in html
    assert "Raw" in html


def test_render_recording_only() -> None:
    from nightwatch.config import AnalysisConfig
    from nightwatch.pipeline import AnalysisResult
    from tests.conftest_helpers import make_recording

    recording = make_recording(n=256)
    result = AnalysisResult(
        config=AnalysisConfig(recording_path="/tmp/rec.edf", format="edf"),
        recording=recording,
        raw_channel_names=("EEG_L", "EEG_R"),
        views={},
    )
    html = render(compute_metrics(result), {})
    assert "Recording" in html or "recording" in html.lower()


def test_render_eye_movement_without_edge_minutes() -> None:
    """Full/range eye-movement windows omit edge_minutes; report must still render."""
    from nightwatch.config import ViewSpec, WindowSpec
    from nightwatch.pipeline import EdgeEyeMovementResult

    result = make_full_result(n=256 * 30)
    view = result.views["eye_movement"]
    view.view = ViewSpec(
        id="eye_movement",
        label="Eye movements",
        kind="eye_movement",
        channels=["EEG_L", "EEG_R"],
        window=WindowSpec(mode="full"),
        eye_pattern=r"^(?!.*([LR])\1)[LR]{3,}$",
    )
    view.eye_movements = [
        EdgeEyeMovementResult(
            window=result.recording,
            sequences=[],
            primitives=[],
            edge="full",
        )
    ]
    metrics = compute_metrics(result)
    assert metrics["eye_movement"]["edge_minutes"] is None
    assert metrics["eye_movement"]["label_table"] is True
    html = render(metrics, {})
    assert "Eye movements" in html
    assert "No matching eye-movement sequences" in html
    assert "Sequence pattern:" not in html
