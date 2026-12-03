"""Tests for matplotlib plot builders."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

from somnio.data import Event

from nightwatch.config import AnalysisConfig, ViewSpec, WindowSpec
from nightwatch.pipeline import AnalysisResult, EdgeEyeMovementResult, ViewResult
from nightwatch.plots import (
    build_plotly_plots,
    build_plots,
    parse_plotly_box_x_range,
    plot_hypnodensity,
    plot_hypnogram,
    plot_raw_traces,
    plot_spectrogram,
    plotly_eye_movement_detail,
    plotly_raw_traces,
)
from tests.conftest_helpers import make_full_result, make_recording


def plt_close(fig: Figure) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_plot_hypnodensity_returns_figure() -> None:
    result = make_full_result()
    fig = plot_hypnodensity(result.hypnodensity, usability_scores=result.usability_scores)
    assert isinstance(fig, Figure)
    assert fig.axes
    plt_close(fig)


def test_plot_hypnogram_returns_figure() -> None:
    result = make_full_result()
    fig = plot_hypnogram(result.hypnogram)
    assert isinstance(fig, Figure)
    assert fig.axes[0].get_title() == "Hypnogram"
    ytick_labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert "W" in ytick_labels
    assert "N2" in ytick_labels
    assert fig.axes[0].get_ylim()[0] > fig.axes[0].get_ylim()[1]
    plt_close(fig)


def test_plot_raw_traces_returns_figure() -> None:
    result = make_full_result()
    fig = plot_raw_traces(result.recording, ["EEG_L", "EEG_R"])
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    plt_close(fig)


def test_plot_spectrogram_returns_figure() -> None:
    result = make_full_result(n=256 * 60)
    fig = plot_spectrogram(result.recording, "EEG_L")
    assert isinstance(fig, Figure)
    assert "Spectrogram" in fig.axes[0].get_title()
    plt_close(fig)


def test_build_plots_returns_named_figures() -> None:
    plots = build_plots(make_full_result(n=256 * 60))
    assert "raw" in plots
    assert "spectrogram_EEG_L" in plots or "spectrogram_EEG_L" in {
        k for k in plots if k.startswith("spectrogram")
    }
    assert "artifacts" in plots
    assert "sleep" in plots
    assert "eye_movement" in plots
    assert len(plots["eye_movement"].axes) == 2
    for fig in plots.values():
        assert isinstance(fig, Figure)
        plt_close(fig)


def test_build_plots_raw_without_spectrogram() -> None:
    recording = make_recording(n=256 * 60, channel_names=("EEG_L", "EEG_R"))
    config = AnalysisConfig(
        recording_path="/tmp/rec.edf",
        format="edf",
        views=[ViewSpec(id="raw", label="Raw", kind="raw", channels=["EEG_L"])],
    )
    result = AnalysisResult(
        config=config,
        recording=recording,
        raw_channel_names=("EEG_L", "EEG_R"),
        views={
            "raw": ViewResult(
                view=config.views[0],
                recording_slice=recording.select_channels(["EEG_L"]),
            )
        },
    )
    plots = build_plots(result)
    assert set(plots) == {"raw"}
    for fig in plots.values():
        plt_close(fig)


def test_build_plots_windowed_raw_uses_slice_xlim() -> None:
    recording = make_recording(n=256 * 600, channel_names=("EEG_L", "EEG_R"))  # 10 min
    # Middle minute of the recording.
    start = 256 * 60
    end = 256 * 120
    slice_ts = recording[start:end].select_channels(["EEG_L"])
    view = ViewSpec(
        id="raw",
        label="Raw",
        kind="raw",
        channels=["EEG_L"],
        window=WindowSpec(mode="range", start_s=60.0, end_s=120.0),
    )
    result = AnalysisResult(
        config=AnalysisConfig(recording_path="/tmp/rec.edf", format="edf", views=[view]),
        recording=recording,
        raw_channel_names=("EEG_L", "EEG_R"),
        views={"raw": ViewResult(view=view, recording_slice=slice_ts)},
    )
    fig = build_plots(result)["raw"]
    xlim = fig.axes[0].get_xlim()
    assert xlim[0] == pytest.approx(0.0, abs=1e-6)
    assert xlim[1] == pytest.approx(60.0 / 3600.0, rel=1e-3)
    plt_close(fig)


def test_build_plotly_plots_returns_figures() -> None:
    plots = build_plotly_plots(make_full_result(n=256 * 60))
    assert "raw" in plots
    assert any(key.startswith("spectrogram") for key in plots)
    assert "artifacts" in plots
    assert "sleep" in plots
    assert "eye_movement" in plots
    for fig in plots.values():
        assert fig.to_plotly_json()["data"] is not None


def test_eye_movement_plot_includes_zoom_panels_for_matches() -> None:
    result = make_full_result(n=256 * 60)
    window = result.recording[:512]
    result.views["eye_movement"].eye_movements = [
        EdgeEyeMovementResult(
            window=window,
            sequences=[
                Event(
                    onset=int(window.timestamps[100]),
                    duration=300_000_000,
                    type="eye_movement",
                    label="LRL",
                ),
                Event(
                    onset=int(window.timestamps[300]),
                    duration=400_000_000,
                    type="eye_movement",
                    label="RLR",
                ),
            ],
            primitives=[],
            edge="start",
        ),
        EdgeEyeMovementResult(window=window, sequences=[], primitives=[], edge="end"),
    ]

    fig = build_plots(result)["eye_movement"]
    visible = [ax for ax in fig.axes if ax.get_visible()]
    titles = [ax.get_title() for ax in visible]
    assert any(t.startswith("Start of recording") for t in titles)
    assert any(t.startswith("End of recording") for t in titles)
    assert any("LRL" in t for t in titles)
    assert any("RLR" in t for t in titles)
    assert len(visible) == 4
    plt_close(fig)


def test_parse_plotly_box_x_range_from_box_and_points() -> None:
    assert parse_plotly_box_x_range({"selection": {"box": [{"x": [2.0, 0.5]}], "points": []}}) == (
        0.5,
        2.0,
    )
    assert parse_plotly_box_x_range(
        {"selection": {"box": [{"range": {"x": [1.0, 3.0]}}], "points": []}}
    ) == (1.0, 3.0)
    assert parse_plotly_box_x_range(
        {
            "selection": {
                "box": [],
                "points": [{"x": 1.25}, {"x": 1.75}, {"x": 1.5}],
            }
        }
    ) == (1.25, 1.75)
    assert parse_plotly_box_x_range({"selection": {"box": [], "points": []}}) is None


def test_plotly_raw_traces_zoom_keeps_full_rate_for_short_window() -> None:
    # Long enough that the overview must downsample.
    recording = make_recording(n=256 * 600)  # 10 minutes @ 256 Hz
    overview = plotly_raw_traces(recording, ["EEG_L"], duration_h=10 / 60)
    assert len(overview.data[0].x) < recording.n_samples

    # ~30 s window stays under the downsample cap → native rate.
    zoomed = plotly_raw_traces(
        recording,
        ["EEG_L"],
        duration_h=10 / 60,
        x_range=(0.01, 0.01 + 30 / 3600),
    )
    assert len(zoomed.data[0].x) == pytest.approx(256 * 30, abs=2)
    assert list(zoomed.layout.xaxis.range) == pytest.approx([0.01, 0.01 + 30 / 3600])


def test_plotly_eye_movement_detail_keeps_full_rate_points() -> None:
    result = make_full_result(n=256 * 60)
    window = result.recording[:512]
    edge = EdgeEyeMovementResult(
        window=window,
        sequences=[
            Event(
                onset=int(window.timestamps[100]),
                duration=300_000_000,
                type="eye_movement",
                label="LRL",
            ),
        ],
        primitives=[],
        edge="start",
    )
    fig = plotly_eye_movement_detail(edge, 0, left_channel="EEG_L", right_channel="EEG_R")
    assert len(fig.data) == 2
    # Zoom is ~1.3 s at 256 Hz → well under overview downsample caps.
    assert len(fig.data[0].x) > 200
    assert len(fig.data[0].x) == len(fig.data[1].x)


def test_full_recording_plots_share_time_axis() -> None:
    result = make_full_result(n=256 * 60)
    duration_h = result.recording.n_samples / float(result.recording.sample_rate) / 3600.0
    plots = build_plots(result)

    for key in ("raw", "spectrogram_EEG_L", "sleep"):
        for ax in plots[key].axes:
            xlim = ax.get_xlim()
            assert xlim[0] == 0.0
            assert xlim[1] == pytest.approx(duration_h)

    sleep_fig = plots["sleep"]
    assert len(sleep_fig.axes) == 2
    assert sleep_fig.axes[0].get_xlim() == sleep_fig.axes[1].get_xlim()

    for fig in plots.values():
        plt_close(fig)
