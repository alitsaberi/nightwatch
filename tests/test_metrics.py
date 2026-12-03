"""Tests for metrics aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from somnio.data import Epochs, Event, TimeSeries

from nightwatch.config import AnalysisConfig, ViewSpec, WindowSpec
from nightwatch.metrics import compute_metrics
from nightwatch.pipeline import AnalysisResult, EdgeEyeMovementResult, ViewResult
from tests.conftest_helpers import make_full_result, make_recording


def test_compute_metrics_recording_summary() -> None:
    result = make_full_result()
    metrics = compute_metrics(result)

    assert metrics["recording"]["format"] == "zmax"
    assert metrics["recording"]["sample_rate_hz"] == 256.0
    assert metrics["recording"]["duration_seconds"] == pytest.approx(120.0, rel=1e-3)
    assert metrics["recording"]["duration_hms"] == "0:02:00"
    assert metrics["recording"]["channels"] == ["EEG_L", "EEG_R"]


def test_compute_metrics_sleep_stats() -> None:
    metrics = compute_metrics(make_full_result())["sleep"]

    assert metrics["trt_minutes"] == pytest.approx(2.5)
    assert metrics["tst_minutes"] == pytest.approx(2.0)
    assert metrics["sleep_efficiency_pct"] == pytest.approx(80.0)
    assert metrics["sol_minutes"] == pytest.approx(0.5)
    assert metrics["waso_minutes"] == pytest.approx(0.0)
    assert metrics["stage_minutes"]["W"] == pytest.approx(0.5)
    assert metrics["stage_minutes"]["N2"] == pytest.approx(0.5)


def test_compute_metrics_artifact_percentages() -> None:
    metrics = compute_metrics(make_full_result())["artifacts"]

    assert metrics["usable_epoch_pct"]["EEG_L"] == pytest.approx(50.0)
    assert metrics["usable_epoch_pct"]["EEG_R"] == pytest.approx(50.0)
    assert metrics["channels"]["EEG_L"]["Good"] == pytest.approx(50.0)
    assert metrics["channels"]["EEG_R"]["M-shaped Noise"] == pytest.approx(25.0)
    assert metrics["samples_to_keep"] == make_full_result().recording.n_samples - 512


def test_compute_metrics_eye_movement_counts() -> None:
    metrics = compute_metrics(make_full_result())["eye_movement"]

    assert metrics["edge_minutes"] == 30.0
    assert metrics["has_matches"] is False
    assert metrics["start"]["has_matches"] is False
    assert metrics["end"]["has_matches"] is False
    assert metrics["pattern"]


def test_compute_metrics_eye_movement_reports_matching_sequences() -> None:
    result = make_full_result()
    edge_window = result.recording[:256]
    matched = EdgeEyeMovementResult(
        window=edge_window,
        sequences=[
            Event(
                onset=int(edge_window.timestamps[50]),
                duration=500_000_000,
                type="eye_movement",
                label="LRL",
            ),
        ],
        primitives=[],
        edge="start",
    )
    result.views["eye_movement"].eye_movements = [
        matched,
        EdgeEyeMovementResult(window=edge_window, sequences=[], primitives=[], edge="end"),
    ]

    metrics = compute_metrics(result)["eye_movement"]
    assert metrics["has_matches"] is True
    assert metrics["start"]["has_matches"] is True
    assert metrics["start"]["sequence_count"] == 1
    assert metrics["start"]["sequence_label_histogram"] == {"LRL": 1}
    assert metrics["start"]["sequences"] == [
        {
            "index": 0,
            "label": "LRL",
            "onset_s": pytest.approx(50 / 256),
            "duration_s": pytest.approx(0.5),
            "duration_ms": pytest.approx(500.0),
        }
    ]
    assert metrics["end"]["has_matches"] is False


def test_compute_metrics_waso_after_sleep_onset() -> None:
    result = make_full_result()
    result.views["sleep"].hypnogram = Epochs(
        labels=np.array(["W", "N2", "W", "N3", "R"], dtype=object),
        period_length=30_000_000_000,
        onset=int(result.recording.timestamps[0]),
    )
    sleep = compute_metrics(result)["sleep"]

    assert sleep["sol_minutes"] == pytest.approx(0.5)
    assert sleep["waso_minutes"] == pytest.approx(0.5)
    assert sleep["tst_minutes"] == pytest.approx(1.5)


def test_compute_metrics_excludes_unusable_from_tst() -> None:
    result = make_full_result()
    result.views["sleep"].hypnogram = Epochs(
        labels=np.array(["W", "N2", "Unusable", "N3", "R"], dtype=object),
        period_length=30_000_000_000,
        onset=int(result.recording.timestamps[0]),
    )
    sleep = compute_metrics(result)["sleep"]

    assert sleep["unusable_minutes"] == pytest.approx(0.5)
    assert sleep["tst_minutes"] == pytest.approx(1.5)
    assert sleep["wake_epoch_count"] == 1
    assert sleep["sleep_epoch_count"] == 3


def test_compute_metrics_binary_usability_labels() -> None:
    result = make_full_result()
    result.views["artifacts"].view = ViewSpec(
        id="artifacts",
        label="Artifacts",
        kind="artifacts",
        channels=["EEG_L", "EEG_R"],
        movement_channel="MOVEMENT",
        usability_model="lite_binary",
    )
    result.views["artifacts"].usability_scores = TimeSeries(
        values=np.array([[0, 1], [1, 0], [0, 0]], dtype=np.float64),
        timestamps=result.recording.timestamps[:3],
        channel_names=("EEG_L", "EEG_R"),
        units=("1", "1"),
        sample_rate=1.0,
    )
    artifacts = compute_metrics(result)["artifacts"]

    assert artifacts["channels"]["EEG_L"]["Usable"] == pytest.approx(100.0 * 2 / 3)
    assert artifacts["channels"]["EEG_R"]["Not Usable"] == pytest.approx(100.0 / 3)
    assert artifacts["usable_epoch_pct"]["EEG_L"] == pytest.approx(100.0 * 2 / 3)
    assert artifacts["usable_epoch_pct"]["EEG_R"] == pytest.approx(100.0 * 2 / 3)


def test_compute_metrics_omits_skipped_views() -> None:
    recording = make_recording()
    config = AnalysisConfig(recording_path="/tmp/rec.edf", format="edf")
    result = AnalysisResult(
        config=config,
        recording=recording,
        raw_channel_names=("EEG_L", "EEG_R"),
        views={},
    )
    metrics = compute_metrics(result)
    assert "recording" in metrics
    assert "sleep" not in metrics
    assert "artifacts" not in metrics
    assert "eye_movement" not in metrics


def test_compute_metrics_empty_edge_events() -> None:
    result = make_full_result()
    empty_window = result.recording[:256]
    empty_edge = EdgeEyeMovementResult(
        window=empty_window, sequences=[], primitives=[], edge="start"
    )
    result.views["eye_movement"].eye_movements = [
        empty_edge,
        EdgeEyeMovementResult(window=empty_window, sequences=[], primitives=[], edge="end"),
    ]

    edge = compute_metrics(result)["eye_movement"]["start"]

    assert edge["sequence_count"] == 0
    assert edge["has_matches"] is False
    assert edge["sequence_label_histogram"] == {}
