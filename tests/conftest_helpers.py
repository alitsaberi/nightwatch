"""Shared test helpers for building AnalysisResult fixtures."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from somnio.data import Epochs, TimeSeries

from nightwatch.config import AnalysisConfig, ViewSpec, WindowSpec
from nightwatch.pipeline import AnalysisResult, EdgeEyeMovementResult, ViewResult


def make_recording(
    *,
    n: int = 256 * 60 * 2,
    sample_rate: float = 256.0,
    channel_names: tuple[str, ...] = ("EEG_L", "EEG_R", "MOVEMENT"),
) -> TimeSeries:
    step = int(round(1e9 / sample_rate))
    base = int(datetime(2021, 6, 15, 22, 0, tzinfo=timezone.utc).timestamp() * 1e9)
    timestamps = np.arange(n, dtype=np.int64) * step + base
    values = np.random.default_rng(0).standard_normal((n, len(channel_names)))
    return TimeSeries(
        values=values,
        timestamps=timestamps,
        channel_names=channel_names,
        units=tuple("uV" if "EEG" in name else "1" for name in channel_names),
        sample_rate=sample_rate,
    )


def make_full_result(*, n: int = 256 * 60 * 2) -> AnalysisResult:
    recording = make_recording(n=n)
    hypnogram = Epochs(
        labels=np.array(["W", "N1", "N2", "N3", "R"], dtype=object),
        period_length=30_000_000_000,
        onset=int(recording.timestamps[0]),
    )
    hypnodensity = TimeSeries(
        values=np.ones((5, 5)) / 5.0,
        timestamps=recording.timestamps[:5],
        channel_names=("W", "N1", "N2", "N3", "REM"),
        units=("1",) * 5,
        sample_rate=1.0 / 30.0,
    )
    usability = TimeSeries(
        values=np.array([[0, 0], [2, 1], [0, 4], [1, 0]], dtype=np.float64),
        timestamps=recording.timestamps[::512][:4],
        channel_names=("EEG_L", "EEG_R"),
        units=("1", "1"),
        sample_rate=0.1,
    )
    edge_window = recording[:256]
    edge_start = EdgeEyeMovementResult(window=edge_window, sequences=[], primitives=[], edge="start")
    edge_end = EdgeEyeMovementResult(window=edge_window, sequences=[], primitives=[], edge="end")

    views = {
        "raw": ViewResult(
            view=ViewSpec(id="raw", label="Raw traces", kind="raw", channels=["EEG_L", "EEG_R"]),
            recording_slice=recording.select_channels(["EEG_L", "EEG_R"]),
        ),
        "spectrogram": ViewResult(
            view=ViewSpec(
                id="spectrogram",
                label="Spectrogram",
                kind="spectrogram",
                channels=["EEG_L", "EEG_R"],
            ),
            recording_slice=recording.select_channels(["EEG_L", "EEG_R"]),
        ),
        "sleep": ViewResult(
            view=ViewSpec(
                id="sleep",
                label="Sleep scoring",
                kind="sleep",
                channels=["EEG_L", "EEG_R"],
                sleep_model="ft-am",
            ),
            hypnodensity=hypnodensity,
            hypnogram=hypnogram,
        ),
        "artifacts": ViewResult(
            view=ViewSpec(
                id="artifacts",
                label="Artifacts",
                kind="artifacts",
                channels=["EEG_L", "EEG_R"],
                movement_channel="MOVEMENT",
                usability_model="lite",
            ),
            recording_slice=recording,
            usability_scores=usability,
            usability_samples_to_keep=recording.n_samples - 512,
            usability_epoch_length=2560,
        ),
        "eye_movement": ViewResult(
            view=ViewSpec(
                id="eye_movement",
                label="Eye movements",
                kind="eye_movement",
                channels=["EEG_L", "EEG_R"],
                window=WindowSpec(mode="edges", edge_minutes=30.0),
                eye_pattern=r"^(?!.*([LR])\1)[LR]{3,}$",
            ),
            eye_movements=[edge_start, edge_end],
        ),
    }
    config = AnalysisConfig(
        recording_path=Path("/tmp/recording"),
        model_path=Path("/tmp/wu-sleep/model"),
        views=[v.view for v in views.values()],
    )
    return AnalysisResult(
        config=config,
        recording=recording,
        raw_channel_names=("EEG_L", "EEG_R"),
        views=views,
    )
