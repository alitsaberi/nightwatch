"""End-to-end analysis pipeline over ViewSpecs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from somnio.data import Epochs, Event, TimeSeries
from somnio.tasks.eeg_usability import (
    get_usability_score,
    load_model as load_usability_model,
)
from somnio.tasks.eeg_usability.defaults import SAMPLE_RATE_HZ
from somnio.tasks.eye_movement_detection import detect_lr_eye_movements
from somnio.transforms.filter import apply_filter
from somnio.transforms.resample import apply_resample
from wu_sleep import labels_from_probabilities, score_sleep_stages

from nightwatch.config import (
    DEFAULT_EYE_MOVEMENT_PATTERN,
    DEFAULT_WU_SLEEP_MODEL,
    WU_SLEEP_CLASS_LABELS,
    AnalysisConfig,
    PreprocessSpec,
    ViewSpec,
    WindowSpec,
    WuSleepModel,
    apply_zmax_view_defaults,
    resolve_wu_sleep_model_path,
)
from nightwatch.load import LoadedRecording, load_recording

SLEEP_EPOCH_NS = 30_000_000_000
USABILITY_EPOCH_NS = 10_000_000_000
MIN_USABLE_WINDOWS_PER_SLEEP_EPOCH = 2
UNUSABLE_LABEL = "Unusable"


@dataclass
class EdgeEyeMovementResult:
    """Eye-movement detection output for one window slice."""

    window: TimeSeries
    sequences: list[Event]
    primitives: list[Event]
    edge: str | None = None  # "start" / "end" when window mode is edges
    # Bandpass-filtered EOG used for detection when preprocess=True; else None.
    processed: TimeSeries | None = None


@dataclass
class ViewResult:
    """Output for one ViewSpec."""

    view: ViewSpec
    # plot helpers
    recording_slice: TimeSeries | None = None
    # sleep
    hypnodensity: TimeSeries | None = None
    hypnogram: Epochs | None = None
    # artifacts
    usability_scores: TimeSeries | None = None
    usability_samples_to_keep: int | None = None
    usability_epoch_length: int | None = None
    # eye movement (one or two edges)
    eye_movements: list[EdgeEyeMovementResult] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Outputs from a completed analysis run."""

    config: AnalysisConfig
    recording: TimeSeries
    raw_channel_names: tuple[str, ...]
    views: dict[str, ViewResult]

    # Back-compat properties used by older metrics/plots/tests.
    @property
    def sleep_channels(self) -> tuple[str, ...]:
        for result in self.views.values():
            if result.view.kind == "sleep":
                return tuple(result.view.channels)
        return ()

    @property
    def hypnodensity(self) -> TimeSeries | None:
        for result in self.views.values():
            if result.hypnodensity is not None:
                return result.hypnodensity
        return None

    @property
    def hypnogram(self) -> Epochs | None:
        for result in self.views.values():
            if result.hypnogram is not None:
                return result.hypnogram
        return None

    @property
    def usability_scores(self) -> TimeSeries | None:
        for result in self.views.values():
            if result.usability_scores is not None:
                return result.usability_scores
        return None

    @property
    def usability_samples_to_keep(self) -> int | None:
        for result in self.views.values():
            if result.usability_samples_to_keep is not None:
                return result.usability_samples_to_keep
        return None

    @property
    def usability_epoch_length(self) -> int | None:
        for result in self.views.values():
            if result.usability_epoch_length is not None:
                return result.usability_epoch_length
        return None

    @property
    def edge_start(self) -> EdgeEyeMovementResult | None:
        for result in self.views.values():
            for edge in result.eye_movements:
                if edge.edge == "start":
                    return edge
        return None

    @property
    def edge_end(self) -> EdgeEyeMovementResult | None:
        for result in self.views.values():
            for edge in result.eye_movements:
                if edge.edge == "end":
                    return edge
        return None


def _available_names(recording: TimeSeries) -> str:
    return ", ".join(recording.channel_names) or "(none)"


def require_channels(recording: TimeSeries, names: list[str] | tuple[str, ...]) -> None:
    """Raise if any requested channel is missing from the recording."""
    missing = [name for name in names if name not in recording.channel_index_map]
    if missing:
        raise ValueError(
            f"Recording is missing channel(s) {missing}. "
            f"Available: {_available_names(recording)}"
        )


def mark_unusable_hypnogram_epochs(
    hypnogram: Epochs,
    usability_scores: TimeSeries,
    *,
    min_usable_windows: int = MIN_USABLE_WINDOWS_PER_SLEEP_EPOCH,
) -> Epochs:
    """Label sleep epochs Unusable when too few 10 s windows are fully usable."""
    if len(hypnogram.labels) == 0 or usability_scores.n_samples == 0:
        return hypnogram

    scores = np.asarray(usability_scores.values)
    usable_windows = np.all(scores == 0, axis=1)
    midpoints = np.asarray(usability_scores.timestamps, dtype=np.int64)

    labels = [str(label) for label in hypnogram.labels]
    for index in range(len(labels)):
        start = hypnogram.onset + index * hypnogram.period_length
        stop = start + hypnogram.period_length
        in_epoch = (midpoints >= start) & (midpoints < stop)
        if int(np.sum(usable_windows[in_epoch])) < min_usable_windows:
            labels[index] = UNUSABLE_LABEL

    return Epochs(
        labels=np.asarray(labels, dtype=object),
        period_length=hypnogram.period_length,
        onset=hypnogram.onset,
    )


def edge_window_sample_count(ts: TimeSeries, edge_minutes: float) -> int:
    """Return the number of samples in one edge window, capped by recording length."""
    if ts.sample_rate is None:
        raise ValueError("Recording has no sample_rate metadata; cannot slice edge windows.")
    if edge_minutes <= 0:
        raise ValueError(f"edge_minutes must be positive, got {edge_minutes}")
    requested = int(round(edge_minutes * 60.0 * ts.sample_rate))
    return min(requested, ts.n_samples)


def slice_edge_windows(ts: TimeSeries, edge_minutes: float) -> tuple[TimeSeries, TimeSeries]:
    """Return the first and last ``edge_minutes`` slices of a recording."""
    n = edge_window_sample_count(ts, edge_minutes)
    if n == 0:
        raise ValueError("Recording has no samples; cannot slice edge windows.")
    return ts[:n], ts[-n:]


def apply_window(ts: TimeSeries, window: WindowSpec) -> list[tuple[str | None, TimeSeries]]:
    """Apply a WindowSpec; edges returns start and end slices."""
    if window.mode == "full":
        return [(None, ts)]
    if ts.sample_rate is None:
        raise ValueError("Recording has no sample_rate metadata; cannot apply window.")
    if ts.n_samples == 0:
        raise ValueError("Recording has no samples; cannot apply window.")

    if window.mode == "range":
        assert window.start_s is not None and window.end_s is not None
        t0 = int(ts.timestamps[0])
        start_ns = t0 + int(round(window.start_s * 1e9))
        end_ns = t0 + int(round(window.end_s * 1e9))
        # select_time is inclusive on both ends; use end_ns - 1 for [start, end).
        sliced = ts.select_time(start=start_ns, end=max(start_ns, end_ns - 1))
        return [("range", sliced)]

    assert window.edge_minutes is not None
    start, end = slice_edge_windows(ts, window.edge_minutes)
    return [("start", start), ("end", end)]


def apply_view_preprocess(ts: TimeSeries, preprocess: PreprocessSpec | None) -> TimeSeries:
    """Apply optional resample/filter from a view's PreprocessSpec."""
    if preprocess is None or not preprocess.is_active():
        return ts
    out = ts
    if preprocess.filter_low_hz is not None or preprocess.filter_high_hz is not None:
        out = apply_filter(
            out,
            low_cutoff=preprocess.filter_low_hz,
            high_cutoff=preprocess.filter_high_hz,
            method=preprocess.filter_method,
            numtaps=preprocess.filter_numtaps,
            l_trans_bandwidth=preprocess.filter_l_trans_bandwidth,
            h_trans_bandwidth=preprocess.filter_h_trans_bandwidth,
            order=preprocess.filter_order,
        )
    if preprocess.resample_hz is not None:
        out = apply_resample(out, float(preprocess.resample_hz))
    return out


_MODEL_CACHE: dict[str, Path] = {}


def get_cached_model_path(model_path: Path | None, sleep_model: WuSleepModel | str) -> Path:
    """Resolve and memoize wu-sleep model directories within the process."""
    key = f"{model_path!s}::{sleep_model}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = resolve_wu_sleep_model_path(model_path, sleep_model)
    return _MODEL_CACHE[key]


def _run_sleep_view(recording: TimeSeries, view: ViewSpec, config: AnalysisConfig) -> ViewResult:
    channels = list(view.channels)
    if not channels:
        raise ValueError(f"Sleep view {view.id!r} has no channels")
    require_channels(recording, channels)
    if recording.sample_rate is None:
        raise ValueError("Recording has no sample_rate metadata; cannot score sleep stages.")
    if recording.n_samples == 0:
        raise ValueError("Recording has no samples; cannot score sleep stages.")

    sleep_model = view.sleep_model or DEFAULT_WU_SLEEP_MODEL
    model_dir = get_cached_model_path(config.model_path, sleep_model)
    selected = recording.select_channels(channels)
    class_labels = list(WU_SLEEP_CLASS_LABELS)
    probs = score_sleep_stages(
        np.asarray(selected.values),
        sample_rate_hz=float(recording.sample_rate),
        model_path=model_dir,
        channel_names=list(channels),
        output="probs",
    )
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(class_labels):
        raise ValueError(
            f"wu-sleep returned unexpected probability shape {probs.shape}; "
            f"expected (n_epochs, {len(class_labels)})."
        )

    labels = labels_from_probabilities(probs, class_labels)
    onset_ns = int(recording.timestamps[0])
    n_epochs = int(probs.shape[0])
    timestamps = onset_ns + np.arange(n_epochs, dtype=np.int64) * SLEEP_EPOCH_NS + SLEEP_EPOCH_NS // 2
    hypnodensity = TimeSeries(
        values=probs,
        timestamps=timestamps,
        channel_names=class_labels,
        units=["1"] * len(class_labels),
        sample_rate=1.0 / 30.0,
    )
    hypnogram = Epochs(
        labels=np.asarray(labels, dtype=object),
        period_length=SLEEP_EPOCH_NS,
        onset=onset_ns,
    )
    return ViewResult(
        view=view,
        recording_slice=selected,
        hypnodensity=hypnodensity,
        hypnogram=hypnogram,
    )


def _run_artifact_view(recording: TimeSeries, view: ViewSpec) -> ViewResult:
    from nightwatch.config import ZMAX_DEFAULT_MOVEMENT
    from nightwatch.load import derive_movement

    eeg_channels = list(view.channels)
    accel = list(view.accel_channels or [])
    if not eeg_channels:
        raise ValueError(f"Artifacts view {view.id!r} needs EEG channels")

    if len(accel) == 3:
        require_channels(recording, [*eeg_channels, *accel])
        selected = recording.select_channels([*eeg_channels, *accel])
        if ZMAX_DEFAULT_MOVEMENT in selected.channel_names:
            # Prefer freshly derived magnitude from the selected triad.
            keep = [name for name in selected.channel_names if name != ZMAX_DEFAULT_MOVEMENT]
            selected = selected.select_channels(keep)
        selected = derive_movement(
            selected,
            acc_x=accel[0],
            acc_y=accel[1],
            acc_z=accel[2],
            movement=ZMAX_DEFAULT_MOVEMENT,
        )
        movement = ZMAX_DEFAULT_MOVEMENT
    elif view.movement_channel:
        movement = view.movement_channel
        require_channels(recording, [*eeg_channels, movement])
        selected = recording.select_channels([*eeg_channels, movement])
    else:
        raise ValueError(
            f"Artifacts view {view.id!r} needs 3 accelerometer channels "
            "(or a precomputed movement_channel)"
        )

    if selected.sample_rate is None:
        raise ValueError("Recording has no sample_rate metadata; cannot score usability.")
    if not np.isclose(selected.sample_rate, SAMPLE_RATE_HZ, rtol=0.0, atol=1e-6):
        selected = apply_resample(selected, SAMPLE_RATE_HZ)

    model_name = view.usability_model or "lite"
    usability_model = load_usability_model(model_name)
    score_columns: list[np.ndarray] = []
    samples_to_keep = 0
    epoch_length = 0
    timestamps: np.ndarray | None = None
    scores = None

    for eeg in eeg_channels:
        scores, samples_to_keep, epoch_length = get_usability_score(
            selected,
            usability_model,
            eeg=eeg,
            movement=movement,
            output_channel=eeg,
        )
        score_columns.append(np.asarray(scores.values).reshape(-1))
        timestamps = np.asarray(scores.timestamps, dtype=np.int64)

    assert timestamps is not None and scores is not None
    usability = TimeSeries(
        values=np.column_stack(score_columns),
        timestamps=timestamps,
        channel_names=list(eeg_channels),
        units=["1"] * len(eeg_channels),
        sample_rate=scores.sample_rate,
    )
    return ViewResult(
        view=view,
        recording_slice=selected,
        usability_scores=usability,
        usability_samples_to_keep=samples_to_keep,
        usability_epoch_length=epoch_length,
    )


def _run_eye_movement_view(recording: TimeSeries, view: ViewSpec) -> ViewResult:
    from nightwatch.config import EyeMovementSpec

    if len(view.channels) != 2:
        raise ValueError(
            f"Eye-movement view {view.id!r} requires exactly two channels [left, right]"
        )
    left, right = view.channels
    require_channels(recording, [left, right])
    pattern = view.eye_pattern or DEFAULT_EYE_MOVEMENT_PATTERN
    eye = view.eye if view.eye is not None else EyeMovementSpec()

    kwargs: dict[str, Any] = {
        "preprocess": eye.preprocess,
        "accepted_pattern": pattern,
        "low_cutoff_hz": eye.low_cutoff_hz,
        "high_cutoff_hz": eye.high_cutoff_hz,
        "min_peak_amplitude_uv": eye.min_peak_amplitude_uv,
        "max_peak_amplitude_uv": eye.max_peak_amplitude_uv,
        "min_peak_gap_s": eye.min_peak_gap_s,
        "relative_peak_prominence": eye.relative_peak_prominence,
        "min_event_duration_s": eye.min_event_duration_s,
        "max_event_duration_s": eye.max_event_duration_s,
        "min_event_skewness": eye.min_event_skewness,
        "max_event_skewness": eye.max_event_skewness,
        "relative_baseline": eye.relative_baseline,
        "merge": eye.merge,
        "max_event_gap_s": eye.max_event_gap_s,
        "min_correlation": eye.min_correlation,
        "min_amplitude_ratio": eye.min_amplitude_ratio,
        "max_amplitude_ratio": eye.max_amplitude_ratio,
    }

    edges: list[EdgeEyeMovementResult] = []
    for edge_name, window_ts in apply_window(recording, view.window):
        eeg_window = window_ts.select_channels([left, right])
        processed: TimeSeries | None = None
        detect_ts = eeg_window
        detect_kwargs = dict(kwargs)
        if eye.preprocess:
            from somnio.transforms.filter import apply_fir_filter

            processed = apply_fir_filter(
                eeg_window, eye.low_cutoff_hz, eye.high_cutoff_hz
            )
            detect_ts = processed
            detect_kwargs["preprocess"] = False
        sequences, primitives = detect_lr_eye_movements(
            detect_ts,
            left=left,
            right=right,
            **detect_kwargs,
        )
        edges.append(
            EdgeEyeMovementResult(
                window=window_ts,
                sequences=sequences,
                primitives=primitives,
                edge=edge_name if edge_name in ("start", "end") else edge_name,
                processed=processed,
            )
        )
    return ViewResult(view=view, eye_movements=edges)


def _run_plot_view(recording: TimeSeries, view: ViewSpec) -> ViewResult:
    if not view.channels:
        raise ValueError(f"{view.kind} view {view.id!r} has no channels")
    require_channels(recording, view.channels)
    # For edges mode on plot views, concatenate is awkward; use first slice / full.
    slices = apply_window(recording, view.window)
    window_ts = slices[0][1]
    selected = window_ts.select_channels(view.channels)
    selected = apply_view_preprocess(selected, view.preprocess)
    return ViewResult(view=view, recording_slice=selected)


def _detect_edge_eye_movements(
    ts: TimeSeries,
    *,
    left: str,
    right: str,
    edge_minutes: float,
    pattern: str,
    at_start: bool,
) -> EdgeEyeMovementResult:
    """Back-compat helper used by tests."""
    start_window, end_window = slice_edge_windows(ts, edge_minutes)
    window = start_window if at_start else end_window
    eeg_window = window.select_channels([left, right])
    sequences, primitives = detect_lr_eye_movements(
        eeg_window,
        left=left,
        right=right,
        accepted_pattern=pattern,
    )
    return EdgeEyeMovementResult(
        window=window,
        sequences=sequences,
        primitives=primitives,
        edge="start" if at_start else "end",
    )


def run_analysis(
    config: AnalysisConfig,
    loaded: LoadedRecording | None = None,
) -> AnalysisResult:
    """Run configured views on a recording.

    Args:
        config: Analysis settings including ``views``.
        loaded: Optional preloaded recording (avoids a second disk load).
    """
    if loaded is None:
        loaded = load_recording(config)
    recording = loaded.timeseries
    config = apply_zmax_view_defaults(config, recording.channel_names)

    view_results: dict[str, ViewResult] = {}
    artifact_scores: TimeSeries | None = None

    for view in config.views:
        if view.kind == "raw" or view.kind == "spectrogram":
            result = _run_plot_view(recording, view)
        elif view.kind == "sleep":
            # Apply window then score on that slice.
            windowed = apply_window(recording, view.window)[0][1]
            result = _run_sleep_view(windowed, view, config)
        elif view.kind == "artifacts":
            windowed = apply_window(recording, view.window)[0][1]
            result = _run_artifact_view(windowed, view)
            artifact_scores = result.usability_scores
        elif view.kind == "eye_movement":
            result = _run_eye_movement_view(recording, view)
        else:
            raise ValueError(f"Unknown view kind: {view.kind!r}")
        view_results[view.id] = result

    if artifact_scores is not None:
        for result in view_results.values():
            if result.hypnogram is not None:
                result.hypnogram = mark_unusable_hypnogram_epochs(
                    result.hypnogram, artifact_scores
                )

    return AnalysisResult(
        config=config,
        recording=recording,
        raw_channel_names=loaded.raw_channel_names,
        views=view_results,
    )
