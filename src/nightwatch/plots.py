"""Matplotlib figures for reports and Streamlit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.signal import spectrogram

from nightwatch.metrics import USABILITY_LABELS_BINARY, USABILITY_LABELS_MULTICLASS
from nightwatch.pipeline import USABILITY_EPOCH_NS

if TYPE_CHECKING:
    from somnio.data.annotations import Event

    from nightwatch.config import SpectrogramSpec
    from nightwatch.pipeline import AnalysisResult, EdgeEyeMovementResult

# Match wu-sleep / U-Time evaluation palette (utime.evaluation.plotting.STAGE_COLORS).
STAGE_COLORS = {
    "W": "#E8E8E8",
    "N1": "#87CEEB",
    "N2": "#4A90D9",
    "N3": "#1E3A5F",
    "REM": "#2E8B57",
    "R": "#2E8B57",
    "Unusable": "#B0B0B0",
    "UNKNOWN": "#B0B0B0",
    "ARTIFACT": "#B0B0B0",
}
# Hypnodensity stack order matches wu-sleep examples (Wake, REM, N1, N2, N3).
DENSITY_STAGE_ORDER = ("W", "REM", "N1", "N2", "N3")
HYPNOGRAM_STAGE_ORDER = ("W", "REM", "N1", "N2", "N3", "Unusable")
NS_PER_HOUR = 3.6e12
MAX_SIGNAL_PLOT_POINTS = 60_000
ARTIFACT_SPAN_COLOR = "#424242"


def _figure(**kwargs: object) -> Figure:
    fig, _ = plt.subplots(**kwargs)  # type: ignore[arg-type]
    return fig


def _time_axis_hours(timestamps_ns: np.ndarray, t0_ns: float | None = None) -> np.ndarray:
    """Convert absolute nanosecond timestamps to hours relative to ``t0_ns``."""
    if timestamps_ns.size == 0:
        return np.array([], dtype=np.float64)
    t0 = float(timestamps_ns[0] if t0_ns is None else t0_ns)
    return (timestamps_ns.astype(np.float64) - t0) / NS_PER_HOUR


def _recording_time_span(recording: object) -> tuple[int, float | None]:
    """Return ``(t0_ns, duration_hours)`` for aligning full-recording plots."""
    if getattr(recording, "n_samples", 0) == 0:
        return 0, None

    t0_ns = int(recording.timestamps[0])
    sample_rate = getattr(recording, "sample_rate", None)
    if sample_rate is not None and float(sample_rate) > 0:
        duration_h = float(recording.n_samples) / float(sample_rate) / 3600.0
    else:
        duration_h = (float(recording.timestamps[-1]) - float(t0_ns)) / NS_PER_HOUR
    return t0_ns, duration_h


def _view_plot_time_span(
    view_result: object,
    recording: object,
) -> tuple[int, float | None]:
    """Time origin and axis span for one view's plots.

    Full-recording windows keep the shared recording axis. Windowed views use the
    plotted slice so the x-axis matches the selected window (not empty padding).
    """
    view = getattr(view_result, "view", None)
    window = getattr(view, "window", None)
    mode = getattr(window, "mode", "full")
    if mode == "full":
        return _recording_time_span(recording)

    for attr in ("recording_slice", "hypnodensity", "usability_scores"):
        ts = getattr(view_result, attr, None)
        if ts is not None and getattr(ts, "n_samples", 0) > 0:
            return _recording_time_span(ts)
    return _recording_time_span(recording)


def _apply_shared_xlim(ax: plt.Axes, duration_h: float | None) -> None:
    if duration_h is not None and duration_h > 0:
        ax.set_xlim(0.0, duration_h)


def _downsample_series(
    times_h: np.ndarray,
    values: np.ndarray,
    *,
    max_points: int = MAX_SIGNAL_PLOT_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    if times_h.size <= max_points:
        return times_h, values
    step = int(np.ceil(times_h.size / max_points))
    return times_h[::step], values[::step]


def _mask_time_range(
    times: np.ndarray,
    x_range: tuple[float, float] | None,
) -> np.ndarray:
    """Boolean mask for an inclusive x-axis window; all-true when range is None."""
    if x_range is None:
        return np.ones(times.shape, dtype=bool)
    x0, x1 = (float(x_range[0]), float(x_range[1])) if x_range[0] <= x_range[1] else (
        float(x_range[1]),
        float(x_range[0]),
    )
    return (times >= x0) & (times <= x1)


def parse_plotly_box_x_range(event: object) -> tuple[float, float] | None:
    """Extract an x-axis range from a Streamlit ``st.plotly_chart`` selection event."""
    if event is None:
        return None
    selection = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if selection is None:
        return None
    boxes = selection.get("box") if isinstance(selection, dict) else getattr(selection, "box", None)
    points = selection.get("points") if isinstance(selection, dict) else getattr(selection, "points", None)

    def _pair_from_values(values: object) -> tuple[float, float] | None:
        if values is None:
            return None
        try:
            seq = list(values)
        except TypeError:
            return None
        if len(seq) < 2:
            return None
        try:
            a = float(seq[0])
            b = float(seq[1])
        except (TypeError, ValueError):
            return None
        return (a, b) if a <= b else (b, a)

    for box in boxes or []:
        if not isinstance(box, dict):
            # AttributeDictionary-like
            box = dict(box) if hasattr(box, "items") else None
            if box is None:
                continue
        for key in ("x", "xaxis.range", "x0"):
            if key == "x0" and "x0" in box and "x1" in box:
                pair = _pair_from_values([box["x0"], box["x1"]])
                if pair is not None:
                    return pair
            elif key in box:
                pair = _pair_from_values(box[key])
                if pair is not None:
                    return pair
        range_obj = box.get("range")
        if isinstance(range_obj, dict) and "x" in range_obj:
            pair = _pair_from_values(range_obj["x"])
            if pair is not None:
                return pair

    xs: list[float] = []
    for point in points or []:
        if isinstance(point, dict) and "x" in point:
            try:
                xs.append(float(point["x"]))
            except (TypeError, ValueError):
                continue
        elif hasattr(point, "get"):
            try:
                xs.append(float(point.get("x")))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
    if len(xs) >= 2:
        return float(min(xs)), float(max(xs))
    return None


def _stage_y_map(labels: tuple[str, ...] | list[str]) -> dict[str, int]:
    present = {str(label) for label in labels}
    ordered = [stage for stage in HYPNOGRAM_STAGE_ORDER if stage in present]
    ordered.extend(stage for stage in labels if stage not in ordered)
    # Preserve unique order for unexpected labels.
    seen: set[str] = set()
    unique: list[str] = []
    for stage in ordered:
        if stage not in seen:
            unique.append(stage)
            seen.add(stage)
    return {stage: idx for idx, stage in enumerate(unique)}


def _stage_color(label: str) -> str:
    if label in STAGE_COLORS:
        return STAGE_COLORS[label]
    return STAGE_COLORS["UNKNOWN"]


def _density_column_order(stage_names: list[str]) -> list[str]:
    present = set(stage_names)
    ordered = [stage for stage in DENSITY_STAGE_ORDER if stage in present]
    ordered.extend(stage for stage in stage_names if stage not in ordered)
    return ordered


def _usability_label_map(model_key: str) -> dict[int, str]:
    if model_key == "lite_binary":
        return USABILITY_LABELS_BINARY
    return USABILITY_LABELS_MULTICLASS


def _artifact_any_channel_mask(usability_scores: object) -> np.ndarray:
    values = np.asarray(usability_scores.values)
    if values.size == 0:
        return np.array([], dtype=bool)
    return np.any(values != 0, axis=1)


def _overlay_usability_spans(
    ax: plt.Axes,
    usability_scores: object,
    *,
    t0_ns: float,
    mask: np.ndarray,
    color: str = ARTIFACT_SPAN_COLOR,
    alpha: float = 0.9,
    label: str | None = None,
) -> None:
    if mask.size == 0 or not np.any(mask):
        return

    mid_h = _time_axis_hours(usability_scores.timestamps, t0_ns=t0_ns)
    half_h = (USABILITY_EPOCH_NS / NS_PER_HOUR) / 2.0
    labeled = False
    for midpoint, is_marked in zip(mid_h, mask, strict=True):
        if not is_marked:
            continue
        ax.axvspan(
            float(midpoint) - half_h,
            float(midpoint) + half_h,
            color=color,
            alpha=alpha,
            linewidth=0,
            label=label if not labeled else None,
            zorder=0,
        )
        labeled = True


def _draw_hypnodensity(
    ax: plt.Axes,
    hypnodensity: object,
    *,
    t0_ns: float | None,
    duration_h: float | None,
    usability_scores: object | None,
) -> None:
    times_h = _time_axis_hours(hypnodensity.timestamps, t0_ns=t0_ns)
    probs = np.asarray(hypnodensity.values, dtype=np.float64)
    stage_names = [str(name) for name in hypnodensity.channel_names]

    if times_h.size == 0 or probs.size == 0:
        ax.set_title("Hypnodensity")
        ax.text(0.5, 0.5, "No hypnodensity data", ha="center", va="center", transform=ax.transAxes)
        return

    origin = float(hypnodensity.timestamps[0] if t0_ns is None else t0_ns)
    if usability_scores is not None:
        _overlay_usability_spans(
            ax,
            usability_scores,
            t0_ns=origin,
            mask=_artifact_any_channel_mask(usability_scores),
            label="Unusable",
        )

    order = _density_column_order(stage_names)
    name_to_idx = {name: idx for idx, name in enumerate(stage_names)}
    stack = probs[:, [name_to_idx[name] for name in order]]
    row_sums = np.clip(stack.sum(axis=1, keepdims=True), 1e-8, None)
    stack = stack / row_sums
    colors = [_stage_color(name) for name in order]

    ax.stackplot(
        times_h,
        stack.T,
        labels=order,
        colors=colors,
        alpha=0.92,
        lw=0,
        zorder=2,
    )
    ax.set_ylabel("Probability")
    ax.set_title("Hypnodensity", pad=28)
    ax.set_ylim(0, 1)
    _apply_shared_xlim(ax, duration_h)
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            borderaxespad=0.0,
            fontsize="small",
            frameon=False,
            ncol=len(legend_labels),
        )


def _draw_hypnogram(
    ax: plt.Axes,
    hypnogram: object,
    *,
    t0_ns: float | None,
    duration_h: float | None,
) -> None:
    labels = [str(label) for label in hypnogram.labels]
    if not labels:
        ax.set_title("Hypnogram")
        ax.text(0.5, 0.5, "No hypnogram data", ha="center", va="center", transform=ax.transAxes)
        return

    y_map = _stage_y_map(labels)
    epoch_h = hypnogram.period_length / NS_PER_HOUR
    origin_ns = float(hypnogram.onset if t0_ns is None else t0_ns)
    onset_h = (float(hypnogram.onset) - origin_ns) / NS_PER_HOUR
    times_h = onset_h + np.arange(len(labels), dtype=np.float64) * epoch_h

    # Colored bars + thin outline, matching wu-sleep example plots.
    for index, label in enumerate(labels):
        y = y_map[label]
        ax.broken_barh(
            [(float(times_h[index]), float(epoch_h))],
            (y - 0.4, 0.8),
            facecolors=_stage_color(label),
            edgecolors="none",
            alpha=0.95,
            zorder=1,
        )

    xs: list[float] = []
    ys: list[float] = []
    for index, label in enumerate(labels):
        y = y_map[label]
        start = float(times_h[index])
        xs.extend([start, start + float(epoch_h)])
        ys.extend([y, y])
    ax.plot(xs, ys, color="#222222", linewidth=0.35, solid_capstyle="butt", zorder=2)

    if duration_h is not None and duration_h > 0:
        _apply_shared_xlim(ax, duration_h)
    else:
        ax.set_xlim(times_h[0], times_h[-1] + epoch_h)
    ax.set_yticks(list(y_map.values()))
    ax.set_yticklabels(list(y_map.keys()))
    ax.set_ylim(len(y_map) - 0.5, -0.5)
    ax.set_title("Hypnogram")
    ax.grid(True, axis="x", alpha=0.3)
    ax.tick_params(axis="y", length=0)


def plot_hypnodensity(
    hypnodensity: object,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
    usability_scores: object | None = None,
) -> Figure:
    """Stacked area plot of fused sleep-stage probabilities over time."""
    fig = _figure(figsize=(12, 4))
    ax = fig.gca()
    _draw_hypnodensity(
        ax,
        hypnodensity,
        t0_ns=t0_ns,
        duration_h=duration_h,
        usability_scores=usability_scores,
    )
    ax.set_xlabel("Time (h)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
    return fig


def plot_hypnogram(
    hypnogram: object,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
) -> Figure:
    """Step plot of discrete sleep stages over time."""
    fig = _figure(figsize=(12, 3))
    ax = fig.gca()
    _draw_hypnogram(ax, hypnogram, t0_ns=t0_ns, duration_h=duration_h)
    ax.set_xlabel("Time (h)")
    fig.tight_layout()
    return fig


def plot_sleep_scoring(
    hypnodensity: object,
    hypnogram: object,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
    usability_scores: object | None = None,
) -> Figure:
    """Packed, time-aligned hypnodensity and hypnogram for sleep scoring."""
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1.0]},
    )
    _draw_hypnodensity(
        axes[0],
        hypnodensity,
        t0_ns=t0_ns,
        duration_h=duration_h,
        usability_scores=usability_scores,
    )
    _draw_hypnogram(axes[1], hypnogram, t0_ns=t0_ns, duration_h=duration_h)
    axes[1].set_xlabel("Time (h)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def _resolve_spectrogram_spec(spec: SpectrogramSpec | None) -> SpectrogramSpec:
    from nightwatch.config import SpectrogramSpec as Spec

    return spec if spec is not None else Spec()


def _compute_spectrogram(
    signal_data: np.ndarray,
    fs: float,
    *,
    spec: SpectrogramSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (frequencies_hz, times_s, power_db) or None if the signal is too short."""
    options = _resolve_spectrogram_spec(spec)
    nperseg = min(int(options.window_size_s * fs), signal_data.size)
    if nperseg < 2:
        return None
    noverlap = int(options.overlap * nperseg)
    frequencies, times, power = spectrogram(
        signal_data,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        scaling="density",
    )
    power_db = 10.0 * np.log10(power + np.finfo(float).eps)
    freq_mask = np.logical_and(
        frequencies >= options.min_frequency_hz,
        frequencies <= options.max_frequency_hz,
    )
    return frequencies[freq_mask], times, power_db[freq_mask, :]


def _draw_spectrogram(
    ax: plt.Axes,
    signal_data: np.ndarray,
    fs: float,
    *,
    duration_h: float | None,
    spec: SpectrogramSpec | None = None,
) -> None:
    options = _resolve_spectrogram_spec(spec)
    computed = _compute_spectrogram(signal_data, fs, spec=options)
    if computed is None:
        ax.text(0.5, 0.5, "Recording too short", ha="center", va="center", transform=ax.transAxes)
        return

    frequencies, times, power_db = computed
    extent = (
        times[0] / 3600.0,
        times[-1] / 3600.0,
        float(frequencies[0]) if frequencies.size else options.min_frequency_hz,
        float(frequencies[-1]) if frequencies.size else options.max_frequency_hz,
    )
    ax.imshow(
        power_db,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
    )
    ax.set_ylim(options.min_frequency_hz, options.max_frequency_hz)
    _apply_shared_xlim(ax, duration_h)


def plot_raw_traces(
    recording: object,
    channels: list[str],
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
    usability_scores: object | None = None,
) -> Figure:
    """Stacked multi-channel raw traces (PSG-style). No spectrogram."""
    n = max(1, len(channels))
    fig, axes = plt.subplots(n, 1, figsize=(12, max(2.5, 1.8 * n)), sharex=True, squeeze=False)
    origin = float(recording.timestamps[0] if t0_ns is None else t0_ns)
    times_h = _time_axis_hours(recording.timestamps, t0_ns=origin)

    for ax, channel in zip(axes.ravel(), channels, strict=False):
        if channel not in recording.channel_index_map:
            ax.text(
                0.5,
                0.5,
                f"Channel {channel!r} unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        idx = recording.channel_index_map[channel]
        signal = np.asarray(recording.values[:, idx]).squeeze()
        plot_times, plot_signal = _downsample_series(times_h, signal)
        if usability_scores is not None:
            _overlay_usability_spans(
                ax,
                usability_scores,
                t0_ns=origin,
                mask=_artifact_any_channel_mask(usability_scores),
                alpha=0.35,
            )
        ax.plot(plot_times, plot_signal, color="black", linewidth=0.4, alpha=0.85)
        ax.set_ylabel(channel, fontsize=9)
        ax.grid(True, axis="x", alpha=0.25)
        _apply_shared_xlim(ax, duration_h)

    axes.ravel()[-1].set_xlabel("Time (h)")
    fig.suptitle("Raw traces", fontsize=12, y=1.01)
    fig.tight_layout()
    return fig


def plot_spectrogram(
    recording: object,
    channel: str,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
    spec: SpectrogramSpec | None = None,
) -> Figure:
    """Spectrogram for a single channel."""
    fig = _figure(figsize=(12, 3.5))
    ax = fig.gca()
    if channel not in recording.channel_index_map or recording.sample_rate is None:
        ax.text(
            0.5,
            0.5,
            f"Channel {channel!r} unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        fig.tight_layout()
        return fig

    idx = recording.channel_index_map[channel]
    signal = np.asarray(recording.values[:, idx]).squeeze()
    _draw_spectrogram(
        ax,
        signal,
        float(recording.sample_rate),
        duration_h=duration_h,
        spec=spec,
    )
    ax.set_ylabel("Hz")
    ax.set_xlabel("Time (h)")
    ax.set_title(f"Spectrogram — {channel}")
    fig.tight_layout()
    return fig


def plot_artifact_timeline(
    usability_scores: object,
    model_key: str,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
) -> Figure:
    """Compact per-channel artifact label step plot."""
    channel_names = list(usability_scores.channel_names)
    n = max(1, len(channel_names))
    fig, axes = plt.subplots(n, 1, figsize=(12, max(2.0, 1.4 * n)), sharex=True, squeeze=False)
    origin = float(usability_scores.timestamps[0] if t0_ns is None else t0_ns)
    art_times = _time_axis_hours(usability_scores.timestamps, t0_ns=origin)
    label_map = _usability_label_map(model_key)

    for ax, channel, col in zip(
        axes.ravel(),
        channel_names,
        range(len(channel_names)),
        strict=False,
    ):
        art_labels = usability_scores.values[:, col].astype(int)
        if art_times.size:
            ax.step(art_times, art_labels, where="mid", color="steelblue", linewidth=1.2)
        ax.set_yticks(sorted(label_map))
        ax.set_yticklabels([label_map[i] for i in sorted(label_map)], fontsize="small")
        ax.set_ylabel(str(channel), fontsize=9)
        ax.grid(True, axis="x", alpha=0.3)
        _apply_shared_xlim(ax, duration_h)

    axes.ravel()[-1].set_xlabel("Time (h)")
    fig.suptitle("Artifacts", fontsize=12, y=1.01)
    fig.tight_layout()
    return fig


ZOOM_PAD_S = 0.5
MAX_ZOOM_PANELS_PER_EDGE = 8
ZOOM_GRID_COLS = 2
EEG_LEFT_COLOR = "#2563eb"
EEG_RIGHT_COLOR = "#ea580c"
MATCH_HIGHLIGHT_COLOR = "#dc2626"
ZOOM_FACE_COLOR = "#f8fafc"


def _edge_plot_window(edge: EdgeEyeMovementResult) -> object:
    """Prefer bandpass-filtered EOG when detection ran with preprocess=True."""
    processed = getattr(edge, "processed", None)
    return processed if processed is not None else edge.window


def _edge_channel_signals(
    edge: EdgeEyeMovementResult,
    left_channel: str,
    right_channel: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    window = _edge_plot_window(edge)
    if window.sample_rate is None or window.n_samples == 0:
        return None
    if left_channel not in window.channel_index_map or right_channel not in window.channel_index_map:
        return None
    # Align event onsets to the raw window clock even when plotting processed.
    origin_ns = float(edge.window.timestamps[0])
    times_s = (window.timestamps.astype(np.float64) - origin_ns) / 1e9
    left = np.asarray(window.values[:, window.channel_index_map[left_channel]]).squeeze()
    right = np.asarray(window.values[:, window.channel_index_map[right_channel]]).squeeze()
    return times_s, left, right


def _trace_legend(ax: plt.Axes) -> None:
    """Horizontal legend above the axes — same placement as sleep / spectrogram."""
    handles, legend_labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0,
        fontsize="small",
        frameon=False,
        ncol=len(legend_labels),
    )


def _signal_ylim(*series: np.ndarray, margin: float = 0.12) -> tuple[float, float]:
    data = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in series if s.size])
    if data.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(data, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(data))
        hi = float(np.max(data))
        if hi <= lo:
            return lo - 1.0, hi + 1.0
    pad = (hi - lo) * margin
    return float(lo - pad), float(hi + pad)


def _style_trace_axis(ax: plt.Axes, *, zoom: bool = False) -> None:
    ax.set_facecolor(ZOOM_FACE_COLOR if zoom else "white")
    ax.grid(True, axis="both", alpha=0.25, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)
    ax.tick_params(labelsize=8, colors="#475569")


def _draw_eeg_overlay(
    ax: plt.Axes,
    times_s: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    left_channel: str,
    right_channel: str,
    downsample: bool,
) -> None:
    if downsample:
        plot_times, plot_left = _downsample_series(times_s, left)
        _, plot_right = _downsample_series(times_s, right)
        lw = 0.55
    else:
        plot_times, plot_left, plot_right = times_s, left, right
        lw = 1.15
    ax.plot(plot_times, plot_left, color=EEG_LEFT_COLOR, linewidth=lw, alpha=0.95, label=left_channel)
    ax.plot(plot_times, plot_right, color=EEG_RIGHT_COLOR, linewidth=lw, alpha=0.95, label=right_channel)


def _overlay_events(
    ax: plt.Axes,
    events: list[Event],
    window_start_ns: int,
    *,
    color: str,
    label: str | None = None,
    alpha: float = 0.22,
) -> None:
    if not events:
        return
    labeled = False
    for event in events:
        start_s = (event.onset - window_start_ns) / 1e9
        end_s = start_s + event.duration / 1e9
        ax.axvspan(
            start_s,
            end_s,
            color=color,
            alpha=alpha,
            linewidth=0,
            label=label if (label and not labeled) else None,
            zorder=0,
        )
        labeled = True


def _zoom_limits_for_event(
    event: Event,
    window_start_ns: int,
    window_duration_s: float,
    *,
    pad_s: float = ZOOM_PAD_S,
) -> tuple[float, float]:
    start_s = (event.onset - window_start_ns) / 1e9
    end_s = start_s + event.duration / 1e9
    return max(0.0, start_s - pad_s), min(window_duration_s, end_s + pad_s)


def _plot_edge_overview(
    ax: plt.Axes,
    edge: EdgeEyeMovementResult,
    *,
    left_channel: str,
    right_channel: str,
    section_title: str,
) -> None:
    signals = _edge_channel_signals(edge, left_channel, right_channel)
    ax.set_title(section_title, fontsize=11, fontweight="bold", color="#0f172a", pad=28)
    if signals is None:
        ax.text(0.5, 0.5, "No window data", ha="center", va="center", transform=ax.transAxes)
        _style_trace_axis(ax)
        return

    times_s, left, right = signals
    _draw_eeg_overlay(
        ax,
        times_s,
        left,
        right,
        left_channel=left_channel,
        right_channel=right_channel,
        downsample=True,
    )
    window_start_ns = int(edge.window.timestamps[0])
    _overlay_events(
        ax,
        edge.sequences,
        window_start_ns,
        color=MATCH_HIGHLIGHT_COLOR,
        label="Matched",
        alpha=0.2,
    )

    for index, event in enumerate(edge.sequences[:MAX_ZOOM_PANELS_PER_EDGE], start=1):
        onset_s = (event.onset - window_start_ns) / 1e9
        ax.axvline(onset_s, color=MATCH_HIGHLIGHT_COLOR, linewidth=0.9, alpha=0.7, zorder=3)
        ymax = ax.get_ylim()[1]
        ax.text(
            onset_s,
            ymax,
            str(index),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=MATCH_HIGHLIGHT_COLOR,
            clip_on=False,
        )

    ax.set_ylabel("µV", fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=9)
    _style_trace_axis(ax, zoom=False)
    _trace_legend(ax)


def _plot_sequence_zoom(
    ax: plt.Axes,
    edge: EdgeEyeMovementResult,
    event: Event,
    *,
    index: int,
    left_channel: str,
    right_channel: str,
    ylim: tuple[float, float] | None,
) -> None:
    signals = _edge_channel_signals(edge, left_channel, right_channel)
    label = str(event.label) if event.label is not None else "?"
    if signals is None:
        ax.set_title(f"{index}. {label}", fontsize=10)
        ax.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=ax.transAxes)
        _style_trace_axis(ax, zoom=True)
        return

    times_s, left, right = signals
    window_start_ns = int(edge.window.timestamps[0])
    window_duration_s = edge.window.duration.total_seconds()
    x0, x1 = _zoom_limits_for_event(event, window_start_ns, window_duration_s)
    mask = (times_s >= x0) & (times_s <= x1)
    onset_s = (event.onset - window_start_ns) / 1e9
    end_s = onset_s + event.duration / 1e9
    duration_ms = event.duration / 1e6

    _draw_eeg_overlay(
        ax,
        times_s[mask],
        left[mask],
        right[mask],
        left_channel=left_channel,
        right_channel=right_channel,
        downsample=False,
    )
    ax.axvspan(onset_s, end_s, color=MATCH_HIGHLIGHT_COLOR, alpha=0.16, linewidth=0, zorder=0)
    ax.axvline(onset_s, color=MATCH_HIGHLIGHT_COLOR, linewidth=1.0, alpha=0.85, zorder=3)
    ax.axvline(end_s, color=MATCH_HIGHLIGHT_COLOR, linewidth=1.0, alpha=0.55, linestyle="--", zorder=3)

    ax.set_xlim(x0, x1)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_title(
        f"{index}.  {label}",
        fontsize=10,
        fontweight="bold",
        color="#0f172a",
        pad=6,
    )
    ax.text(
        0.99,
        0.96,
        f"@{onset_s:.2f}s · {duration_ms:.0f} ms",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#64748b",
    )
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("µV", fontsize=8)
    _style_trace_axis(ax, zoom=True)


def _add_edge_section(
    fig: Figure,
    outer: object,
    edge: EdgeEyeMovementResult,
    *,
    section_title: str,
    left_channel: str,
    right_channel: str,
) -> None:
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    sequences = list(edge.sequences[:MAX_ZOOM_PANELS_PER_EDGE])
    n_zooms = len(sequences)

    if n_zooms == 0:
        overview_ax = fig.add_subplot(outer)
        _plot_edge_overview(
            overview_ax,
            edge,
            left_channel=left_channel,
            right_channel=right_channel,
            section_title=section_title,
        )
        return

    zoom_rows = int(np.ceil(n_zooms / ZOOM_GRID_COLS))
    section = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer,
        height_ratios=[1.45, zoom_rows],
        hspace=0.38,
    )
    overview_ax = fig.add_subplot(section[0])
    _plot_edge_overview(
        overview_ax,
        edge,
        left_channel=left_channel,
        right_channel=right_channel,
        section_title=section_title,
    )

    signals = _edge_channel_signals(edge, left_channel, right_channel)
    shared_ylim: tuple[float, float] | None = None
    if signals is not None:
        times_s, left, right = signals
        window_start_ns = int(edge.window.timestamps[0])
        window_duration_s = edge.window.duration.total_seconds()
        chunks: list[np.ndarray] = []
        for event in sequences:
            x0, x1 = _zoom_limits_for_event(event, window_start_ns, window_duration_s)
            mask = (times_s >= x0) & (times_s <= x1)
            chunks.extend([left[mask], right[mask]])
        shared_ylim = _signal_ylim(*chunks)

    zoom_grid = GridSpecFromSubplotSpec(
        zoom_rows,
        ZOOM_GRID_COLS,
        subplot_spec=section[1],
        wspace=0.28,
        hspace=0.5,
    )
    for index, event in enumerate(sequences, start=1):
        row, col = divmod(index - 1, ZOOM_GRID_COLS)
        ax = fig.add_subplot(zoom_grid[row, col])
        _plot_sequence_zoom(
            ax,
            edge,
            event,
            index=index,
            left_channel=left_channel,
            right_channel=right_channel,
            ylim=shared_ylim,
        )

    for filler in range(n_zooms, zoom_rows * ZOOM_GRID_COLS):
        row, col = divmod(filler, ZOOM_GRID_COLS)
        ax = fig.add_subplot(zoom_grid[row, col])
        ax.set_visible(False)


def plot_eye_movements(
    edge_start: EdgeEyeMovementResult,
    edge_end: EdgeEyeMovementResult,
    *,
    left_channel: str,
    right_channel: str,
) -> Figure:
    """Eye-movement block: edge overviews with a card grid of zoomed matches."""
    from matplotlib.gridspec import GridSpec

    n_start = min(len(edge_start.sequences), MAX_ZOOM_PANELS_PER_EDGE)
    n_end = min(len(edge_end.sequences), MAX_ZOOM_PANELS_PER_EDGE)
    start_zoom_rows = int(np.ceil(n_start / ZOOM_GRID_COLS)) if n_start else 0
    end_zoom_rows = int(np.ceil(n_end / ZOOM_GRID_COLS)) if n_end else 0
    start_weight = 1.6 + 1.05 * start_zoom_rows
    end_weight = 1.6 + 1.05 * end_zoom_rows
    fig_h = 2.4 * start_weight + 2.4 * end_weight

    fig = plt.figure(figsize=(12.5, max(6.5, fig_h)))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[start_weight, end_weight], hspace=0.3)

    _add_edge_section(
        fig,
        outer[0],
        edge_start,
        section_title="Start of recording",
        left_channel=left_channel,
        right_channel=right_channel,
    )
    _add_edge_section(
        fig,
        outer[1],
        edge_end,
        section_title="End of recording",
        left_channel=left_channel,
        right_channel=right_channel,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.05)
    return fig


def build_plots(result: AnalysisResult) -> dict[str, Figure]:
    """Build enabled view figures from an analysis result.

    Full-recording views share the recording time axis. Windowed views use the
    plotted slice span so the axis matches the selected window. Keys are view ids
    (with channel suffixes for spectrograms).
    """
    plots: dict[str, Figure] = {}
    usability_for_overlay = result.usability_scores

    for view_id, view_result in result.views.items():
        view = view_result.view
        t0_ns, duration_h = _view_plot_time_span(view_result, result.recording)
        if view.kind == "raw" and view_result.recording_slice is not None:
            plots[view_id] = plot_raw_traces(
                view_result.recording_slice,
                list(view.channels),
                t0_ns=t0_ns,
                duration_h=duration_h,
                usability_scores=usability_for_overlay,
            )
        elif view.kind == "spectrogram" and view_result.recording_slice is not None:
            for channel in view.channels:
                plots[f"{view_id}_{channel}"] = plot_spectrogram(
                    view_result.recording_slice,
                    channel,
                    t0_ns=t0_ns,
                    duration_h=duration_h,
                    spec=view.spectrogram,
                )
        elif view.kind == "artifacts" and view_result.usability_scores is not None:
            plots[view_id] = plot_artifact_timeline(
                view_result.usability_scores,
                view.usability_model or "lite",
                t0_ns=t0_ns,
                duration_h=duration_h,
            )
        elif (
            view.kind == "sleep"
            and view_result.hypnodensity is not None
            and view_result.hypnogram is not None
        ):
            plots[view_id] = plot_sleep_scoring(
                view_result.hypnodensity,
                view_result.hypnogram,
                t0_ns=t0_ns,
                duration_h=duration_h,
                usability_scores=usability_for_overlay,
            )
        elif view.kind == "eye_movement" and view_result.eye_movements:
            edges = {e.edge: e for e in view_result.eye_movements}
            left = view.channels[0]
            right = view.channels[1] if len(view.channels) > 1 else view.channels[0]
            if "start" in edges and "end" in edges:
                plots[view_id] = plot_eye_movements(
                    edges["start"],
                    edges["end"],
                    left_channel=left,
                    right_channel=right,
                )
            else:
                only = view_result.eye_movements[0]
                fig = _figure(figsize=(12, 3.6))
                _plot_edge_overview(
                    fig.gca(),
                    only,
                    left_channel=left,
                    right_channel=right,
                    section_title="Selected window",
                )
                fig.tight_layout()
                plots[view_id] = fig

    return plots


def _plotly_layout(*, x_title: str = "Time (h)", height: int | None = None) -> dict:
    """Shared Plotly layout. Titles are omitted — Streamlit renders section headings."""
    layout: dict = {
        "title": {"text": ""},
        "margin": {"l": 60, "r": 20, "t": 28, "b": 40},
        "hovermode": "x unified",
        "xaxis": {"title": x_title, "rangeslider": {"visible": False}},
        "template": "plotly_white",
    }
    if height is not None:
        layout["height"] = height
    return layout


def plotly_raw_traces(
    recording: object,
    channels: list[str],
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
    x_range: tuple[float, float] | None = None,
    max_points: int = MAX_SIGNAL_PLOT_POINTS,
) -> object:
    """Interactive stacked raw traces.

    Overview traces are stride-downsampled for performance. Pass ``x_range``
    (hours) to reload only that window — short spans stay at native rate.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n = max(1, len(channels))
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.03)
    origin = float(recording.timestamps[0] if t0_ns is None else t0_ns)
    times_h = _time_axis_hours(recording.timestamps, t0_ns=origin)
    mask = _mask_time_range(times_h, x_range)

    for row, channel in enumerate(channels, start=1):
        if channel not in recording.channel_index_map:
            continue
        idx = recording.channel_index_map[channel]
        signal = np.asarray(recording.values[:, idx]).squeeze()
        plot_times, plot_signal = _downsample_series(
            times_h[mask], signal[mask], max_points=max_points
        )
        fig.add_trace(
            go.Scattergl(
                x=plot_times,
                y=plot_signal,
                mode="lines",
                name=channel,
                line={"width": 0.7 if x_range is None else 1.1, "color": "#111111"},
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text=channel, row=row, col=1)

    if x_range is not None:
        fig.update_xaxes(range=[float(x_range[0]), float(x_range[1])])
    elif duration_h is not None and duration_h > 0:
        fig.update_xaxes(range=[0.0, duration_h])
    fig.update_layout(
        **_plotly_layout(height=max(280, 160 * n)),
        showlegend=False,
        dragmode="select",
    )
    fig.update_xaxes(title_text="Time (h)", row=n, col=1)
    return fig


def plotly_spectrogram(
    recording: object,
    channel: str,
    *,
    duration_h: float | None = None,
    spec: SpectrogramSpec | None = None,
) -> object:
    """Interactive spectrogram heatmap."""
    import plotly.graph_objects as go

    options = _resolve_spectrogram_spec(spec)
    fig = go.Figure()
    if channel not in recording.channel_index_map or recording.sample_rate is None:
        fig.update_layout(**_plotly_layout())
        return fig

    idx = recording.channel_index_map[channel]
    signal = np.asarray(recording.values[:, idx]).squeeze()
    computed = _compute_spectrogram(signal, float(recording.sample_rate), spec=options)
    if computed is None:
        fig.update_layout(**_plotly_layout())
        return fig

    frequencies, times, power_db = computed
    fig.add_trace(
        go.Heatmap(
            x=times / 3600.0,
            y=frequencies,
            z=power_db,
            colorscale="RdBu_r",
            # Same placement as sleep legends: y=1.08, tight above the plot.
            colorbar={
                "title": {"text": "dB", "side": "right", "font": {"size": 12}},
                "orientation": "h",
                "thickness": 12,
                "len": 0.4,
                "x": 0.0,
                "xanchor": "left",
                "y": 1.08,
                "yanchor": "bottom",
                "ticklabelposition": "outside top",
                "tickfont": {"size": 11},
                "outlinewidth": 0,
                "xpad": 0,
                "ypad": 0,
                "bgcolor": "rgba(255,255,255,0)",
            },
            hovertemplate="t=%{x:.3f} h<br>f=%{y:.1f} Hz<br>%{z:.1f} dB<extra></extra>",
        )
    )
    x_range = [0.0, duration_h] if duration_h and duration_h > 0 else None
    layout = _plotly_layout(height=360)
    layout["margin"] = {**layout["margin"], "t": 56}
    fig.update_layout(
        **layout,
        yaxis_title="Hz",
        yaxis_range=[options.min_frequency_hz, options.max_frequency_hz],
        xaxis_range=x_range,
    )
    return fig


def plotly_artifact_timeline(
    usability_scores: object,
    model_key: str,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
) -> object:
    """Interactive artifact label step plot."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    channel_names = list(usability_scores.channel_names)
    n = max(1, len(channel_names))
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    origin = float(usability_scores.timestamps[0] if t0_ns is None else t0_ns)
    art_times = _time_axis_hours(usability_scores.timestamps, t0_ns=origin)
    label_map = _usability_label_map(model_key)

    for row, channel in enumerate(channel_names, start=1):
        col = row - 1
        labels = usability_scores.values[:, col].astype(int)
        fig.add_trace(
            go.Scattergl(
                x=art_times,
                y=labels,
                mode="lines",
                name=str(channel),
                line={"shape": "hv", "width": 1.4, "color": "steelblue"},
            ),
            row=row,
            col=1,
        )
        tickvals = sorted(label_map)
        fig.update_yaxes(
            title_text=str(channel),
            tickmode="array",
            tickvals=tickvals,
            ticktext=[label_map[i] for i in tickvals],
            row=row,
            col=1,
        )

    if duration_h is not None and duration_h > 0:
        fig.update_xaxes(range=[0.0, duration_h])
    fig.update_layout(
        **_plotly_layout(height=max(260, 140 * n)),
        showlegend=False,
    )
    fig.update_xaxes(title_text="Time (h)", row=n, col=1)
    return fig


def plotly_sleep_scoring(
    hypnodensity: object,
    hypnogram: object,
    *,
    t0_ns: float | None = None,
    duration_h: float | None = None,
) -> object:
    """Interactive hypnodensity + hypnogram."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.58, 0.42],
        vertical_spacing=0.06,
    )
    origin = float(hypnodensity.timestamps[0] if t0_ns is None else t0_ns)
    times_h = _time_axis_hours(hypnodensity.timestamps, t0_ns=origin)
    probs = np.asarray(hypnodensity.values, dtype=np.float64)
    stage_names = [str(name) for name in hypnodensity.channel_names]
    if times_h.size and probs.size:
        order = _density_column_order(stage_names)
        name_to_idx = {name: idx for idx, name in enumerate(stage_names)}
        stack = probs[:, [name_to_idx[name] for name in order]]
        row_sums = np.clip(stack.sum(axis=1, keepdims=True), 1e-8, None)
        stack = stack / row_sums
        cum = np.zeros(stack.shape[0], dtype=np.float64)
        for i, name in enumerate(order):
            upper = cum + stack[:, i]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([times_h, times_h[::-1]]),
                    y=np.concatenate([upper, cum[::-1]]),
                    fill="toself",
                    name=name,
                    line={"width": 0},
                    fillcolor=_stage_color(name),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
            cum = upper

    labels = [str(label) for label in hypnogram.labels]
    if labels:
        y_map = _stage_y_map(labels)
        epoch_h = hypnogram.period_length / NS_PER_HOUR
        onset_h = (float(hypnogram.onset) - origin) / NS_PER_HOUR
        times = onset_h + np.arange(len(labels), dtype=np.float64) * epoch_h
        ys = [y_map[label] for label in labels]
        fig.add_trace(
            go.Scattergl(
                x=times,
                y=ys,
                mode="lines",
                name="Hypnogram",
                line={"shape": "hv", "width": 1.5, "color": "#222222"},
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(
            tickmode="array",
            tickvals=list(y_map.values()),
            ticktext=list(y_map.keys()),
            autorange="reversed",
            row=2,
            col=1,
        )

    if duration_h is not None and duration_h > 0:
        fig.update_xaxes(range=[0.0, duration_h])
    fig.update_layout(
        **_plotly_layout(height=520),
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    fig.update_yaxes(title_text="Probability", range=[0, 1], row=1, col=1)
    fig.update_xaxes(title_text="Time (h)", row=2, col=1)
    return fig


def _plotly_eye_legend() -> dict:
    """Match sleep / spectrogram: horizontal legend tight above the plot."""
    return {"orientation": "h", "y": 1.08, "x": 0}


def _plotly_add_eye_window(
    fig: object,
    edge: object,
    *,
    row: int,
    left_channel: str,
    right_channel: str,
    legend: bool,
    name_suffix: str = "",
    x_range: tuple[float, float] | None = None,
    max_points: int = 20_000,
) -> None:
    import plotly.graph_objects as go

    raw_window = edge.window
    window = _edge_plot_window(edge)
    if window.sample_rate is None or window.n_samples == 0:
        return
    origin_ns = float(raw_window.timestamps[0])
    times_s = (window.timestamps.astype(np.float64) - origin_ns) / 1e9
    mask = _mask_time_range(times_s, x_range)
    for channel, color in (
        (left_channel, "#2563eb"),
        (right_channel, "#ea580c"),
    ):
        if channel not in window.channel_index_map:
            continue
        idx = window.channel_index_map[channel]
        signal = np.asarray(window.values[:, idx]).squeeze()
        t_plot, y_plot = _downsample_series(
            times_s[mask], signal[mask], max_points=max_points
        )
        name = f"{channel}{name_suffix}" if name_suffix else channel
        fig.add_trace(
            go.Scattergl(
                x=t_plot,
                y=y_plot,
                mode="lines",
                name=name,
                line={"width": 0.8 if x_range is None else 1.2, "color": color},
                showlegend=legend,
            ),
            row=row,
            col=1,
        )
    matched_labeled = False
    for event in getattr(edge, "sequences", []) or []:
        start_s = (event.onset - int(raw_window.timestamps[0])) / 1e9
        end_s = start_s + event.duration / 1e9
        fig.add_vrect(
            x0=start_s,
            x1=end_s,
            fillcolor="rgba(220,38,38,0.22)",
            line_width=0,
            row=row,
            col=1,
        )
        if legend and not matched_labeled:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name="Matched",
                    marker={"color": "rgba(220,38,38,0.55)", "size": 10, "symbol": "square"},
                    showlegend=True,
                ),
                row=row,
                col=1,
            )
            matched_labeled = True
    fig.update_xaxes(title_text="Time (s)", row=row, col=1)
    fig.update_yaxes(title_text="µV", row=row, col=1)


def plotly_eye_movement_window(
    edge: object,
    *,
    left_channel: str,
    right_channel: str,
    title: str = "Selected window",
    x_range: tuple[float, float] | None = None,
    max_points: int = 20_000,
) -> object:
    """Interactive selected-window eye-movement plot with highlighted detections."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=1, subplot_titles=(title,))
    _plotly_add_eye_window(
        fig,
        edge,
        row=1,
        left_channel=left_channel,
        right_channel=right_channel,
        legend=True,
        x_range=x_range,
        max_points=max_points,
    )
    if x_range is not None:
        fig.update_xaxes(range=[float(x_range[0]), float(x_range[1])], row=1, col=1)
    layout = _plotly_layout(x_title="", height=360)
    layout["margin"] = {**layout["margin"], "t": 56}
    fig.update_layout(**layout, legend=_plotly_eye_legend(), dragmode="select")
    return fig


def plotly_eye_movement_detail(
    edge: EdgeEyeMovementResult,
    event_index: int,
    *,
    left_channel: str,
    right_channel: str,
) -> object:
    """Full-rate zoom around one matched eye-movement sequence."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    event = edge.sequences[event_index]
    label = str(event.label) if event.label is not None else "?"
    window_start_ns = int(edge.window.timestamps[0]) if edge.window.n_samples else 0
    onset_s = (event.onset - window_start_ns) / 1e9
    end_s = onset_s + event.duration / 1e9
    duration_ms = event.duration / 1e6
    title = f"#{event_index + 1}  {label}  ·  @{onset_s:.2f}s · {duration_ms:.0f} ms"
    fig = make_subplots(rows=1, cols=1, subplot_titles=(title,))

    signals = _edge_channel_signals(edge, left_channel, right_channel)
    if signals is None:
        layout = _plotly_layout(x_title="Time (s)", height=320)
        layout["margin"] = {**layout["margin"], "t": 56}
        fig.update_layout(**layout)
        return fig

    times_s, left, right = signals
    window_duration_s = edge.window.duration.total_seconds()
    x0, x1 = _zoom_limits_for_event(event, window_start_ns, window_duration_s)
    mask = (times_s >= x0) & (times_s <= x1)

    for signal, channel, color in (
        (left[mask], left_channel, "#2563eb"),
        (right[mask], right_channel, "#ea580c"),
    ):
        fig.add_trace(
            go.Scattergl(
                x=times_s[mask],
                y=signal,
                mode="lines",
                name=channel,
                line={"width": 1.2, "color": color},
            ),
            row=1,
            col=1,
        )
    fig.add_vrect(
        x0=onset_s,
        x1=end_s,
        fillcolor="rgba(220,38,38,0.16)",
        line_width=0,
        row=1,
        col=1,
    )
    fig.add_vline(x=onset_s, line={"color": MATCH_HIGHLIGHT_COLOR, "width": 1.2}, row=1, col=1)
    fig.add_vline(
        x=end_s,
        line={"color": MATCH_HIGHLIGHT_COLOR, "width": 1.0, "dash": "dash"},
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Time (s)", range=[x0, x1], row=1, col=1)
    fig.update_yaxes(title_text="µV", row=1, col=1)
    layout = _plotly_layout(x_title="", height=320)
    layout["margin"] = {**layout["margin"], "t": 56}
    fig.update_layout(**layout, legend=_plotly_eye_legend())
    return fig


def plotly_eye_movements(
    start: object,
    end: object,
    *,
    left_channel: str,
    right_channel: str,
) -> object:
    """Interactive dual-window eye-movement overview (start/end of recording)."""
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        subplot_titles=("Start of recording", "End of recording"),
        vertical_spacing=0.14,
    )
    _plotly_add_eye_window(
        fig,
        start,
        row=1,
        left_channel=left_channel,
        right_channel=right_channel,
        legend=True,
    )
    _plotly_add_eye_window(
        fig,
        end,
        row=2,
        left_channel=left_channel,
        right_channel=right_channel,
        legend=False,
        name_suffix=" (end)",
    )
    layout = _plotly_layout(x_title="", height=520)
    layout["margin"] = {**layout["margin"], "t": 56}
    fig.update_layout(**layout, legend=_plotly_eye_legend())
    return fig


def build_plotly_plots(result: AnalysisResult) -> dict[str, object]:
    """Build interactive Plotly figures for the Streamlit UI.

    Uses the same per-view time span rules as :func:`build_plots`.
    """
    plots: dict[str, object] = {}
    for view_id, view_result in result.views.items():
        view = view_result.view
        t0_ns, duration_h = _view_plot_time_span(view_result, result.recording)
        if view.kind == "raw" and view_result.recording_slice is not None:
            plots[view_id] = plotly_raw_traces(
                view_result.recording_slice,
                list(view.channels),
                t0_ns=t0_ns,
                duration_h=duration_h,
            )
        elif view.kind == "spectrogram" and view_result.recording_slice is not None:
            for channel in view.channels:
                plots[f"{view_id}_{channel}"] = plotly_spectrogram(
                    view_result.recording_slice,
                    channel,
                    duration_h=duration_h,
                    spec=view.spectrogram,
                )
        elif view.kind == "artifacts" and view_result.usability_scores is not None:
            plots[view_id] = plotly_artifact_timeline(
                view_result.usability_scores,
                view.usability_model or "lite",
                t0_ns=t0_ns,
                duration_h=duration_h,
            )
        elif (
            view.kind == "sleep"
            and view_result.hypnodensity is not None
            and view_result.hypnogram is not None
        ):
            plots[view_id] = plotly_sleep_scoring(
                view_result.hypnodensity,
                view_result.hypnogram,
                t0_ns=t0_ns,
                duration_h=duration_h,
            )
        elif view.kind == "eye_movement" and view_result.eye_movements:
            edges = {e.edge: e for e in view_result.eye_movements}
            left = view.channels[0]
            right = view.channels[1] if len(view.channels) > 1 else view.channels[0]
            if "start" in edges and "end" in edges:
                plots[view_id] = plotly_eye_movements(
                    edges["start"],
                    edges["end"],
                    left_channel=left,
                    right_channel=right,
                )
            else:
                plots[view_id] = plotly_eye_movement_window(
                    view_result.eye_movements[0],
                    left_channel=left,
                    right_channel=right,
                    title="Selected window",
                )
    return plots
