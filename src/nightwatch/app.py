"""Streamlit UI entry point.

Run with::

    streamlit run nightwatch.app
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import streamlit as st

from nightwatch import __version__
from nightwatch.config import (
    DEFAULT_EYE_MOVEMENT_PATTERN,
    DEFAULT_WU_SLEEP_MODEL,
    SLEEP_MODELS,
    AnalysisConfig,
    EyeMovementSpec,
    PreprocessSpec,
    RecordingFormat,
    SpectrogramSpec,
    ViewKind,
    ViewSpec,
    WindowSpec,
    default_accel_channels,
    sleep_model_label,
)
from nightwatch.load import LoadedRecording, RecordingInfo, inspect_recording, load_recording
from nightwatch.metrics import compute_metrics
from nightwatch.pipeline import AnalysisResult, EdgeEyeMovementResult, get_cached_model_path, run_analysis
from nightwatch.plots import (
    build_plotly_plots,
    build_plots,
    parse_plotly_box_x_range,
    plotly_eye_movement_detail,
    plotly_eye_movement_window,
    plotly_raw_traces,
)
from nightwatch.report import plot_display_order, plot_title, render

UsabilityModel = Literal["lite", "lite_binary"]
SELECT_OPTION = "(select)"


def _pct(value: object, decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}%"


def _fmt(value: object, decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}"


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _run_osascript(script: str) -> str | None:
    import subprocess

    completed = subprocess.run(
        ["osascript", "-e", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    selected = completed.stdout.strip()
    return selected or None


def _pick_directory_macos(*, title: str) -> str | None:
    prompt = _escape_applescript(title)
    return _run_osascript(f'POSIX path of (choose folder with prompt "{prompt}")')


def _pick_file_macos(*, title: str) -> str | None:
    prompt = _escape_applescript(title)
    return _run_osascript(f'POSIX path of (choose file with prompt "{prompt}")')


def _pick_path_via_tkinter_subprocess(
    *,
    kind: Literal["dir", "file"],
    title: str,
    initial: str | None = None,
    filetypes: list[tuple[str, str]] | None = None,
) -> str | None:
    import subprocess
    import sys

    initial_repr = repr(initial)
    title_repr = repr(title)
    if kind == "dir":
        picker = (
            "selected = filedialog.askdirectory("
            f"title={title_repr}, initialdir={initial_repr} or None)"
        )
    else:
        types = filetypes or [("All files", "*.*")]
        types_repr = repr(types)
        picker = (
            "selected = filedialog.askopenfilename("
            f"title={title_repr}, initialdir={initial_repr} or None, "
            f"filetypes={types_repr})"
        )

    script = "\n".join(
        [
            "import tkinter as tk",
            "from tkinter import filedialog",
            "root = tk.Tk()",
            "root.withdraw()",
            "try:",
            '    root.attributes("-topmost", True)',
            "except tk.TclError:",
            "    pass",
            picker,
            "root.destroy()",
            "print(selected or '')",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    selected = completed.stdout.strip()
    return selected or None


def _pick_directory(*, title: str = "Select recording folder") -> str | None:
    import sys

    if sys.platform == "darwin":
        return _pick_directory_macos(title=title)
    initial = st.session_state.get("recording_path") or None
    return _pick_path_via_tkinter_subprocess(kind="dir", title=title, initial=initial)


def _pick_data_file(*, title: str = "Select recording file") -> str | None:
    import sys

    st.session_state.pop("recording_path_error", None)
    if sys.platform == "darwin":
        selected = _pick_file_macos(title=title)
    else:
        current = st.session_state.get("recording_path") or ""
        initial_dir = str(Path(current).expanduser().parent) if current else None
        selected = _pick_path_via_tkinter_subprocess(
            kind="file",
            title=title,
            initial=initial_dir,
            filetypes=[
                ("EDF", "*.edf"),
                ("BDF", "*.bdf"),
                ("CSV", "*.csv"),
                ("All files", "*.*"),
            ],
        )
    return selected


def _path_input_with_browse(
    *,
    label: str,
    state_key: str,
    browse_label: str,
    pick: Callable[[], str | None],
    help_text: str,
) -> str:
    def _on_browse() -> None:
        selected = pick()
        if selected:
            st.session_state[state_key] = selected

    try:
        cols = st.sidebar.columns([1, 0.42], gap="small", vertical_alignment="bottom")
    except TypeError:
        cols = st.sidebar.columns([1, 0.42])
    with cols[0]:
        st.markdown('<div class="nw-path-pair"></div>', unsafe_allow_html=True)
        value = st.text_input(label, key=state_key)
    with cols[1]:
        st.button(
            browse_label,
            key=f"browse_{state_key}",
            help=help_text,
            on_click=_on_browse,
            width="stretch",
        )
    return value


def _format_duration_hms(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _recording_summary_from_info(info: RecordingInfo) -> dict[str, Any]:
    """Normalize inspect metadata into the shared recording summary shape."""
    return {
        "path": str(info.path),
        "format": info.format,
        "duration_hms": (
            _format_duration_hms(info.duration_seconds)
            if info.duration_seconds is not None
            else "—"
        ),
        "duration_seconds": info.duration_seconds,
        "sample_rate_hz": info.sample_rate_hz,
        "start": None,
        "end": None,
        "n_samples": info.n_samples,
        "channels": list(info.channel_names),
        "selected_channels": None,
    }


def _recording_summary_from_loaded(
    loaded: LoadedRecording,
    *,
    path: Path,
    format_choice: RecordingFormat,
    available_channels: list[str] | None = None,
) -> dict[str, Any]:
    """Build the shared summary after load, filling fields inspect may have left blank."""
    metrics = _recording_metrics_from_loaded(loaded, path=path, format_choice=format_choice)
    rec = dict(metrics["recording"])
    selected = list(loaded.timeseries.channel_names)
    if available_channels is not None:
        available = list(available_channels)
    else:
        prior: RecordingInfo | None = st.session_state.get("recording_info")
        available = list(prior.channel_names) if prior is not None else selected
    rec["selected_channels"] = selected
    rec["channels"] = available
    rec["n_samples"] = loaded.timeseries.n_samples
    return rec


def _render_recording_section(rec: dict[str, Any]) -> None:
    """Shared recording panel for inspect and post-load states."""
    st.subheader("Recording")
    if rec.get("path"):
        st.markdown(f"**Path:** `{rec['path']}`")
    col1, col2, col3 = st.columns(3)
    duration = rec.get("duration_hms") or "—"
    rate = rec.get("sample_rate_hz")
    col1.metric("Duration", duration)
    col2.metric("Sample rate", f"{_fmt(rate)} Hz" if rate is not None else "—")
    col3.metric("Format", rec.get("format") or "—")

    start, end = rec.get("start"), rec.get("end")
    captions: list[str] = []
    if start or end:
        captions.append(f"Start: {start or '—'} · End: {end or '—'}")
    if rec.get("n_samples") is not None:
        captions.append(f"Samples: {int(rec['n_samples']):,}")
    if captions:
        st.caption(" · ".join(captions))

    available = list(rec.get("channels") or [])
    selected = rec.get("selected_channels")
    if selected is not None:
        st.markdown(f"**Loaded channels ({len(selected)}):** `{', '.join(selected)}`")
        if available and list(available) != list(selected):
            st.caption(f"Available at inspect: {', '.join(available)}")
    elif available:
        st.markdown(f"**Channels ({len(available)}):** `{', '.join(available)}`")


def _path_exists_for_format(path: Path, format_choice: RecordingFormat) -> bool:
    if format_choice == "zmax":
        return path.is_dir()
    if format_choice == "nextsense":
        return path.exists()
    return path.is_file()


def _auto_inspect_recording(path_str: str, format_choice: RecordingFormat) -> None:
    """Inspect when the format/path selection changes (no explicit Inspect click)."""
    path_str = path_str.strip()
    key = (format_choice, path_str)
    prev_key = st.session_state.get("inspected_key")
    if prev_key == key:
        return

    if not path_str:
        st.session_state.pop("recording_info", None)
        st.session_state.pop("inspected_key", None)
        st.session_state.pop("inspect_error", None)
        return

    path = Path(path_str).expanduser()
    if not _path_exists_for_format(path, format_choice):
        # Format changed away from a successful inspect — drop stale metadata.
        if prev_key is not None and prev_key[0] != format_choice:
            st.session_state.pop("recording_info", None)
            st.session_state.pop("inspect_error", None)
        return

    try:
        info = inspect_recording(path, format_choice)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError, OSError) as exc:
        st.session_state["inspect_error"] = str(exc)
        st.session_state["inspected_key"] = key
        st.session_state.pop("recording_info", None)
        return

    st.session_state["inspect_error"] = None
    st.session_state["recording_info"] = info
    st.session_state["inspected_key"] = key
    st.session_state["load_channels"] = list(info.channel_names)

    loaded_key = (
        st.session_state.get("loaded_format"),
        str(st.session_state.get("loaded_path") or ""),
    )
    if loaded_key != key:
        st.session_state.pop("loaded_recording", None)
        st.session_state.pop("draft_views", None)
        st.session_state.pop("pending_view_run", None)
        _clear_analysis_state()


def _render_sleep_section(sleep: dict[str, Any], *, title: str = "Sleep") -> None:
    st.subheader(title)
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("TRT", f"{_fmt(sleep['trt_minutes'])} min")
    col2.metric("TST", f"{_fmt(sleep['tst_minutes'])} min")
    col3.metric("Sleep efficiency", _pct(sleep["sleep_efficiency_pct"]))
    col4.metric("SOL", f"{_fmt(sleep['sol_minutes'])} min")
    col5.metric("WASO", f"{_fmt(sleep['waso_minutes'])} min")
    col6.metric("Unusable", f"{_fmt(sleep.get('unusable_minutes', 0.0))} min")

    stage_minutes: dict[str, float] = sleep.get("stage_minutes", {})
    if stage_minutes:
        stage_pct: dict[str, float] = sleep.get("stage_pct", {})
        rows = [
            {
                "Stage": stage,
                "Minutes": round(minutes, 1),
                "Percent": _pct(stage_pct.get(stage, 0.0)),
            }
            for stage, minutes in sorted(stage_minutes.items())
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


def _render_artifacts_section(artifacts: dict[str, Any], *, title: str = "Artifacts") -> None:
    st.subheader(title)
    col1, col2 = st.columns(2)
    col1.metric(
        "Samples to keep",
        f"{artifacts['samples_to_keep']:,} / {artifacts['samples_total']:,}",
        delta=_pct(artifacts["samples_to_keep_pct"]),
    )
    col2.metric("Epoch length", f"{_fmt(artifacts['epoch_length_seconds'])} s")

    usable_pct: dict[str, float] = artifacts.get("usable_epoch_pct", {})
    channels: dict[str, dict[str, float]] = artifacts.get("channels", {})
    for channel, labels in channels.items():
        st.markdown(f"**{channel}** — usable {_pct(usable_pct.get(channel, 0.0))}")
        st.dataframe(
            [{"Label": label, "Percent": _pct(pct)} for label, pct in sorted(labels.items())],
            width="stretch",
            hide_index=True,
        )


def _eye_edges_by_key(view_result: object) -> dict[str, EdgeEyeMovementResult]:
    edges: dict[str, EdgeEyeMovementResult] = {}
    for index, edge in enumerate(getattr(view_result, "eye_movements", []) or []):
        key = edge.edge if edge.edge is not None else str(index)
        edges[str(key)] = edge
    return edges


def _render_eye_sequence_list(
    edge: dict[str, Any],
    *,
    view_id: str,
    edge_key: str,
) -> None:
    sequences = list(edge.get("sequences") or [])
    if not sequences:
        return

    focus = st.session_state.setdefault("eye_focus", {})
    current = focus.get(view_id)
    st.caption("Matched sequences")
    header = st.columns([0.6, 1.2, 1.2, 1.2, 1.0])
    header[0].markdown("**#**")
    header[1].markdown("**Label**")
    header[2].markdown("**Onset**")
    header[3].markdown("**Duration**")
    header[4].markdown("**View**")
    for seq in sequences:
        index = int(seq["index"])
        cols = st.columns([0.6, 1.2, 1.2, 1.2, 1.0])
        cols[0].write(str(index + 1))
        cols[1].write(str(seq.get("label", "?")))
        cols[2].write(f"{float(seq['onset_s']):.2f} s")
        cols[3].write(f"{float(seq['duration_ms']):.0f} ms")
        selected = (
            isinstance(current, dict)
            and current.get("edge") == edge_key
            and int(current.get("index", -1)) == index
        )
        if cols[4].button(
            "Close" if selected else "View",
            key=f"eye_view_{view_id}_{edge_key}_{index}",
            width="stretch",
            type="primary" if selected else "secondary",
        ):
            if selected:
                focus.pop(view_id, None)
            else:
                focus[view_id] = {"edge": edge_key, "index": index}
            st.rerun()


def _render_eye_focus_detail(
    *,
    view_id: str,
    left_channel: str,
    right_channel: str,
    edges: dict[str, EdgeEyeMovementResult],
) -> None:
    focus = st.session_state.get("eye_focus") or {}
    selected = focus.get(view_id)
    if not isinstance(selected, dict):
        return
    edge_key = str(selected.get("edge", ""))
    edge = edges.get(edge_key)
    if edge is None:
        return
    try:
        event_index = int(selected["index"])
    except (KeyError, TypeError, ValueError):
        return
    if event_index < 0 or event_index >= len(edge.sequences):
        return

    event = edge.sequences[event_index]
    label = str(event.label) if event.label is not None else "?"
    st.markdown(f"**Detail — #{event_index + 1} {label}**")
    st.plotly_chart(
        plotly_eye_movement_detail(
            edge,
            event_index,
            left_channel=left_channel,
            right_channel=right_channel,
        ),
        width="stretch",
    )


def _render_eye_window_summary(
    edge: dict[str, Any],
    title: str,
    *,
    show_label_table: bool,
    view_id: str | None = None,
    edge_key: str | None = None,
) -> None:
    if not edge.get("has_matches"):
        return

    st.markdown(f"**{title}**")
    col1, col2 = st.columns(2)
    col1.metric("Window duration", edge["duration_hms"])
    col2.metric("Matched sequences", str(edge["sequence_count"]))

    seq_hist: dict[str, int] = edge.get("sequence_label_histogram", {})
    if show_label_table and seq_hist:
        st.caption("Sequence labels")
        st.dataframe(
            [{"Label": label, "Count": count} for label, count in seq_hist.items()],
            width="stretch",
            hide_index=True,
        )
    if view_id is not None and edge_key is not None:
        _render_eye_sequence_list(edge, view_id=view_id, edge_key=edge_key)


def _render_eye_movement_section(
    em: dict[str, Any],
    *,
    title: str = "Eye movements",
    view_id: str | None = None,
    view_result: object | None = None,
) -> None:
    st.subheader(title)
    show_label_table = bool(em.get("label_table", True))
    if not em.get("has_matches"):
        st.info("No matching eye-movement sequences in the selected window.")
        return
    if "start" in em and "end" in em:
        _render_eye_window_summary(
            em["start"],
            "Start of recording",
            show_label_table=show_label_table,
            view_id=view_id,
            edge_key="start",
        )
        _render_eye_window_summary(
            em["end"],
            "End of recording",
            show_label_table=show_label_table,
            view_id=view_id,
            edge_key="end",
        )
    else:
        for index, window in enumerate(em.get("windows", [])):
            edge_key = str(window.get("edge") if window.get("edge") is not None else index)
            _render_eye_window_summary(
                window,
                "Selected window",
                show_label_table=show_label_table,
                view_id=view_id,
                edge_key=edge_key,
            )

    if view_id is None or view_result is None:
        return
    left = em.get("left")
    right = em.get("right")
    if not left or not right:
        return
    _render_eye_focus_detail(
        view_id=view_id,
        left_channel=str(left),
        right_channel=str(right),
        edges=_eye_edges_by_key(view_result),
    )


def _render_view_metrics(
    entry: dict[str, Any],
    *,
    title: str | None = None,
    view_id: str | None = None,
    view_result: object | None = None,
) -> None:
    kind = entry.get("kind")
    label = title or entry.get("label", entry.get("id", "View"))
    if kind == "sleep" and "tst_minutes" in entry and entry.get("sleep_summary", True):
        _render_sleep_section(entry, title=label)
    elif kind == "artifacts" and "samples_to_keep" in entry:
        _render_artifacts_section(entry, title=label)
    elif kind == "eye_movement" and "has_matches" in entry:
        _render_eye_movement_section(
            entry,
            title=label,
            view_id=view_id,
            view_result=view_result,
        )


def _view_plot_heading(key: str, view: ViewSpec) -> str:
    """Prefer the view label over the raw view-id plot key."""
    if key == view.id:
        return view.label or view.kind.replace("_", " ").title()
    prefix = f"{view.id}_"
    if key.startswith(prefix):
        suffix = key[len(prefix) :]
        if view.kind == "spectrogram":
            return f"Spectrogram — {suffix}"
        return suffix
    return plot_title(key)


def _plot_x_ranges() -> dict[str, tuple[float, float]]:
    return st.session_state.setdefault("plot_x_range", {})


def _plot_zoom_generation(plot_key: str) -> int:
    gens: dict[str, int] = st.session_state.setdefault("plot_zoom_gen", {})
    return int(gens.get(plot_key, 0))


def _bump_plot_zoom_generation(plot_key: str) -> None:
    gens: dict[str, int] = st.session_state.setdefault("plot_zoom_gen", {})
    gens[plot_key] = int(gens.get(plot_key, 0)) + 1


def _apply_plotly_zoom_selection(plot_key: str, event: object) -> None:
    """Persist a box-selected x-range so the next render can reload at full rate."""
    x_range = parse_plotly_box_x_range(event)
    if x_range is None:
        return
    if abs(x_range[1] - x_range[0]) <= 0.0:
        return
    ranges = _plot_x_ranges()
    previous = ranges.get(plot_key)
    if previous is not None and previous == x_range:
        return
    ranges[plot_key] = x_range
    # Remount the chart so the previous box selection does not immediately re-fire.
    _bump_plot_zoom_generation(plot_key)
    st.rerun()


def _render_zoomable_plotly(
    *,
    plot_key: str,
    title: str,
    fig: object,
) -> None:
    """Render a Plotly figure that reloads denser data after box-select zoom."""
    st.markdown(f"**{title}**")
    ranges = _plot_x_ranges()
    zoomed = plot_key in ranges
    if zoomed:
        x0, x1 = ranges[plot_key]
        cols = st.columns([4, 1])
        cols[0].caption(f"Full-rate window: {x0:.4g} → {x1:.4g}")
        if cols[1].button("Reset", key=f"plot_zoom_reset_{plot_key}", width="stretch"):
            ranges.pop(plot_key, None)
            _bump_plot_zoom_generation(plot_key)
            st.rerun()
    else:
        st.caption("Box-select a time range to reload at full sample rate.")

    if hasattr(fig, "update_layout"):
        fig.update_layout(title={"text": ""}, dragmode="select")
    event = st.plotly_chart(
        fig,
        width="stretch",
        key=f"plotly_{plot_key}_{_plot_zoom_generation(plot_key)}",
        on_select="rerun",
        selection_mode="box",
        # Prefer box-select reload over client-only drag-zoom (which stays downsampled).
        config={
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["zoom2d", "zoomIn2d", "zoomOut2d", "autoScale2d"],
        },
    )
    _apply_plotly_zoom_selection(plot_key, event)


def _raw_plotly_for_zoom(
    view: ViewSpec,
    view_result: object,
    *,
    plot_key: str,
    recording: object,
) -> object:
    x_range = _plot_x_ranges().get(plot_key)
    slice_ts = getattr(view_result, "recording_slice", None)
    if slice_ts is None:
        return None
    # Match build_plotly_plots: full windows share the recording axis; others fit the slice.
    if view.window.mode == "full" and getattr(recording, "n_samples", 0):
        t0_ns = int(recording.timestamps[0])
        duration_h = float(recording.duration.total_seconds()) / 3600.0
    else:
        t0_ns = int(slice_ts.timestamps[0])
        duration_h = float(slice_ts.duration.total_seconds()) / 3600.0
    return plotly_raw_traces(
        slice_ts,
        list(view.channels),
        t0_ns=t0_ns,
        duration_h=duration_h,
        x_range=x_range,
    )


def _eye_plotly_for_zoom(
    view: ViewSpec,
    view_result: object,
    *,
    plot_key: str,
) -> object | None:
    edges = list(getattr(view_result, "eye_movements", []) or [])
    if len(edges) != 1:
        # Dual start/end overviews keep the prebuilt figure; use View for detail.
        return None
    left = view.channels[0]
    right = view.channels[1] if len(view.channels) > 1 else view.channels[0]
    return plotly_eye_movement_window(
        edges[0],
        left_channel=left,
        right_channel=right,
        title="Selected window",
        x_range=_plot_x_ranges().get(plot_key),
    )


def _render_plots(
    plots: dict[str, Any],
    *,
    heading: str | None = "Plots",
    view: ViewSpec | None = None,
    view_result: object | None = None,
    recording: object | None = None,
) -> None:
    if not plots:
        return
    if heading:
        st.subheader(heading)
    for key in plot_display_order(plots):
        fig = plots[key]
        title = _view_plot_heading(key, view) if view is not None else plot_title(key)
        if isinstance(fig, plt.Figure):
            st.markdown(f"**{title}**")
            st.pyplot(fig, width="stretch")
            continue

        zoomable_fig = None
        if view is not None and view_result is not None:
            if view.kind == "raw" and recording is not None and key == view.id:
                zoomable_fig = _raw_plotly_for_zoom(
                    view, view_result, plot_key=key, recording=recording
                )
            elif view.kind == "eye_movement" and key == view.id:
                zoomable_fig = _eye_plotly_for_zoom(view, view_result, plot_key=key)

        if zoomable_fig is not None:
            _render_zoomable_plotly(plot_key=key, title=title, fig=zoomable_fig)
            continue

        st.markdown(f"**{title}**")
        # Avoid Plotly rendering the literal string "undefined" when title was cleared.
        if hasattr(fig, "update_layout"):
            fig.update_layout(title={"text": ""})
        st.plotly_chart(fig, width="stretch", key=f"plotly_{key}")


def _plots_for_view(plots: dict[str, Any], view_id: str) -> dict[str, Any]:
    return {
        key: fig
        for key, fig in plots.items()
        if key == view_id or key.startswith(f"{view_id}_")
    }


def _remove_view_at(index: int) -> None:
    drafts = _draft_views()
    if 0 <= index < len(drafts):
        drafts.pop(index)
        st.session_state["draft_views"] = drafts
        st.session_state["pending_view_run"] = True
        st.rerun()


def _render_view_heading(label: str, view_id: str, *, compact: bool = False) -> None:
    """Shared label + id block used by the sidebar overview and plot panels."""
    if compact:
        st.markdown(f"**{label}**")
    else:
        st.subheader(label)
    st.caption(view_id)


def _view_edit_remove(
    *,
    index: int,
    view_id: str,
    key_prefix: str,
    stacked: bool = False,
) -> None:
    """Shared icon-only Edit / Remove buttons for overview and view panels."""
    def _edit() -> bool:
        return st.button(
            "",
            icon=":material/edit:",
            help="Edit view",
            key=f"{key_prefix}_edit_{view_id}",
            width="stretch",
        )

    def _remove() -> bool:
        return st.button(
            "",
            icon=":material/delete:",
            help="Remove view",
            key=f"{key_prefix}_rm_{view_id}",
            width="stretch",
        )

    if stacked:
        if _edit():
            _configure_view_dialog(edit_index=index)
        if _remove():
            _remove_view_at(index)
        return

    edit_col, remove_col = st.columns(2)
    with edit_col:
        if _edit():
            _configure_view_dialog(edit_index=index)
    with remove_col:
        if _remove():
            _remove_view_at(index)


def _clear_analysis_state() -> None:
    plots = st.session_state.pop("analysis_plots", None)
    if plots:
        for fig in plots.values():
            if isinstance(fig, plt.Figure):
                plt.close(fig)
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("analysis_metrics", None)
    st.session_state.pop("analysis_html", None)
    st.session_state.pop("analysis_error", None)
    st.session_state.pop("eye_focus", None)
    st.session_state.pop("plot_x_range", None)
    st.session_state.pop("plot_zoom_gen", None)


def _parse_draft_views(drafts: list[dict[str, Any]]) -> list[ViewSpec]:
    views: list[ViewSpec] = []
    for draft in drafts:
        views.append(ViewSpec.model_validate(draft))
    return views


def _sync_analysis(loaded: LoadedRecording, drafts: list[dict[str, Any]]) -> None:
    """Run all configured views and store metrics/plots for the main panel."""
    _clear_analysis_state()
    if not drafts:
        return

    try:
        views = _parse_draft_views(drafts)
    except Exception as exc:
        st.session_state["analysis_error"] = str(exc)
        return

    path = Path(st.session_state["loaded_path"])
    for view in views:
        if view.kind == "sleep":
            try:
                _cached_wu_sleep_model(view.sleep_model or DEFAULT_WU_SLEEP_MODEL)
            except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
                st.session_state["analysis_error"] = str(exc)
                return

    config = AnalysisConfig(
        recording_path=path,
        format=st.session_state["loaded_format"],
        model_path=None,
        views=views,
    )
    try:
        result = run_analysis(config, loaded=loaded)
        metrics = compute_metrics(result)
        # Interactive Plotly figures for the UI; matplotlib for the HTML report.
        plots = build_plotly_plots(result)
        html = render(metrics, build_plots(result))
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        st.session_state["analysis_error"] = str(exc)
        return

    st.session_state["analysis_result"] = result
    st.session_state["analysis_metrics"] = metrics
    st.session_state["analysis_html"] = html
    st.session_state["analysis_plots"] = plots


def _recording_metrics_from_loaded(
    loaded: LoadedRecording,
    *,
    path: Path,
    format_choice: RecordingFormat,
) -> dict[str, Any]:
    config = AnalysisConfig(recording_path=path, format=format_choice)
    result = AnalysisResult(
        config=config,
        recording=loaded.timeseries,
        raw_channel_names=loaded.raw_channel_names,
        views={},
    )
    return compute_metrics(result)


@st.cache_resource(show_spinner="Downloading sleep model…")
def _cached_wu_sleep_model(sleep_model: str) -> str:
    """Resolve (and keep) a sleep model directory for the Streamlit process."""
    resolved = get_cached_model_path(None, sleep_model)  # type: ignore[arg-type]
    return str(resolved)


def _new_view_id(kind: str) -> str:
    return f"{kind}_{uuid4().hex[:8]}"


def _default_view_draft(kind: ViewKind, _channel_names: list[str] | None = None) -> dict[str, Any]:
    draft: dict[str, Any] = {
        "id": _new_view_id(kind),
        "label": kind.replace("_", " ").title(),
        "kind": kind,
        "channels": [],
        "window": WindowSpec().model_dump(),
        "preprocess": None,
        "spectrogram": None,
        "sleep_model": None,
        "sleep_summary": True,
        "accel_channels": [],
        "movement_channel": None,
        "usability_model": None,
        "eye_pattern": None,
        "eye_label_table": True,
        "eye": None,
        "eye_preprocess": None,
        "eye_low_hz": None,
        "eye_high_hz": None,
    }
    if kind == "raw":
        draft["preprocess"] = PreprocessSpec().model_dump()
    elif kind == "spectrogram":
        draft["spectrogram"] = SpectrogramSpec().model_dump()
    elif kind == "sleep":
        draft["sleep_model"] = DEFAULT_WU_SLEEP_MODEL
        draft["sleep_summary"] = True
    elif kind == "artifacts":
        draft["usability_model"] = "lite"
        draft["accel_channels"] = default_accel_channels(_channel_names or [])
    elif kind == "eye_movement":
        draft["eye_pattern"] = DEFAULT_EYE_MOVEMENT_PATTERN
        draft["eye_label_table"] = True
        draft["eye"] = EyeMovementSpec().model_dump()
    return draft


def _recording_duration_s() -> float | None:
    """Duration of the loaded recording, falling back to inspect metadata."""
    cached = st.session_state.get("dialog_duration_s")
    if cached is not None and float(cached) > 0:
        return float(cached)
    loaded: LoadedRecording | None = st.session_state.get("loaded_recording")
    if loaded is not None:
        ts = loaded.timeseries
        if ts.sample_rate and ts.n_samples:
            return float(ts.n_samples) / float(ts.sample_rate)
        try:
            seconds = float(ts.duration.total_seconds())
        except Exception:
            seconds = 0.0
        if seconds > 0:
            return seconds
    info: RecordingInfo | None = st.session_state.get("recording_info")
    if info is not None and info.duration_seconds and info.duration_seconds > 0:
        return float(info.duration_seconds)
    return None


def _edit_window(prefix: str, current: WindowSpec) -> WindowSpec:
    """Range slider + start/end fields; full span means the whole recording."""
    duration_s = _recording_duration_s()
    max_s = float(duration_s) if duration_s and duration_s > 0 else max(float(current.end_s or 3600.0), 60.0)
    use_min = max_s >= 180.0
    scale = 60.0 if use_min else 1.0
    unit = "min" if use_min else "s"
    max_u = max_s / scale
    step = 0.5 if use_min else 1.0

    if current.mode == "range" and current.start_s is not None and current.end_s is not None:
        init_start = float(current.start_s) / scale
        init_end = float(current.end_s) / scale
    else:
        init_start = 0.0
        init_end = max_u
    init_start = min(max(0.0, init_start), max_u)
    init_end = min(max(init_start + step, init_end), max_u)

    range_key = f"{prefix}_range_u"
    start_key = f"{prefix}_start_u"
    end_key = f"{prefix}_end_u"

    if range_key not in st.session_state:
        st.session_state[range_key] = (init_start, init_end)
    lo, hi = st.session_state[range_key]
    lo = min(max(0.0, float(lo)), max_u)
    hi = min(max(lo + step, float(hi)), max_u)
    st.session_state[range_key] = (lo, hi)
    if start_key not in st.session_state:
        st.session_state[start_key] = lo
    else:
        st.session_state[start_key] = min(max(0.0, float(st.session_state[start_key])), max_u)
    if end_key not in st.session_state:
        st.session_state[end_key] = hi
    else:
        st.session_state[end_key] = min(max(0.0, float(st.session_state[end_key])), max_u)

    def _slider_to_fields() -> None:
        a, b = st.session_state[range_key]
        st.session_state[start_key] = float(a)
        st.session_state[end_key] = float(b)

    def _fields_to_slider() -> None:
        a = min(max(0.0, float(st.session_state[start_key])), max_u)
        b = min(max(0.0, float(st.session_state[end_key])), max_u)
        if b <= a:
            b = min(max_u, a + step)
        st.session_state[start_key] = a
        st.session_state[end_key] = b
        st.session_state[range_key] = (a, b)

    st.slider(
        f"Window ({unit})",
        min_value=0.0,
        max_value=float(max_u),
        step=step,
        key=range_key,
        on_change=_slider_to_fields,
        help=f"Recording length: {_format_duration_hms(max_s)}. Leave full span for the entire recording.",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.number_input(
            f"Start ({unit})",
            min_value=0.0,
            max_value=float(max_u),
            step=step,
            key=start_key,
            on_change=_fields_to_slider,
        )
    with c2:
        st.number_input(
            f"End ({unit})",
            min_value=0.0,
            max_value=float(max_u),
            step=step,
            key=end_key,
            on_change=_fields_to_slider,
        )

    start_u, end_u = st.session_state[range_key]
    start_s = float(start_u) * scale
    end_s = float(end_u) * scale
    covers_full = start_s <= step * scale * 0.5 and end_s >= max_s - step * scale * 0.5
    if covers_full:
        st.caption(f"Full recording · {_format_duration_hms(max_s)}")
        return WindowSpec(mode="full")
    st.caption(f"{_format_duration_hms(start_s)} → {_format_duration_hms(end_s)}")
    return WindowSpec(mode="range", start_s=start_s, end_s=end_s)


def _filter_kind_caption(low: float | None, high: float | None) -> str:
    if low is None and high is None:
        return "Enable at least one cutoff."
    if low is not None and high is None:
        return f"Highpass at {low:g} Hz"
    if low is None and high is not None:
        return f"Lowpass at {high:g} Hz"
    assert low is not None and high is not None
    if low == high:
        return "Cutoffs must differ."
    if low < high:
        return f"Bandpass {low:g}–{high:g} Hz"
    return f"Bandstop {high:g}–{low:g} Hz"


def _edit_eye_advanced(prefix: str, current: EyeMovementSpec | None) -> EyeMovementSpec:
    """Advanced eye-movement detector thresholds (somnio defaults)."""
    raw: dict[str, Any] = (
        current.model_dump() if current is not None else EyeMovementSpec().model_dump()
    )
    st.markdown("**Preprocess**")
    preprocess = st.checkbox(
        "Bandpass preprocess",
        value=bool(raw.get("preprocess", True)),
        key=f"{prefix}_eye_pp",
        help="FIR bandpass before detection (somnio default).",
    )
    low_cutoff_hz = float(raw.get("low_cutoff_hz") or 0.2)
    high_cutoff_hz = float(raw.get("high_cutoff_hz") or 10.0)
    if preprocess:
        c1, c2 = st.columns(2)
        with c1:
            low_cutoff_hz = float(
                st.number_input(
                    "Low cutoff (Hz)",
                    min_value=0.0,
                    value=low_cutoff_hz,
                    key=f"{prefix}_eye_low",
                )
            )
        with c2:
            high_cutoff_hz = float(
                st.number_input(
                    "High cutoff (Hz)",
                    min_value=0.1,
                    value=high_cutoff_hz,
                    key=f"{prefix}_eye_high",
                )
            )

    st.markdown("**Primitive events**")
    p1, p2 = st.columns(2)
    with p1:
        min_peak_amplitude_uv = float(
            st.number_input(
                "Min peak amplitude (µV)",
                min_value=0.0,
                value=float(raw.get("min_peak_amplitude_uv") or 80.0),
                key=f"{prefix}_eye_min_amp",
            )
        )
        min_peak_gap_s = float(
            st.number_input(
                "Min peak gap (s)",
                min_value=0.0,
                value=float(raw.get("min_peak_gap_s") or 0.5),
                key=f"{prefix}_eye_gap",
            )
        )
        min_event_duration_s = float(
            st.number_input(
                "Min event duration (s)",
                min_value=0.0,
                value=float(raw.get("min_event_duration_s") or 0.0),
                key=f"{prefix}_eye_min_dur",
            )
        )
        min_event_skewness = float(
            st.number_input(
                "Min event skewness",
                value=float(raw.get("min_event_skewness") if raw.get("min_event_skewness") is not None else -0.3),
                key=f"{prefix}_eye_min_skew",
            )
        )
        relative_baseline = float(
            st.number_input(
                "Relative baseline",
                min_value=0.0,
                value=float(raw.get("relative_baseline") or 0.05),
                key=f"{prefix}_eye_base",
            )
        )
    with p2:
        max_peak_amplitude_uv = float(
            st.number_input(
                "Max peak amplitude (µV)",
                min_value=0.0,
                value=float(raw.get("max_peak_amplitude_uv") or 550.0),
                key=f"{prefix}_eye_max_amp",
            )
        )
        relative_peak_prominence = float(
            st.number_input(
                "Relative peak prominence",
                min_value=0.0,
                value=float(raw.get("relative_peak_prominence") or 0.7),
                key=f"{prefix}_eye_prom",
            )
        )
        max_event_duration_s = float(
            st.number_input(
                "Max event duration (s)",
                min_value=0.0,
                value=float(raw.get("max_event_duration_s") or 1.2),
                key=f"{prefix}_eye_max_dur",
            )
        )
        max_event_skewness = float(
            st.number_input(
                "Max event skewness",
                value=float(raw.get("max_event_skewness") if raw.get("max_event_skewness") is not None else 0.3),
                key=f"{prefix}_eye_max_skew",
            )
        )

    st.markdown("**Sequences**")
    merge = st.checkbox(
        "Merge close primitives into sequences",
        value=bool(raw.get("merge", True)),
        key=f"{prefix}_eye_merge",
    )
    max_event_gap_s = float(
        st.number_input(
            "Max merge gap (s)",
            min_value=0.0,
            value=float(raw.get("max_event_gap_s") or 0.2),
            key=f"{prefix}_eye_merge_gap",
            disabled=not merge,
        )
    )

    st.markdown("**Signal quality**")
    q1, q2, q3 = st.columns(3)
    with q1:
        min_correlation = float(
            st.number_input(
                "Min |correlation|",
                min_value=0.0,
                max_value=1.0,
                value=float(raw.get("min_correlation") or 0.6),
                key=f"{prefix}_eye_corr",
            )
        )
    with q2:
        min_amplitude_ratio = float(
            st.number_input(
                "Min amplitude ratio",
                min_value=0.0,
                value=float(raw.get("min_amplitude_ratio") or 0.5),
                key=f"{prefix}_eye_min_ratio",
            )
        )
    with q3:
        max_amplitude_ratio = float(
            st.number_input(
                "Max amplitude ratio",
                min_value=0.0,
                value=float(raw.get("max_amplitude_ratio") or 2.0),
                key=f"{prefix}_eye_max_ratio",
            )
        )

    return EyeMovementSpec(
        preprocess=preprocess,
        low_cutoff_hz=low_cutoff_hz,
        high_cutoff_hz=high_cutoff_hz,
        min_peak_amplitude_uv=min_peak_amplitude_uv,
        max_peak_amplitude_uv=max_peak_amplitude_uv,
        min_peak_gap_s=min_peak_gap_s,
        relative_peak_prominence=relative_peak_prominence,
        min_event_duration_s=min_event_duration_s,
        max_event_duration_s=max_event_duration_s,
        min_event_skewness=min_event_skewness,
        max_event_skewness=max_event_skewness,
        relative_baseline=relative_baseline,
        merge=merge,
        max_event_gap_s=max_event_gap_s,
        min_correlation=min_correlation,
        min_amplitude_ratio=min_amplitude_ratio,
        max_amplitude_ratio=max_amplitude_ratio,
    )


def _edit_spectrogram(prefix: str, current: SpectrogramSpec | None) -> SpectrogramSpec:
    raw: dict[str, Any] = (
        current.model_dump() if current is not None else SpectrogramSpec().model_dump()
    )
    window_size_s = float(
        st.number_input(
            "STFT window (s)",
            min_value=0.1,
            value=float(raw.get("window_size_s") or 4.0),
            step=0.5,
            key=f"{prefix}_sp_window",
            help="Segment length used for each STFT column.",
        )
    )
    f1, f2 = st.columns(2)
    with f1:
        min_frequency_hz = float(
            st.number_input(
                "Min frequency (Hz)",
                min_value=0.0,
                value=float(raw.get("min_frequency_hz") or 0.0),
                key=f"{prefix}_sp_fmin",
            )
        )
    with f2:
        max_frequency_hz = float(
            st.number_input(
                "Max frequency (Hz)",
                min_value=0.1,
                value=float(raw.get("max_frequency_hz") or 30.0),
                key=f"{prefix}_sp_fmax",
            )
        )
    overlap = float(
        st.slider(
            "Overlap",
            min_value=0.0,
            max_value=0.95,
            value=float(raw.get("overlap") or 0.0),
            step=0.05,
            key=f"{prefix}_sp_overlap",
            help="Fraction of the STFT window overlapped between consecutive segments.",
        )
    )
    return SpectrogramSpec(
        window_size_s=window_size_s,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max(max_frequency_hz, min_frequency_hz + 0.1),
        overlap=overlap,
    )


def _edit_preprocess(prefix: str, current: PreprocessSpec | None) -> PreprocessSpec | None:
    # Normalize via dict so drafts / partially-reloaded model classes stay readable.
    raw: dict[str, Any] = current.model_dump() if current is not None else {}
    resample_hz_cur = raw.get("resample_hz")
    filter_low_cur = raw.get("filter_low_hz")
    filter_high_cur = raw.get("filter_high_hz")
    filter_method_cur = raw.get("filter_method") or "fir"
    filter_numtaps_cur = raw.get("filter_numtaps")
    filter_l_trans_cur = raw.get("filter_l_trans_bandwidth", "auto")
    filter_h_trans_cur = raw.get("filter_h_trans_bandwidth", "auto")
    filter_order_cur = int(raw.get("filter_order") or 4)

    enable_resample = st.checkbox(
        "Resample",
        value=resample_hz_cur is not None,
        key=f"{prefix}_pp_resample",
    )
    resample_hz = (
        st.number_input(
            "Target Hz",
            min_value=1.0,
            value=float(resample_hz_cur or 128.0),
            key=f"{prefix}_pp_hz",
        )
        if enable_resample
        else None
    )
    enable_filter = st.checkbox(
        "Filter",
        value=filter_low_cur is not None or filter_high_cur is not None,
        key=f"{prefix}_pp_filter",
    )
    filter_low: float | None = None
    filter_high: float | None = None
    filter_method: Literal["fir", "iir"] = "fir"
    filter_numtaps: int | None = None
    filter_l_trans: float | Literal["auto"] = "auto"
    filter_h_trans: float | Literal["auto"] = "auto"
    filter_order = 4
    if enable_filter:
        low_col, high_col = st.columns(2)
        with low_col:
            use_low = st.checkbox(
                "Low cutoff",
                value=filter_low_cur is not None,
                key=f"{prefix}_pp_use_low",
            )
            if use_low:
                filter_low = float(
                    st.number_input(
                        "Low Hz",
                        min_value=0.01,
                        value=float(filter_low_cur if filter_low_cur is not None else 0.3),
                        key=f"{prefix}_pp_low",
                    )
                )
        with high_col:
            use_high = st.checkbox(
                "High cutoff",
                value=filter_high_cur is not None,
                key=f"{prefix}_pp_use_high",
            )
            if use_high:
                filter_high = float(
                    st.number_input(
                        "High Hz",
                        min_value=0.01,
                        value=float(filter_high_cur if filter_high_cur is not None else 35.0),
                        key=f"{prefix}_pp_high",
                    )
                )
        st.caption(_filter_kind_caption(filter_low, filter_high))
        filter_method = st.selectbox(
            "Filter method",
            options=["fir", "iir"],
            index=0 if filter_method_cur == "fir" else 1,
            key=f"{prefix}_pp_method",
        )  # type: ignore[assignment]
        if filter_method == "fir":
            custom_length = st.checkbox(
                "Custom FIR length",
                value=filter_numtaps_cur is not None,
                key=f"{prefix}_pp_custom_taps",
            )
            if custom_length:
                filter_numtaps = int(
                    st.number_input(
                        "FIR length (numtaps)",
                        min_value=3,
                        value=int(filter_numtaps_cur or 101),
                        step=2,
                        key=f"{prefix}_pp_numtaps",
                    )
                )
            custom_trans = st.checkbox(
                "Custom transition bandwidths",
                value=(filter_l_trans_cur != "auto" or filter_h_trans_cur != "auto"),
                key=f"{prefix}_pp_custom_trans",
            )
            if custom_trans:
                l_default = (
                    float(filter_l_trans_cur)
                    if isinstance(filter_l_trans_cur, (int, float))
                    else 2.0
                )
                h_default = (
                    float(filter_h_trans_cur)
                    if isinstance(filter_h_trans_cur, (int, float))
                    else 2.0
                )
                t1, t2 = st.columns(2)
                with t1:
                    filter_l_trans = float(
                        st.number_input(
                            "Low-side trans (Hz)",
                            min_value=0.01,
                            value=l_default,
                            key=f"{prefix}_pp_l_trans",
                        )
                    )
                with t2:
                    filter_h_trans = float(
                        st.number_input(
                            "High-side trans (Hz)",
                            min_value=0.01,
                            value=h_default,
                            key=f"{prefix}_pp_h_trans",
                        )
                    )
        else:
            filter_order = int(
                st.number_input(
                    "IIR order",
                    min_value=1,
                    value=filter_order_cur,
                    key=f"{prefix}_pp_order",
                )
            )
    out = PreprocessSpec.model_validate(
        {
            "resample_hz": float(resample_hz) if resample_hz is not None else None,
            "filter_low_hz": filter_low,
            "filter_high_hz": filter_high,
            "filter_method": filter_method,
            "filter_numtaps": filter_numtaps,
            "filter_l_trans_bandwidth": filter_l_trans,
            "filter_h_trans_bandwidth": filter_h_trans,
            "filter_order": filter_order,
        }
    )
    return out if out.is_active() else None


def _draft_views() -> list[dict[str, Any]]:
    return st.session_state.setdefault("draft_views", [])


@st.dialog("Configure view", width="large")
def _configure_view_dialog(*, edit_index: int | None = None) -> None:
    """Modal form to add or edit one ViewSpec (minimum + advanced)."""
    channel_names: list[str] = st.session_state.get("dialog_channel_names", [])
    drafts = _draft_views()

    if edit_index is not None and 0 <= edit_index < len(drafts):
        draft = dict(drafts[edit_index])
        kind: ViewKind = draft["kind"]
        st.caption(f"Editing `{draft['id']}` ({kind})")
    else:
        kind = st.selectbox(
            "Kind",
            options=["raw", "spectrogram", "sleep", "artifacts", "eye_movement"],
            key="dialog_kind",
        )
        if st.session_state.get("dialog_new_kind") != kind:
            st.session_state["dialog_new_kind"] = kind
            st.session_state["dialog_new_draft"] = _default_view_draft(kind, channel_names)
        draft = dict(
            st.session_state.setdefault(
                "dialog_new_draft",
                _default_view_draft(kind, channel_names),
            )
        )

    if not channel_names:
        st.error("No channels available.")
        return

    prefix = f"dlg_{draft['id']}"
    st.markdown("##### Required")
    draft["label"] = st.text_input("Label", value=draft.get("label") or "", key=f"{prefix}_label")

    if kind == "eye_movement":
        eye_options = [SELECT_OPTION, *channel_names]
        left_default = draft["channels"][0] if draft.get("channels") else SELECT_OPTION
        right_default = (
            draft["channels"][1] if len(draft.get("channels") or []) > 1 else SELECT_OPTION
        )
        left = st.selectbox(
            "Left channel",
            options=eye_options,
            index=eye_options.index(left_default) if left_default in eye_options else 0,
            key=f"{prefix}_left",
        )
        right = st.selectbox(
            "Right channel",
            options=eye_options,
            index=eye_options.index(right_default) if right_default in eye_options else 0,
            key=f"{prefix}_right",
        )
        draft["channels"] = (
            [left, right] if left != SELECT_OPTION and right != SELECT_OPTION else []
        )
        draft["eye_pattern"] = st.text_input(
            "Sequence pattern",
            value=draft.get("eye_pattern") or DEFAULT_EYE_MOVEMENT_PATTERN,
            key=f"{prefix}_pat",
            help="Regex that sequence labels must fully match (e.g. alternating L/R of length ≥ 3).",
        )
        draft["eye_label_table"] = st.checkbox(
            "Show sequence labels table",
            value=bool(draft.get("eye_label_table", True)),
            key=f"{prefix}_eye_labels",
            help="Include the label histogram in the summary panel and HTML report.",
        )
    elif kind == "artifacts":
        draft["channels"] = st.multiselect(
            "EEG channels",
            options=channel_names,
            default=[c for c in (draft.get("channels") or []) if c in channel_names],
            key=f"{prefix}_chs",
        )
        accel_default = [c for c in (draft.get("accel_channels") or []) if c in channel_names]
        if not accel_default:
            accel_default = default_accel_channels(channel_names)
        draft["accel_channels"] = st.multiselect(
            "Accelerometer channels",
            options=channel_names,
            default=accel_default,
            key=f"{prefix}_accel",
            help="Pick the 3-axis ACC triad. Nightwatch derives movement magnitude for usability.",
        )
        if len(draft["accel_channels"]) == 3:
            draft["movement_channel"] = None
        elif "MOVEMENT" in channel_names and not draft["accel_channels"]:
            # Fallback when only a precomputed movement channel was loaded.
            draft["movement_channel"] = "MOVEMENT"
            st.caption("No ACC triad selected — using loaded `MOVEMENT` channel.")
        else:
            draft["movement_channel"] = None
    else:
        draft["channels"] = st.multiselect(
            "Channels",
            options=channel_names,
            default=[c for c in (draft.get("channels") or []) if c in channel_names],
            key=f"{prefix}_chs",
        )

    window = _edit_window(prefix, WindowSpec.model_validate(draft.get("window") or {}))
    draft["window"] = window.model_dump()

    if kind == "sleep":
        sleep_default = draft.get("sleep_model") or DEFAULT_WU_SLEEP_MODEL
        if sleep_default not in SLEEP_MODELS:
            sleep_default = DEFAULT_WU_SLEEP_MODEL
        draft["sleep_model"] = st.selectbox(
            "Model",
            options=list(SLEEP_MODELS),
            index=list(SLEEP_MODELS).index(sleep_default),
            format_func=sleep_model_label,
            key=f"{prefix}_sm",
            help="Weights download automatically on first use.",
        )
        draft["sleep_summary"] = st.checkbox(
            "Show sleep summary",
            value=bool(draft.get("sleep_summary", True)),
            key=f"{prefix}_sleep_summary",
            help="TRT, TST, efficiency, SOL, WASO, and stage table.",
        )

    if kind != "sleep":
        with st.expander("Advanced", expanded=False):
            if kind == "raw":
                current_pp = (
                    PreprocessSpec.model_validate(draft["preprocess"])
                    if draft.get("preprocess")
                    else None
                )
                pp = _edit_preprocess(prefix, current_pp)
                draft["preprocess"] = pp.model_dump() if pp is not None else None
            elif kind == "spectrogram":
                current_sp = (
                    SpectrogramSpec.model_validate(draft["spectrogram"])
                    if draft.get("spectrogram")
                    else SpectrogramSpec()
                )
                draft["spectrogram"] = _edit_spectrogram(prefix, current_sp).model_dump()
                draft["preprocess"] = None
            elif kind == "artifacts":
                draft["usability_model"] = st.selectbox(
                    "Usability model",
                    options=["lite", "lite_binary"],
                    index=0 if (draft.get("usability_model") or "lite") == "lite" else 1,
                    key=f"{prefix}_us",
                )
            elif kind == "eye_movement":
                current_eye = (
                    EyeMovementSpec.model_validate(draft["eye"])
                    if draft.get("eye")
                    else EyeMovementSpec(
                        preprocess=bool(draft["eye_preprocess"])
                        if draft.get("eye_preprocess") is not None
                        else True,
                        low_cutoff_hz=float(draft["eye_low_hz"])
                        if draft.get("eye_low_hz") is not None
                        else 0.2,
                        high_cutoff_hz=float(draft["eye_high_hz"])
                        if draft.get("eye_high_hz") is not None
                        else 10.0,
                    )
                )
                draft["eye"] = _edit_eye_advanced(prefix, current_eye).model_dump()
                draft["eye_preprocess"] = None
                draft["eye_low_hz"] = None
                draft["eye_high_hz"] = None

    cols = st.columns(2)
    with cols[0]:
        if st.button("Cancel", key=f"{prefix}_cancel"):
            st.rerun()
    with cols[1]:
        if st.button("Save", type="primary", key=f"{prefix}_save"):
            accel_count = len(draft.get("accel_channels") or [])
            if kind == "eye_movement" and len(draft.get("channels") or []) != 2:
                st.error("Select left and right channels.")
            elif not draft.get("channels"):
                st.error("Select at least one channel.")
            elif kind == "artifacts" and accel_count not in (0, 3):
                st.error("Select exactly 3 accelerometer channels.")
            elif kind == "artifacts" and accel_count != 3 and not draft.get("movement_channel"):
                st.error("Select exactly 3 accelerometer channels.")
            else:
                try:
                    ViewSpec.model_validate(draft)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    if edit_index is not None and 0 <= edit_index < len(drafts):
                        drafts[edit_index] = draft
                    else:
                        drafts.append(draft)
                    st.session_state["draft_views"] = drafts
                    st.session_state["pending_view_run"] = True
                    st.session_state.pop("dialog_new_kind", None)
                    st.session_state.pop("dialog_new_draft", None)
                    st.rerun()


st.set_page_config(page_title="Nightwatch", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] .nw-path-pair { display: none; }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair) {
      display: flex !important; flex-wrap: nowrap !important; gap: 0.4rem !important;
      width: 100% !important; max-width: 100% !important; overflow: hidden !important;
      align-items: flex-end !important; box-sizing: border-box !important;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      > [data-testid="stColumn"]:first-child,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      > div:first-child {
      flex: 1 1 0% !important; min-width: 0 !important; width: auto !important;
      max-width: calc(100% - 5.75rem) !important;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      > [data-testid="stColumn"]:last-child,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      > div:last-child {
      flex: 0 0 5.5rem !important; width: 5.5rem !important;
      min-width: 5.5rem !important; max-width: 5.5rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      [data-testid="stTextInput"],
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      [data-testid="stTextInput"] > div,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair)
      [data-testid="stTextInput"] input {
      min-width: 0 !important; max-width: 100% !important; width: 100% !important;
      box-sizing: border-box !important;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(.nw-path-pair) button {
      white-space: nowrap !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Nightwatch")
st.caption(f"v{__version__} — sleep recording QC powered by somnio and wu-sleep")

st.sidebar.header("Recording")
st.session_state.setdefault("recording_path", "")
st.session_state.setdefault("draft_views", [])

format_choice: RecordingFormat = st.sidebar.selectbox(
    "Format",
    options=["zmax", "edf", "bdf", "nextsense"],
)

if format_choice == "zmax":
    recording_path = _path_input_with_browse(
        label="Recording path",
        state_key="recording_path",
        browse_label="Browse",
        pick=_pick_directory,
        help_text="Choose a ZMax recording folder",
    )
elif format_choice == "nextsense":
    recording_path = _path_input_with_browse(
        label="Recording path",
        state_key="recording_path",
        browse_label="Browse",
        pick=lambda: _pick_directory(title="Select NextSense folder (or type a CSV path)"),
        help_text="NextSense folder with left/right CSVs, or a single CSV path",
    )
else:
    recording_path = _path_input_with_browse(
        label="Recording file",
        state_key="recording_path",
        browse_label="Browse",
        pick=_pick_data_file,
        help_text="Choose an EDF or BDF file",
    )

_auto_inspect_recording(recording_path, format_choice)

info: RecordingInfo | None = st.session_state.get("recording_info")
inspect_error = st.session_state.get("inspect_error")
if inspect_error:
    st.sidebar.error(inspect_error)

load_channel_options = list(info.channel_names) if info is not None else []

load_channels = st.sidebar.multiselect(
    "Channels to load",
    options=load_channel_options,
    key="load_channels",
    disabled=info is None,
    help="Defaults to all channels after selecting a recording. Select at least one channel to load.",
)

load_clicked = st.sidebar.button(
    "Load recording",
    type="primary",
    disabled=info is None or not recording_path.strip(),
)
if load_clicked:
    if info is None:
        st.error("Select a valid recording path first.")
    elif not load_channels:
        st.error("Select at least one channel to load.")
    else:
        path = Path(recording_path.strip())
        load_config = AnalysisConfig(
            recording_path=path,
            format=format_choice,
            load_channels=list(load_channels),
        )
        try:
            loaded = load_recording(load_config)
        except (
            FileNotFoundError,
            NotADirectoryError,
            IsADirectoryError,
            ValueError,
            NotImplementedError,
            OSError,
        ) as exc:
            st.error(str(exc))
        else:
            st.session_state["loaded_recording"] = loaded
            st.session_state["loaded_path"] = str(path)
            st.session_state["loaded_format"] = format_choice
            st.session_state["draft_views"] = []
            st.session_state.pop("pending_view_run", None)
            _clear_analysis_state()

loaded: LoadedRecording | None = st.session_state.get("loaded_recording")
channel_names: list[str] = list(loaded.timeseries.channel_names) if loaded else []

if loaded is not None:
    st.session_state["dialog_channel_names"] = channel_names
    ts = loaded.timeseries
    if ts.sample_rate and ts.n_samples:
        st.session_state["dialog_duration_s"] = float(ts.n_samples) / float(ts.sample_rate)
    else:
        try:
            st.session_state["dialog_duration_s"] = float(ts.duration.total_seconds())
        except Exception:
            st.session_state["dialog_duration_s"] = None

    drafts = list(_draft_views())

    st.sidebar.header("Views")
    if st.sidebar.button("Add view", type="secondary"):
        _configure_view_dialog(edit_index=None)

    if drafts:
        st.sidebar.caption(f"{len(drafts)} configured")
        for index, draft in enumerate(drafts):
            kind = draft.get("kind", "?")
            label = str(draft.get("label") or kind)
            view_id = str(draft.get("id", index))
            text_col, action_col = st.sidebar.columns([4, 1])
            with text_col:
                _render_view_heading(label, view_id, compact=True)
            with action_col:
                _view_edit_remove(
                    index=index, view_id=view_id, key_prefix="side", stacked=True
                )
    else:
        st.sidebar.caption("No views yet")

    if st.session_state.pop("pending_view_run", False):
        with st.spinner("Running views…"):
            _sync_analysis(loaded, list(_draft_views()))

# Main pane
if loaded is not None:
    path = Path(st.session_state["loaded_path"])
    format_loaded = st.session_state["loaded_format"]
    drafts = list(_draft_views())
    metrics = st.session_state.get("analysis_metrics")
    plots: dict[str, Any] = st.session_state.get("analysis_plots") or {}
    html_report: str | None = st.session_state.get("analysis_html")
    analysis_error = st.session_state.get("analysis_error")
    available = list(info.channel_names) if info is not None else None

    _render_recording_section(
        _recording_summary_from_loaded(
            loaded,
            path=path,
            format_choice=format_loaded,
            available_channels=available,
        )
    )
    if html_report:
        st.download_button(
            label="Download HTML report",
            data=html_report,
            file_name=f"nightwatch_{path.name}.html",
            mime="text/html",
        )

    if analysis_error:
        st.error(analysis_error)

    if not drafts:
        st.info("Add a view in the sidebar — it runs automatically when you save.")
    else:
        view_metrics = (metrics or {}).get("views", {})
        for index, draft in enumerate(drafts):
            view_id = str(draft.get("id", index))
            try:
                view = ViewSpec.model_validate(draft)
            except Exception as exc:
                st.divider()
                st.error(f"Invalid view `{view_id}`: {exc}")
                _view_edit_remove(index=index, view_id=view_id, key_prefix="panel_invalid")
                continue

            st.divider()
            head_l, head_r = st.columns([3.2, 1.4])
            with head_l:
                _render_view_heading(view.label or view.kind, view.id)
            with head_r:
                _view_edit_remove(index=index, view_id=view_id, key_prefix="panel")

            entry = view_metrics.get(view_id)
            analysis_result: AnalysisResult | None = st.session_state.get("analysis_result")
            view_result = (
                analysis_result.views.get(view_id)
                if analysis_result is not None
                else None
            )
            if entry is not None:
                _render_view_metrics(
                    entry,
                    title="Summary",
                    view_id=view_id,
                    view_result=view_result,
                )
            elif analysis_error is None and "analysis_metrics" not in st.session_state:
                st.caption("Not run yet.")

            view_plots = _plots_for_view(plots, view_id)
            if view_plots:
                _render_plots(
                    view_plots,
                    heading=None,
                    view=view,
                    view_result=view_result,
                    recording=(
                        analysis_result.recording if analysis_result is not None else None
                    ),
                )
elif info is not None:
    _render_recording_section(_recording_summary_from_info(info))
    st.info(
        "All channels are selected by default. Adjust in the sidebar if needed, then **Load recording**."
    )
else:
    st.info("Choose a format and path, then **Load recording**.")
