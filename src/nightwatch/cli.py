"""Typer CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import typer

from nightwatch import __version__
from nightwatch.config import (
    DEFAULT_WU_SLEEP_MODEL,
    WU_SLEEP_MODELS,
    AnalysisConfig,
    RecordingFormat,
    WuSleepModel,
    build_views_from_cli,
)

app = typer.Typer(
    name="nightwatch",
    help="Sleep recording QC and review powered by somnio and wu-sleep.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"nightwatch {__version__}")
        raise typer.Exit()


def _fail(message: str) -> None:
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _parse_channel_list(value: str | None) -> list[str]:
    if value is None or not value.strip():
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """Nightwatch CLI."""


@app.command("inspect")
def inspect_recording_cmd(
    recording: Path = typer.Argument(..., help="Recording path (dir or file)."),
    format: RecordingFormat = typer.Option("zmax", help="Input recording format."),
) -> None:
    """List channel names / metadata without always fully loading arrays."""
    from nightwatch.load import inspect_recording

    if not recording.exists():
        _fail(f"Recording path does not exist: {recording}")

    try:
        info = inspect_recording(recording, format)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError) as exc:
        _fail(str(exc))

    typer.echo(f"Format: {info.format}")
    typer.echo(f"Path: {info.path}")
    if info.sample_rate_hz is not None:
        typer.echo(f"Sample rate: {info.sample_rate_hz} Hz")
    if info.n_samples is not None:
        typer.echo(f"Samples: {info.n_samples}")
    if info.duration_seconds is not None:
        typer.echo(f"Duration: {info.duration_seconds / 3600:.2f} h")
    typer.echo("Channels:")
    for name in info.channel_names:
        typer.echo(f"  {name}")


@app.command("run")
def run(
    recording: Path = typer.Argument(..., help="Path to the recording."),
    format: RecordingFormat = typer.Option("zmax", help="Input recording format."),
    model: Path | None = typer.Option(
        None,
        help=(
            "Optional sleep model directory override (SavedModel dir or parent "
            "model/ root). When omitted, Nightwatch uses a local wu-sleep tree or "
            "downloads dt / ft-am into ~/.cache/nightwatch/wu-sleep/model/."
        ),
    ),
    sleep_model: WuSleepModel = typer.Option(
        DEFAULT_WU_SLEEP_MODEL,
        help=(
            "Sleep model: dt (U-Sleep EEG) or ft-am (WU-Sleep). "
            f"One of: {', '.join(WU_SLEEP_MODELS)}."
        ),
    ),
    edge_minutes: float = typer.Option(30.0, help="Minutes at start/end for eye-movement detection."),
    usability_model: Literal["lite", "lite_binary"] = typer.Option(
        "lite",
        help="EEG usability model variant.",
    ),
    eye_movement_pattern: str = typer.Option(
        r"^(?!.*([LR])\1)[LR]{3,}$",
        help="Regex that eye-movement sequence labels must fully match.",
    ),
    load_channels: str | None = typer.Option(
        None,
        help="Comma-separated channels to load (saves RAM).",
    ),
    raw_channels: str | None = typer.Option(
        None,
        help="Comma-separated channels for raw traces.",
    ),
    spectrogram_channels: str | None = typer.Option(
        None,
        help="Comma-separated channels for spectrograms.",
    ),
    sleep_channels: str | None = typer.Option(
        None,
        help="Comma-separated channels for sleep scoring.",
    ),
    artifact_eeg: str | None = typer.Option(
        None,
        help="Comma-separated EEG channels for artifact detection.",
    ),
    movement: str | None = typer.Option(
        None,
        help=(
            "Optional precomputed movement channel for artifacts when no ACC triad "
            "is present. Otherwise Nightwatch uses ACC_X/Y/Z (or NextSense ACC_L_*) "
            "and derives magnitude automatically."
        ),
    ),
    eye_left: str | None = typer.Option(None, help="Left channel for eye-movement detection."),
    eye_right: str | None = typer.Option(None, help="Right channel for eye-movement detection."),
    resample_hz: float | None = typer.Option(
        None, help="Optional resample rate (Hz) for raw/spectrogram views."
    ),
    filter_low: float | None = typer.Option(
        None,
        help=(
            "Optional low cutoff (Hz) for raw/spectrogram views. "
            "Alone → highpass; with high → bandpass if low<high, else bandstop."
        ),
    ),
    filter_high: float | None = typer.Option(
        None,
        help=(
            "Optional high cutoff (Hz) for raw/spectrogram views. "
            "Alone → lowpass; with low → bandpass if low<high, else bandstop."
        ),
    ),
    filter_method: str = typer.Option(
        "fir",
        help="Filter method for raw/spectrogram views: fir or iir.",
    ),
    filter_order: int = typer.Option(
        4,
        help="IIR Butterworth order (ignored for fir).",
    ),
    output: Path = typer.Option(Path("report.html"), help="Output HTML report path."),
) -> None:
    """Analyze a recording and write an HTML report.

    ZMax with no view flags enables the full default suite. Other formats with
    no view flags write a recording-info-only report.
    """
    import matplotlib

    matplotlib.use("Agg")

    from nightwatch.config import PreprocessSpec
    from nightwatch.load import load_recording
    from nightwatch.metrics import compute_metrics
    from nightwatch.pipeline import run_analysis
    from nightwatch.plots import build_plots
    from nightwatch.report import render

    if not recording.exists():
        _fail(f"Recording path does not exist: {recording}")
    if model is not None and not model.exists():
        _fail(f"Sleep-scoring model path not found: {model}")

    load_config = AnalysisConfig(
        recording_path=recording,
        format=format,
        load_channels=_parse_channel_list(load_channels) or None,
        model_path=model,
        output_path=output,
    )

    try:
        loaded = load_recording(load_config)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError) as exc:
        _fail(str(exc))

    if filter_method not in ("fir", "iir"):
        _fail("filter_method must be 'fir' or 'iir'")
    if filter_order < 1:
        _fail("filter_order must be >= 1")

    raw_preprocess = None
    if resample_hz is not None or filter_low is not None or filter_high is not None:
        raw_preprocess = PreprocessSpec(
            resample_hz=resample_hz,
            filter_low_hz=filter_low,
            filter_high_hz=filter_high,
            filter_method=filter_method,  # type: ignore[arg-type]
            filter_order=filter_order,
        )

    views = build_views_from_cli(
        format_name=format,
        channel_names=loaded.timeseries.channel_names,
        raw_channels=_parse_channel_list(raw_channels),
        spectrogram_channels=_parse_channel_list(spectrogram_channels),
        sleep_channels=_parse_channel_list(sleep_channels),
        artifact_eeg_channels=_parse_channel_list(artifact_eeg),
        movement_channel=movement,
        eye_left=eye_left,
        eye_right=eye_right,
        edge_minutes=edge_minutes,
        eye_movement_pattern=eye_movement_pattern,
        sleep_model=sleep_model,
        usability_model=usability_model,
        raw_preprocess=raw_preprocess,
    )
    config = load_config.model_copy(update={"views": views})

    try:
        result = run_analysis(config, loaded=loaded)
    except FileNotFoundError as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))

    metrics = compute_metrics(result)
    plots = build_plots(result)
    html = render(metrics, plots)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    typer.echo(f"Report written to {output}")
