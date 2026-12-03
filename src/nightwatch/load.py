"""Recording loaders, inspect helpers, and format-agnostic normalize."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from somnio.data.timeseries import TimeSeries
from somnio.data.units import UV, Dimension, convert_values
from somnio.io.edf import read_standard, read_zmax_multi

from nightwatch.config import (
    NEXTSENSE_ACC,
    ZMAX_ACC,
    ZMAX_DEFAULT_MOVEMENT,
    AnalysisConfig,
    RecordingFormat,
)

ZMAX_STEM_ALIASES: Final[dict[str, str]] = {
    "EEG L": "EEG_L",
    "EEG R": "EEG_R",
    "dX": "ACC_X",
    "dY": "ACC_Y",
    "dZ": "ACC_Z",
}
ZMAX_ACC_CHANNELS: Final[tuple[str, str, str]] = ZMAX_ACC


@dataclass(frozen=True)
class RecordingInfo:
    """Lightweight metadata without loading full signal arrays."""

    path: Path
    format: RecordingFormat
    channel_names: tuple[str, ...]
    sample_rate_hz: float | None
    n_samples: int | None
    duration_seconds: float | None
    extra: dict[str, Any]


@dataclass(frozen=True)
class LoadedRecording:
    """A loaded, normalized recording and the channel names read from disk."""

    timeseries: TimeSeries
    raw_channel_names: tuple[str, ...]


def zmax_stems_for(path: Path) -> list[str]:
    """Return sorted stems of every ``*.edf`` file in a ZMax recording directory."""
    return sorted(p.stem for p in path.glob("*.edf"))


def append_channel(
    ts: TimeSeries,
    name: str,
    values: np.ndarray,
    unit: str,
) -> TimeSeries:
    """Return a copy of ``ts`` with one extra channel column."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (ts.n_samples,):
        raise ValueError(
            f"values must have shape ({ts.n_samples},), got {values.shape}"
        )
    if name in ts.channel_names:
        raise ValueError(f"Channel {name!r} already present")
    return TimeSeries(
        values=np.column_stack([ts.values, values]),
        timestamps=ts.timestamps.copy(),
        channel_names=(*ts.channel_names, name),
        units=(*ts.units, unit),
        sample_rate=ts.sample_rate,
    )


def derive_movement(
    ts: TimeSeries,
    *,
    acc_x: str = ZMAX_ACC_CHANNELS[0],
    acc_y: str = ZMAX_ACC_CHANNELS[1],
    acc_z: str = ZMAX_ACC_CHANNELS[2],
    movement: str = ZMAX_DEFAULT_MOVEMENT,
) -> TimeSeries:
    """Derive accelerometer magnitude and append it as a movement channel."""
    missing = [ch for ch in (acc_x, acc_y, acc_z) if ch not in ts.channel_index_map]
    if missing:
        raise ValueError(f"Missing accelerometer channels: {missing}")

    idx_x = ts.channel_index_map[acc_x]
    idx_y = ts.channel_index_map[acc_y]
    idx_z = ts.channel_index_map[acc_z]
    magnitude = np.sqrt(
        ts.values[:, idx_x] ** 2
        + ts.values[:, idx_y] ** 2
        + ts.values[:, idx_z] ** 2
    )
    return append_channel(ts, movement, magnitude, "1")


def convert_voltage_channels_to_microvolts(ts: TimeSeries) -> TimeSeries:
    """Convert voltage channels from volts (or other voltage units) to microvolts."""
    values = ts.values.copy()
    new_units: list[str | object] = list(ts.units)
    changed = False

    for channel_index, unit in enumerate(ts.units):
        if unit.dimension is not Dimension.VOLTAGE:
            continue
        if unit.symbol == UV.symbol:
            continue
        values[:, channel_index] = convert_values(values[:, channel_index], unit, UV)
        new_units[channel_index] = UV
        changed = True

    if not changed:
        return ts

    return TimeSeries(
        values=values,
        timestamps=ts.timestamps.copy(),
        channel_names=ts.channel_names,
        units=new_units,
        sample_rate=ts.sample_rate,
    )


def _maybe_derive_movement(ts: TimeSeries, movement: str = ZMAX_DEFAULT_MOVEMENT) -> TimeSeries:
    """Derive MOVEMENT when a known ACC triad is present and movement is absent."""
    if movement in ts.channel_names:
        return ts
    if all(name in ts.channel_index_map for name in ZMAX_ACC_CHANNELS):
        return derive_movement(ts, movement=movement)
    if all(name in ts.channel_index_map for name in NEXTSENSE_ACC):
        return derive_movement(
            ts,
            acc_x=NEXTSENSE_ACC[0],
            acc_y=NEXTSENSE_ACC[1],
            acc_z=NEXTSENSE_ACC[2],
            movement=movement,
        )
    return ts


def normalize_recording(
    ts: TimeSeries,
    *,
    movement: str = ZMAX_DEFAULT_MOVEMENT,
) -> TimeSeries:
    """Format-agnostic post-load normalize: µV conversion + optional movement."""
    ts = convert_voltage_channels_to_microvolts(ts)
    return _maybe_derive_movement(ts, movement=movement)


def load_zmax_recording(
    path: Path | str,
    *,
    movement: str = ZMAX_DEFAULT_MOVEMENT,
    channels: list[str] | None = None,
) -> LoadedRecording:
    """Load a ZMax multi-EDF directory with aliases and normalize."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(root)

    stems = zmax_stems_for(root)
    if channels is not None:
        # Map requested normalized names back to disk stems when possible.
        reverse = {v: k for k, v in ZMAX_STEM_ALIASES.items()}
        wanted_stems: list[str] = []
        for name in channels:
            if name == movement:
                continue
            stem = reverse.get(name, name)
            if stem in stems:
                wanted_stems.append(stem)
            elif name in stems:
                wanted_stems.append(name)
        # Always pull ACC if movement derivation may be needed.
        for stem in ("dX", "dY", "dZ"):
            if stem in stems and stem not in wanted_stems:
                if movement not in (channels or []) and any(
                    ch.startswith("ACC_") or ch == movement for ch in (channels or [])
                ):
                    wanted_stems.append(stem)
        stems = wanted_stems or stems

    ts = read_zmax_multi(
        root,
        stems=stems,
        stem_aliases=ZMAX_STEM_ALIASES,
        verbose="ERROR",
    )
    raw_channel_names = tuple(ts.channel_names)
    ts = normalize_recording(ts, movement=movement)
    if channels is not None:
        keep = [c for c in channels if c in ts.channel_names]
        if keep:
            ts = ts.select_channels(keep)
    return LoadedRecording(timeseries=ts, raw_channel_names=raw_channel_names)


def load_edf_recording(
    path: Path | str,
    *,
    channels: list[str] | None = None,
) -> LoadedRecording:
    """Load a single multiplexed EDF or BDF file and normalize."""
    file_path = Path(path)
    if file_path.is_dir():
        raise IsADirectoryError(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    ts = read_standard(file_path, channels=channels, verbose="ERROR")
    raw_channel_names = tuple(ts.channel_names)
    ts = normalize_recording(ts)
    return LoadedRecording(timeseries=ts, raw_channel_names=raw_channel_names)


def _nextsense_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        csvs = sorted(path.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files in NextSense directory: {path}")
        left = [p for p in csvs if "left" in p.name.lower()]
        right = [p for p in csvs if "right" in p.name.lower()]
        if left and right:
            return [left[0], right[0]]
        return csvs[:2] if len(csvs) >= 2 else csvs
    raise FileNotFoundError(path)


def load_nextsense_recording(
    path: Path | str,
    *,
    channels: list[str] | None = None,
) -> LoadedRecording:
    """Load NextSense CSV file or left/right folder and normalize."""
    from somnio.io.csv import read_nextsense

    root = Path(path)
    paths = _nextsense_paths(root)
    ts = read_nextsense(paths if len(paths) > 1 else paths[0], channels=channels)
    raw_channel_names = tuple(ts.channel_names)
    ts = normalize_recording(ts)
    return LoadedRecording(timeseries=ts, raw_channel_names=raw_channel_names)


def load_recording(config: AnalysisConfig) -> LoadedRecording:
    """Load a recording and return a normalized somnio TimeSeries."""
    path = config.recording_path
    if not path.exists():
        raise FileNotFoundError(path)

    channels = config.load_channels
    if config.format == "zmax":
        return load_zmax_recording(path, channels=channels)
    if config.format in ("edf", "bdf"):
        return load_edf_recording(path, channels=channels)
    if config.format == "nextsense":
        return load_nextsense_recording(path, channels=channels)

    raise ValueError(f"Unsupported recording format: {config.format!r}")


def inspect_recording(path: Path | str, format_name: RecordingFormat) -> RecordingInfo:
    """Return channel/duration metadata without fully loading signal arrays when possible."""
    root = Path(path)
    if format_name == "zmax":
        if not root.is_dir():
            raise NotADirectoryError(root)
        stems = zmax_stems_for(root)
        names = tuple(ZMAX_STEM_ALIASES.get(s, s.replace(" ", "_")) for s in stems)
        return RecordingInfo(
            path=root,
            format=format_name,
            channel_names=names,
            sample_rate_hz=None,
            n_samples=None,
            duration_seconds=None,
            extra={"stems": stems},
        )

    if format_name == "nextsense":
        from somnio.io.csv.nextsense import list_channels, read_metadata

        paths = _nextsense_paths(root)
        names = list_channels(paths[0])
        if len(paths) > 1:
            names = tuple(dict.fromkeys([*names, *list_channels(paths[1])]))
        meta = dict(read_metadata(paths[0]))
        rate = float(meta["eegStreamingRate"]) if "eegStreamingRate" in meta else None
        return RecordingInfo(
            path=root,
            format=format_name,
            channel_names=tuple(names),
            sample_rate_hz=rate,
            n_samples=None,
            duration_seconds=None,
            extra={"metadata": meta, "files": [str(p) for p in paths]},
        )

    if format_name in ("edf", "bdf"):
        import mne

        if not root.is_file():
            raise FileNotFoundError(root)
        reader = mne.io.read_raw_bdf if root.suffix.lower() == ".bdf" else mne.io.read_raw_edf
        raw = reader(root, preload=False, verbose="ERROR")
        rate = float(raw.info["sfreq"])
        n_times = int(raw.n_times)
        names = tuple(str(ch).strip().replace(" ", "_") for ch in raw.ch_names)
        return RecordingInfo(
            path=root,
            format=format_name,
            channel_names=names,
            sample_rate_hz=rate,
            n_samples=n_times,
            duration_seconds=n_times / rate if rate else None,
            extra={},
        )

    raise ValueError(f"Unsupported recording format: {format_name!r}")
