"""Analysis configuration: windows, views, and format presets."""

from __future__ import annotations

import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

# Alternating L/R sequences of length ≥ 3 (no consecutive same direction).
DEFAULT_EYE_MOVEMENT_PATTERN = r"^(?!.*([LR])\1)[LR]{3,}$"

ZMAX_DEFAULT_EEG_LEFT = "EEG_L"
ZMAX_DEFAULT_EEG_RIGHT = "EEG_R"
ZMAX_DEFAULT_MOVEMENT = "MOVEMENT"
ZMAX_ACC = ("ACC_X", "ACC_Y", "ACC_Z")

NEXTSENSE_DEFAULT_EEG_LEFT = "ELW_ELC"
NEXTSENSE_DEFAULT_EEG_RIGHT = "ERW_ERC"
NEXTSENSE_ACC = ("ACC_L_X", "ACC_L_Y", "ACC_L_Z")

RecordingFormat = Literal["zmax", "edf", "bdf", "nextsense"]
ViewKind = Literal["raw", "spectrogram", "sleep", "artifacts", "eye_movement"]
WindowMode = Literal["full", "range", "edges"]

# Nightwatch exposes only the pretrained U-Sleep checkpoint and the WU-Sleep product.
SLEEP_MODELS = ("dt", "ft-am")
WuSleepModel = Literal["dt", "ft-am"]
DEFAULT_WU_SLEEP_MODEL: WuSleepModel = "ft-am"
SLEEP_MODEL_LABELS: dict[str, str] = {
    "dt": "U-Sleep EEG",
    "ft-am": "WU-Sleep",
}
WU_SLEEP_MODELS = SLEEP_MODELS
WU_SLEEP_CLASS_LABELS = ("W", "N1", "N2", "N3", "REM")

_WU_SLEEP_GITHUB_REPO = "alitsaberi/wu-sleep"
_WU_SLEEP_GITHUB_REF = "master"
_WU_SLEEP_MODEL_FILES = (
    "model.yaml",
    "keras_metadata.pb",
    "saved_model.pb",
    "variables/variables.index",
    "variables/variables.data-00000-of-00001",
)


def sleep_model_label(sleep_model: WuSleepModel | str) -> str:
    """Human-readable label for a sleep model id."""
    return SLEEP_MODEL_LABELS.get(str(sleep_model), str(sleep_model))


def default_sleep_model_cache_dir() -> Path:
    """Return the on-disk cache root for downloaded sleep SavedModels."""
    return Path.home() / ".cache" / "nightwatch" / "wu-sleep" / "model"


def discover_wu_sleep_model_root() -> Path | None:
    """Return a wu-sleep ``model/`` directory when discoverable from the install."""
    try:
        import wu_sleep
    except ImportError:
        return None

    package_dir = Path(wu_sleep.__file__).resolve().parent
    for candidate in (package_dir.parent.parent / "model", package_dir.parent / "model"):
        if any((candidate / name).is_dir() for name in SLEEP_MODELS):
            return candidate
    return None


def _is_complete_saved_model(path: Path) -> bool:
    return path.is_dir() and all((path / relative).is_file() for relative in _WU_SLEEP_MODEL_FILES)


def _normalize_sleep_model(sleep_model: WuSleepModel | str) -> WuSleepModel:
    strategy = str(sleep_model)
    # Accept a few manuscript aliases that map onto the Nightwatch product pair.
    aliases = {
        "ft-nm": "ft-am",
        "ft-noam": "ft-am",
        "wu-sleep": "ft-am",
        "usleep": "dt",
        "u-sleep": "dt",
        "u-sleep-eeg": "dt",
    }
    strategy = aliases.get(strategy.lower(), strategy)
    if strategy not in get_args(WuSleepModel):
        allowed = ", ".join(
            f"{name} ({SLEEP_MODEL_LABELS[name]})" for name in SLEEP_MODELS
        )
        raise ValueError(f"sleep_model must be one of {allowed}, got {sleep_model!r}")
    return strategy  # type: ignore[return-value]


def _download_sleep_model(strategy: WuSleepModel, dest: Path) -> Path:
    """Download one strategy SavedModel tree from the wu-sleep GitHub repo."""
    dest = dest.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    base = (
        f"https://raw.githubusercontent.com/{_WU_SLEEP_GITHUB_REPO}/"
        f"{_WU_SLEEP_GITHUB_REF}/model/{strategy}"
    )
    with tempfile.TemporaryDirectory(prefix=f"nightwatch-{strategy}-", dir=dest.parent) as tmp:
        tmp_root = Path(tmp) / strategy
        for relative in _WU_SLEEP_MODEL_FILES:
            url = f"{base}/{relative}"
            target = tmp_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    target.write_bytes(response.read())
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Failed to download sleep model {strategy!r} ({sleep_model_label(strategy)}) "
                    f"from {url}: {exc}"
                ) from exc
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(tmp_root), str(dest))
    return dest


def resolve_wu_sleep_model_path(
    model_path: Path | None,
    sleep_model: WuSleepModel | str = DEFAULT_WU_SLEEP_MODEL,
    *,
    download: bool = True,
) -> Path:
    """Resolve a sleep SavedModel directory, downloading into cache when needed.

    Resolution order when ``model_path`` is omitted:

    1. Editable / local wu-sleep ``model/<strategy>/`` tree
    2. Nightwatch cache under ``~/.cache/nightwatch/wu-sleep/model/``
    3. Download from the wu-sleep GitHub repo (unless ``download=False``)
    """
    strategy = _normalize_sleep_model(sleep_model)

    if model_path is not None:
        root = model_path.expanduser().resolve()
        strategy_dir = root / strategy
        if _is_complete_saved_model(strategy_dir):
            return strategy_dir
        if strategy_dir.is_dir():
            return strategy_dir
        if root.is_dir() and (
            (root / "model.yaml").is_file()
            or (root / "saved_model.pb").is_file()
            or (root / "variables").is_dir()
        ):
            return root
        raise FileNotFoundError(
            f"Sleep model not found at {root} or {strategy_dir}. "
            f"Pass a SavedModel directory or a parent containing {strategy}/."
        )

    discovered = discover_wu_sleep_model_root()
    if discovered is not None:
        local = discovered / strategy
        if _is_complete_saved_model(local) or local.is_dir():
            return local.resolve()

    cache_dir = default_sleep_model_cache_dir() / strategy
    if _is_complete_saved_model(cache_dir):
        return cache_dir.resolve()

    if not download:
        raise FileNotFoundError(
            f"Sleep model {strategy!r} ({sleep_model_label(strategy)}) is not available locally. "
            "Pass --model or allow automatic download."
        )

    return _download_sleep_model(strategy, cache_dir).resolve()


class WindowSpec(BaseModel):
    """Time window applied to a view before analysis."""

    mode: WindowMode = "full"
    start_s: float | None = None
    end_s: float | None = None
    edge_minutes: float | None = None

    @model_validator(mode="after")
    def _validate_mode_fields(self) -> WindowSpec:
        if self.mode == "range":
            if self.start_s is None or self.end_s is None:
                raise ValueError("range windows require start_s and end_s")
            if self.end_s <= self.start_s:
                raise ValueError("range end_s must be greater than start_s")
        if self.mode == "edges":
            if self.edge_minutes is None or self.edge_minutes <= 0:
                raise ValueError("edges windows require positive edge_minutes")
        return self


class PreprocessSpec(BaseModel):
    """Optional resample/filter for raw views.

    Filter cutoffs map to :func:`somnio.transforms.filter.apply_filter`:

    * low only → highpass
    * high only → lowpass
    * low < high → bandpass
    * low > high → bandstop

    FIR/IIR extras (``filter_numtaps``, transition bandwidths, ``filter_order``)
    are forwarded to somnio when set.
    """

    resample_hz: float | None = None
    filter_low_hz: float | None = None
    filter_high_hz: float | None = None
    filter_method: Literal["fir", "iir"] = "fir"
    filter_numtaps: int | None = None
    filter_l_trans_bandwidth: float | Literal["auto"] = "auto"
    filter_h_trans_bandwidth: float | Literal["auto"] = "auto"
    filter_order: int = 4

    def is_active(self) -> bool:
        return (
            self.resample_hz is not None
            or self.filter_low_hz is not None
            or self.filter_high_hz is not None
        )


class SpectrogramSpec(BaseModel):
    """STFT / display options for spectrogram views."""

    window_size_s: float = Field(4.0, gt=0)
    min_frequency_hz: float = Field(0.0, ge=0)
    max_frequency_hz: float = Field(30.0, gt=0)
    overlap: float = Field(
        0.0,
        ge=0,
        lt=1,
        description="Fraction of the STFT window overlapped between segments.",
    )

    @model_validator(mode="after")
    def _frequency_range(self) -> SpectrogramSpec:
        if self.max_frequency_hz <= self.min_frequency_hz:
            raise ValueError("max_frequency_hz must be greater than min_frequency_hz")
        return self


class EyeMovementSpec(BaseModel):
    """Detector thresholds / preprocess for eye-movement views (somnio defaults)."""

    preprocess: bool = True
    low_cutoff_hz: float = 0.2
    high_cutoff_hz: float = 10.0
    min_peak_amplitude_uv: float = 80.0
    max_peak_amplitude_uv: float = 550.0
    min_peak_gap_s: float = 0.5
    relative_peak_prominence: float = 0.7
    min_event_duration_s: float = 0.0
    max_event_duration_s: float = 1.2
    min_event_skewness: float = -0.3
    max_event_skewness: float = 0.3
    relative_baseline: float = 0.05
    merge: bool = True
    max_event_gap_s: float = 0.2
    min_correlation: float = 0.6
    min_amplitude_ratio: float = 0.5
    max_amplitude_ratio: float = 2.0


class ViewSpec(BaseModel):
    """One analysis/plot instance with its own channels, window, and parameters."""

    id: str
    label: str
    kind: ViewKind
    channels: list[str] = Field(default_factory=list)
    window: WindowSpec = Field(default_factory=WindowSpec)
    # raw only (legacy CLI may still attach preprocess to spectrogram views)
    preprocess: PreprocessSpec | None = None
    # spectrogram only
    spectrogram: SpectrogramSpec | None = None
    # sleep
    sleep_model: WuSleepModel | None = None
    sleep_summary: bool = True
    # artifacts (channels = EEG list; accel triad → derived movement)
    accel_channels: list[str] = Field(default_factory=list)
    # legacy / precomputed movement channel when no ACC triad is available
    movement_channel: str | None = None
    usability_model: Literal["lite", "lite_binary"] | None = None
    # eye movement (channels = [left, right]; pattern is primary; eye holds thresholds)
    eye_pattern: str | None = None
    eye_label_table: bool = True
    eye: EyeMovementSpec | None = None
    # legacy flat fields — folded into ``eye`` when present
    eye_preprocess: bool | None = None
    eye_low_hz: float | None = None
    eye_high_hz: float | None = None

    @model_validator(mode="after")
    def _fold_legacy_eye_fields(self) -> ViewSpec:
        if self.kind != "eye_movement":
            return self
        has_legacy = (
            self.eye_preprocess is not None
            or self.eye_low_hz is not None
            or self.eye_high_hz is not None
        )
        if not has_legacy:
            return self
        base = self.eye.model_dump() if self.eye is not None else EyeMovementSpec().model_dump()
        if self.eye_preprocess is not None:
            base["preprocess"] = self.eye_preprocess
        if self.eye_low_hz is not None:
            base["low_cutoff_hz"] = float(self.eye_low_hz)
        if self.eye_high_hz is not None:
            base["high_cutoff_hz"] = float(self.eye_high_hz)
        self.eye = EyeMovementSpec.model_validate(base)
        self.eye_preprocess = None
        self.eye_low_hz = None
        self.eye_high_hz = None
        return self


class AnalysisConfig(BaseModel):
    """Settings for a single recording analysis run."""

    recording_path: Path
    format: RecordingFormat = "zmax"
    load_channels: list[str] | None = None
    model_path: Path | None = None
    views: list[ViewSpec] = Field(default_factory=list)
    output_path: Path = Path("report.html")


def default_accel_channels(available: set[str] | list[str] | tuple[str, ...]) -> list[str]:
    """Return a known accelerometer triad when all three axes are present."""
    names = set(available)
    for triad in (ZMAX_ACC, NEXTSENSE_ACC):
        if all(name in names for name in triad):
            return list(triad)
    return []


def role_channels(format_name: RecordingFormat, available: set[str] | list[str]) -> dict[str, str | None]:
    """Return suggested role → channel mapping for a format when present."""
    names = set(available)
    if format_name == "zmax":
        left = ZMAX_DEFAULT_EEG_LEFT if ZMAX_DEFAULT_EEG_LEFT in names else None
        right = ZMAX_DEFAULT_EEG_RIGHT if ZMAX_DEFAULT_EEG_RIGHT in names else None
        movement = ZMAX_DEFAULT_MOVEMENT if ZMAX_DEFAULT_MOVEMENT in names else None
    elif format_name == "nextsense":
        left = NEXTSENSE_DEFAULT_EEG_LEFT if NEXTSENSE_DEFAULT_EEG_LEFT in names else None
        right = NEXTSENSE_DEFAULT_EEG_RIGHT if NEXTSENSE_DEFAULT_EEG_RIGHT in names else None
        movement = None
    else:
        left = right = movement = None
    return {"eeg_left": left, "eeg_right": right, "movement": movement}


def build_views_from_cli(
    *,
    format_name: RecordingFormat,
    channel_names: list[str] | tuple[str, ...],
    raw_channels: list[str],
    spectrogram_channels: list[str],
    sleep_channels: list[str],
    artifact_eeg_channels: list[str],
    movement_channel: str | None,
    eye_left: str | None,
    eye_right: str | None,
    edge_minutes: float,
    eye_movement_pattern: str,
    sleep_model: WuSleepModel,
    usability_model: Literal["lite", "lite_binary"],
    apply_zmax_defaults: bool = True,
    raw_preprocess: PreprocessSpec | None = None,
) -> list[ViewSpec]:
    """Build ViewSpecs from legacy CLI channel flags.

    When ``format_name`` is ``zmax`` and every view list/flag is empty, seed the
    full ZMax QC suite (same behavior as the previous empty-flag CLI).
    """
    available = list(channel_names)
    avail_set = set(available)

    if (
        apply_zmax_defaults
        and format_name == "zmax"
        and not raw_channels
        and not spectrogram_channels
        and not sleep_channels
        and not artifact_eeg_channels
        and movement_channel is None
        and eye_left is None
        and eye_right is None
    ):
        return zmax_preset_views(available)

    views: list[ViewSpec] = []
    if raw_channels:
        views.append(
            ViewSpec(
                id="raw",
                label="Raw traces",
                kind="raw",
                channels=list(raw_channels),
                preprocess=raw_preprocess,
            )
        )
    if spectrogram_channels:
        views.append(
            ViewSpec(
                id="spectrogram",
                label="Spectrogram",
                kind="spectrogram",
                channels=list(spectrogram_channels),
                preprocess=raw_preprocess,
            )
        )
    if sleep_channels:
        views.append(
            ViewSpec(
                id="sleep",
                label="Sleep scoring",
                kind="sleep",
                channels=list(sleep_channels),
                sleep_model=sleep_model,
            )
        )
    if artifact_eeg_channels:
        accel = default_accel_channels(available)
        if len(accel) == 3:
            views.append(
                ViewSpec(
                    id="artifacts",
                    label="Artifacts",
                    kind="artifacts",
                    channels=list(artifact_eeg_channels),
                    accel_channels=accel,
                    usability_model=usability_model,
                )
            )
        elif movement_channel:
            views.append(
                ViewSpec(
                    id="artifacts",
                    label="Artifacts",
                    kind="artifacts",
                    channels=list(artifact_eeg_channels),
                    movement_channel=movement_channel,
                    usability_model=usability_model,
                )
            )
    if eye_left and eye_right and eye_left in avail_set and eye_right in avail_set:
        views.append(
            ViewSpec(
                id="eye_movement",
                label="Eye movements",
                kind="eye_movement",
                channels=[eye_left, eye_right],
                window=WindowSpec(mode="edges", edge_minutes=edge_minutes),
                eye_pattern=eye_movement_pattern,
            )
        )
    return views


def zmax_preset_views(channel_names: list[str] | tuple[str, ...]) -> list[ViewSpec]:
    """ZMax QC suite preset."""
    roles = role_channels("zmax", channel_names)
    left = roles["eeg_left"]
    right = roles["eeg_right"]
    accel = default_accel_channels(channel_names)
    movement = roles["movement"]
    eeg = [name for name in (left, right) if name is not None]
    views: list[ViewSpec] = []
    if eeg:
        views.append(ViewSpec(id="raw", label="Raw traces", kind="raw", channels=list(eeg)))
        views.append(
            ViewSpec(id="spectrogram", label="Spectrogram", kind="spectrogram", channels=list(eeg))
        )
        views.append(
            ViewSpec(
                id="sleep",
                label="Sleep scoring",
                kind="sleep",
                channels=list(eeg),
                sleep_model=DEFAULT_WU_SLEEP_MODEL,
            )
        )
        if len(accel) == 3:
            views.append(
                ViewSpec(
                    id="artifacts",
                    label="Artifacts",
                    kind="artifacts",
                    channels=list(eeg),
                    accel_channels=accel,
                    usability_model="lite",
                )
            )
        elif movement:
            views.append(
                ViewSpec(
                    id="artifacts",
                    label="Artifacts",
                    kind="artifacts",
                    channels=list(eeg),
                    movement_channel=movement,
                    usability_model="lite",
                )
            )
    if left and right:
        views.append(
            ViewSpec(
                id="eye_movement",
                label="Eye movements (edges)",
                kind="eye_movement",
                channels=[left, right],
                window=WindowSpec(mode="edges", edge_minutes=30.0),
                eye_pattern=DEFAULT_EYE_MOVEMENT_PATTERN,
            )
        )
    return views


def nextsense_preset_views(channel_names: list[str] | tuple[str, ...]) -> list[ViewSpec]:
    """NextSense dual-ear EM + raw preset."""
    roles = role_channels("nextsense", channel_names)
    left = roles["eeg_left"]
    right = roles["eeg_right"]
    views: list[ViewSpec] = []
    eeg = [name for name in (left, right) if name is not None]
    if eeg:
        views.append(ViewSpec(id="raw", label="Raw traces", kind="raw", channels=list(eeg)))
        views.append(
            ViewSpec(
                id="sleep",
                label="Sleep scoring",
                kind="sleep",
                channels=list(eeg),
                sleep_model=DEFAULT_WU_SLEEP_MODEL,
            )
        )
    if left and right:
        views.append(
            ViewSpec(
                id="eye_movement",
                label="Eye movements (edges)",
                kind="eye_movement",
                channels=[left, right],
                window=WindowSpec(mode="edges", edge_minutes=30.0),
                eye_pattern=DEFAULT_EYE_MOVEMENT_PATTERN,
            )
        )
    return views


# Back-compat alias used by older tests / imports.
def apply_zmax_view_defaults(
    config: AnalysisConfig,
    channel_names: tuple[str, ...] | list[str],
) -> AnalysisConfig:
    """If ZMax and ``views`` empty, fill with the ZMax preset."""
    if config.format != "zmax" or config.views:
        return config
    return config.model_copy(update={"views": zmax_preset_views(channel_names)})
