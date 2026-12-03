# Nightwatch

Sleep recording quality control and review tool powered by [somnio](https://github.com/alitsaberi/somnio) and [wu-sleep](https://github.com/alitsaberi/wu-sleep).

Nightwatch loads a recording, normalizes units across formats, optionally applies global preprocess (resample/filter), then runs one or more independent **views** (raw, spectrogram, sleep scoring, artifacts, eye movements). Each view has its own channels, time window, and parameters. Results go to a Streamlit UI and a CLI HTML report.

**Supported formats:** ZMax multi-EDF directory, single-file EDF/BDF, NextSense CSV (single file or left/right pair) via somnio.

## Install

```bash
pip install .
```

Sleep scoring uses [WU-Sleep](https://github.com/alitsaberi/wu-sleep). Nightwatch exposes two models: **U-Sleep EEG** (`dt`) and **WU-Sleep** (`ft-am`). Weights download automatically into `~/.cache/nightwatch/wu-sleep/model/` on first use (or are picked up from an editable wu-sleep `model/` tree). Optional `--model` still overrides the path.

## UI

```bash
streamlit run src/nightwatch/app.py
```

1. Choose format and path — Nightwatch inspects automatically (channels / duration without always loading full arrays).
2. Optionally pick **Channels to load**, then **Load recording** (normalized to µV; ACC triad may also yield a derived `MOVEMENT` channel). The recording panel stays the same layout; load fills any missing fields and lists the loaded channels.
3. **Add view** opens a configure dialog (required fields + Advanced). Saving a view runs it immediately and shows settings, metrics, and plots in the main panel.
4. The sidebar keeps a compact overview (add/remove). Edit a view from its main-panel card.
5. Raw views own optional preprocess (resample/filter); spectrogram views own STFT/display options. Artifact views pick EEG plus a 3-axis ACC triad (movement magnitude is derived on run). Sleep views pick **U-Sleep EEG** or **WU-Sleep** (auto-download) and can toggle the sleep summary.

You can add multiple sleep views (per-channel and fusion) or multiple eye-movement views with different windows/patterns.

## CLI

Inspect channels (metadata-first for EDF/BDF/NextSense):

```bash
nightwatch inspect /path/to/recording.bdf --format bdf
nightwatch inspect /path/to/Nextsense --format nextsense
```

ZMax full default suite (no channel flags):

```bash
nightwatch run /path/to/zmax_recording \
  --format zmax \
  --sleep-model ft-am \
  --output ./report.html
```

EDF/BDF with selected views and optional load subset / resample:

```bash
nightwatch run /path/to/recording.bdf \
  --format bdf \
  --load-channels F7,FP1,FP2,F8 \
  --resample-hz 256 \
  --raw-channels F7,FP1 \
  --sleep-channels F7 \
  --sleep-model ft-am \
  --output ./report.html
```

NextSense:

```bash
nightwatch run ~/Desktop/Data/Nextsense \
  --format nextsense \
  --raw-channels ELW_ELC,ERW_ERC \
  --eye-left ELW_ELC \
  --eye-right ERW_ERC \
  --edge-minutes 30 \
  --output ./report.html
```

## Development

```bash
uv sync --group dev
pytest
```

## License

[MIT](LICENSE)
