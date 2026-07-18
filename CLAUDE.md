# CLAUDE.md

Guidance for AI assistants working in this repository.

## What this is

`doyoufearme` is a small Python experiment that captures live microphone audio
and analyzes it in real time. It reads audio in fixed-size chunks from the
default input device and, for each chunk, computes four acoustic features —
volume, pitch, tempo, and spectral centroid — then prints a colored one-line
summary to the terminal. It runs continuously until interrupted with Ctrl+C.

The entire program lives in a single script: `filings.py`. There is no package
structure, tests, or build system.

## Layout

- `filings.py` — the whole application (feature functions + capture loop).
- `requirements.txt` — pinned Python dependencies.
- `README.md` — short description of the stress meter and how to run it.
- `.gitignore` — ignores `.venv`.

## How it works

`filings.py` is organized as a set of pure feature-extraction functions, a set
of pure interpretation helpers, and I/O functions (`read_chunk`,
`collect_baseline`, `main`) that run under a `if __name__ == "__main__"` guard.

Feature extraction:

- `calculate_volume(audio_data)` — RMS energy via `librosa.feature.rms`.
- `calculate_pitch(audio_data)` — fundamental pitch in MIDI units via
  `aubio.pitch` (YIN method); returns 0 for silence/unvoiced frames.
- `calculate_tempo(audio_data, sr)` — BPM via `librosa.beat.beat_track`.
- `calculate_spectral_centroid(audio_data, sr)` — spectral centroid via
  `librosa.feature.spectral_centroid`; zero-pads the chunk up to a multiple of
  `n_fft` (2048) before analysis, then reduces the per-frame centroids to a
  single scalar (mean).

Interpretation is **calibrated, not absolute**. On startup `collect_baseline`
listens for `CALIBRATION_SECONDS` of normal speech and records the per-feature
mean and standard deviation (pitch from voiced frames only). Every chunk after
that is scored relative to that baseline:

- `zscore(value, mean, std)` — standard deviations above baseline (spread
  floored at `BASELINE_REL_FLOOR × mean` so a steady baseline can't blow it up).
- `fuse_arousal(z_volume, z_pitch, z_centroid)` — averages the available
  feature z-scores into one arousal score (louder/higher/brighter ⇒ higher).
  Pitch is `None` on unvoiced chunks and dropped from the average.
- `classify_arousal(arousal)` → `calm` / `tense` / `agitated` (`TENSE_Z`,
  `AGITATED_Z`), with a color.
- `render_bar` / `feature_marker` — the `[████░░░░]` bar and the per-feature
  `+/-/·` markers.
- `interpret_stress(...)` — assembles the colored one-line stress readout.

Volume, pitch, and spectral centroid are instantaneous per-chunk features and
drive the stress score. Tempo is different: a single 1024-sample chunk (~23 ms)
is far too short to estimate BPM, so the loop keeps a rolling buffer
(`tempo_buffer`, a `collections.deque` holding `TEMPO_BUFFER_SECONDS` of audio)
and recomputes tempo from that buffer only once per second
(`TEMPO_UPDATE_EVERY_CHUNKS`), reusing the last value in between. Tempo is shown
as a secondary raw BPM readout, **not** folded into the calibrated score (a
per-chunk BPM has no distribution to z-score against).

Audio capture uses PyAudio: mono, 32-bit float, 44.1 kHz, 1024-sample chunks.
`main` reads a chunk with `exception_on_overflow=False`, converts it to a NumPy
`float32` array, runs the feature functions, and prints the result. The loop is
wrapped in `try/except KeyboardInterrupt/finally` so the stream and PyAudio are
always closed cleanly on exit.

## Running it

This requires a working microphone and system audio libraries; it cannot run
meaningfully in a headless CI environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python filings.py
```

Stop it with Ctrl+C.

### System dependencies

Some `requirements.txt` packages need native libraries that pip does not
install:

- **PyAudio** needs PortAudio (e.g. `apt install portaudio19-dev` on Debian/
  Ubuntu, `brew install portaudio` on macOS).
- **aubio** may need build tools if a wheel is unavailable for the platform.
- `librosa` pulls in `numpy`, `scipy`, `soundfile`, etc.

## Conventions

- **Single file, no framework.** Keep new work in `filings.py` unless the
  project clearly outgrows one file; if you split it, prefer plain functions
  over premature abstraction.
- **Feature functions stay pure.** Each `calculate_*` function takes audio data
  (and sample rate where needed) and returns a value with no side effects. Keep
  new analysis functions in this same shape so they're easy to reason about and
  reuse.
- **Pinned dependencies.** Versions in `requirements.txt` are exact pins. When
  adding a dependency, pin it the same way and add the corresponding native
  library note above if it needs one.
- **Audio, calibration, and scoring settings are module-level constants**
  (`FORMAT`, `CHANNELS`, `RATE`, `CHUNK`, the `TEMPO_*` buffer settings, the
  `CALIBRATION_*` / `BASELINE_REL_FLOOR` calibration settings, and the arousal/
  bar cutoffs `TENSE_Z`, `AGITATED_Z`, `FEATURE_ELEVATED_Z`, `BAR_*`). Change
  capture and interpretation behavior there rather than hardcoding values inside
  the loop or the interpretation helpers.
- **Overflow is tolerated, not fatal** — `stream.read(..., exception_on_overflow=False)`
  is intentional so a dropped buffer doesn't crash the loop. Preserve this.

## Known rough edges

The script is exploratory ("wip" in the history), so be aware of these before
assuming behavior is fully tuned:

- The stress score is **relative to the startup baseline**, so it only means
  what it should if the calibration window is representative — capture it while
  speaking normally, not during silence. The arousal cutoffs (`TENSE_Z`,
  `AGITATED_Z`) are still hand-picked and may want tuning per use.
- Arousal fuses volume, pitch, and spectral centroid only; tempo is displayed
  but not scored. This is a deliberate prototype simplification, not a bug.
- Running librosa STFT/beat-tracking on every chunk is CPU-heavy; overflows are
  deliberately swallowed (`exception_on_overflow=False`) rather than resolved,
  so the print rate can lag the audio on slower machines.

When fixing bugs here, change behavior only where the task asks — this is a
personal experiment, not production code, so avoid sweeping rewrites.

## Git workflow

- Do not commit `.venv/` (already gitignored).
- Write clear, descriptive commit messages.
- Do not open a pull request unless explicitly asked.
