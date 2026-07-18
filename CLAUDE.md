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
- `README.md` — currently just the project name.
- `.gitignore` — ignores `.venv`.

## How it works

`filings.py` is organized as a set of pure feature-extraction functions
followed by an inline capture loop:

- `calculate_volume(audio_data)` — RMS energy via `librosa.feature.rms`.
- `calculate_pitch(audio_data)` — fundamental pitch in MIDI units via
  `aubio.pitch` (YIN method).
- `calculate_tempo(audio_data, sr)` — BPM via `librosa.beat.beat_track`.
- `calculate_spectral_centroid(audio_data, sr)` — spectral centroid via
  `librosa.feature.spectral_centroid`; zero-pads the chunk up to a multiple of
  `n_fft` (2048) before analysis.
- `interpret_results(...)` — maps each feature to a color and builds the
  colored status line printed each iteration.

Audio capture uses PyAudio: mono, 32-bit float, 44.1 kHz, 1024-sample chunks.
The main loop reads a chunk with `exception_on_overflow=False`, converts it to a
NumPy `float32` array, runs the feature functions, and prints the result. The
loop is wrapped in `try/except KeyboardInterrupt/finally` so the stream and
PyAudio are always closed cleanly on exit.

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
- **Audio parameters are module-level constants** (`FORMAT`, `CHANNELS`,
  `RATE`, `CHUNK`). Change capture behavior there rather than hardcoding values
  inside the loop.
- **Overflow is tolerated, not fatal** — `stream.read(..., exception_on_overflow=False)`
  is intentional so a dropped buffer doesn't crash the loop. Preserve this.

## Known rough edges

The script is exploratory ("wip" in the history), so a few things are known to
be imperfect — be aware before assuming they're intentional:

- `spectral_centroid.any() > 2000` in `interpret_results` compares a boolean to
  a number; it does not do what the name suggests. Fix only if asked.
- `tempo` from `beat_track` on a single 1024-sample chunk is not a meaningful
  BPM estimate at this window size, but the code accepts it as-is.
- `matplotlib` and `librosa.display` are imported but not currently used.

When fixing bugs here, change behavior only where the task asks — this is a
personal experiment, not production code, so avoid sweeping rewrites.

## Git workflow

- Do not commit `.venv/` (already gitignored).
- Write clear, descriptive commit messages.
- Do not open a pull request unless explicitly asked.
