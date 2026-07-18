# doyoufearme

A tiny real-time "vocal stress" meter. It listens to your microphone, calibrates
to your normal voice for a few seconds, and then prints a live, colored stress
readout for each short chunk of audio.

## What it does

For every audio chunk it measures three instantaneous acoustic features —
**volume** (RMS), **pitch** (aubio YIN, in MIDI), and **spectral centroid**
(brightness) — plus a rolling **tempo** estimate. On startup it records a short
baseline of these features from your normal speech, then scores each later chunk
*relative to that baseline* (as z-scores) and fuses them into a single arousal
score:

```
Stress [████████░░░░] +1.30  tense     V+ P+ C·  |  ~118.0 BPM
```

- `[████░░░░]` — arousal bar
- `+1.30` — fused arousal (standard deviations above your baseline)
- `calm / tense / agitated` — interpreted state
- `V/P/C` markers — which features are up (`+`), down (`-`), or neutral (`·`)
- `~BPM` — rolling tempo estimate (shown for reference, not part of the score)

Because scoring is calibrated to *your* voice and room, it adapts instead of
relying on fixed thresholds.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python filings.py                  # live microphone
python filings.py --file clip.wav  # analyze an audio file instead of the mic
```

Speak normally during the short calibration, then watch the live readout. Stop
with Ctrl+C.

Live mode needs a working microphone and native audio libraries (see below).
**`--file` mode** reads audio from a file instead, so you can try the tool (or
test it) without a microphone — and without PyAudio installed, since that import
is only needed for the mic.

The headline arousal score is exponentially smoothed (`SMOOTHING_ALPHA`) so the
label and bar respond to sustained changes instead of flickering on every chunk.

### System dependencies

- **PyAudio** needs PortAudio (`apt install portaudio19-dev` on Debian/Ubuntu,
  `brew install portaudio` on macOS).
- **aubio** may need build tools if no wheel is available for your platform.

## Status

Exploratory personal experiment. The whole program is one script, `filings.py`.
See `CLAUDE.md` for a fuller tour of how it's structured.
