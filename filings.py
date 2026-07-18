import collections

import pyaudio
import numpy as np
import librosa
import aubio
from termcolor import colored  # Install the 'termcolor' library for colored text


# Audio parameters
FORMAT = pyaudio.paFloat32
CHANNELS = 1
RATE = 44100
CHUNK = 1024

# Tempo needs several seconds of context to be meaningful, so a single CHUNK
# is far too short. We keep a rolling buffer of the most recent audio and
# estimate tempo from that instead of from one chunk.
TEMPO_BUFFER_SECONDS = 4
TEMPO_BUFFER_SAMPLES = RATE * TEMPO_BUFFER_SECONDS
# beat tracking over a multi-second buffer is expensive, so only recompute it
# roughly once per second rather than on every chunk.
TEMPO_UPDATE_EVERY_CHUNKS = max(1, RATE // CHUNK)

# --- Calibration & stress-score settings -----------------------------------
# On startup we listen for a few seconds of "normal" speech and record the
# per-feature mean/spread. Everything after that is interpreted RELATIVE to
# this baseline (as z-scores), so the tool adapts to a given voice and room
# instead of relying on hand-tuned absolute thresholds.
CALIBRATION_SECONDS = 8
CALIBRATION_CHUNKS = max(1, int(RATE / CHUNK * CALIBRATION_SECONDS))
# A quiet, steady baseline can have near-zero spread; floor the spread at this
# fraction of the mean so a tiny std doesn't blow z-scores up to infinity.
BASELINE_REL_FLOOR = 0.1

# Fused-arousal cutoffs, in standard deviations above the personal baseline.
TENSE_Z = 0.6
AGITATED_Z = 1.5
# Per-feature elevation marker cutoff (how far from baseline counts as "up").
FEATURE_ELEVATED_Z = 0.6

# Stress bar rendering: map an arousal z-score in [BAR_MIN, BAR_MAX] to a bar.
BAR_WIDTH = 12
BAR_MIN = -1.0
BAR_MAX = 3.0


# --- Pure feature-extraction functions -------------------------------------

# Function to calculate volume
def calculate_volume(audio_data):
    return np.mean(librosa.feature.rms(y=audio_data))

# Function to calculate pitch
def calculate_pitch(audio_data):
    pitch_o = aubio.pitch(method="yin", buf_size=1024, hop_size=1024)
    pitch_o.set_unit("midi")
    pitch_o.set_tolerance(0.8)
    return pitch_o(audio_data)[0]

# Function to calculate tempo
def calculate_tempo(audio_data, sr):
    tempo, _ = librosa.beat.beat_track(y=audio_data, sr=sr)
    return float(np.atleast_1d(tempo)[0])

# Function to calculate spectral centroid
def calculate_spectral_centroid(audio_data, sr):
    # Calculate the required padding based on n_fft
    n_fft=2048
    signal_length = len(audio_data)
    needed_padding = n_fft - (signal_length % n_fft)

    # Apply zero-padding to the input signal
    padded_audio = np.pad(audio_data, (0, needed_padding), 'constant')

    # Calculate spectral centroid using the padded signal
    spectral_centroid = librosa.feature.spectral_centroid(y=padded_audio, sr=sr)[0]

    # Reduce the per-frame centroids to a single representative value so the
    # rest of the pipeline works with a scalar like the other features.
    return float(np.mean(spectral_centroid))


# --- Calibrated interpretation (pure helpers) ------------------------------

def zscore(value, mean, std):
    """How many standard deviations `value` sits above the baseline mean.

    The spread is floored at a fraction of the mean so a very steady baseline
    (tiny std) doesn't produce absurdly large z-scores.
    """
    spread = max(std, abs(mean) * BASELINE_REL_FLOOR)
    if spread <= 0:
        return 0.0
    return (value - mean) / spread

def fuse_arousal(z_volume, z_pitch, z_centroid):
    """Combine the calibrated features into a single arousal score.

    Louder, higher-pitched and brighter (higher spectral centroid) speech all
    correlate with tension/arousal, so each raw z-score already points the
    right way and we simply average the ones available this chunk. `z_pitch`
    is None on unvoiced chunks (silence) and is left out of the average.
    """
    terms = [z_volume, z_centroid]
    if z_pitch is not None:
        terms.append(z_pitch)
    return sum(terms) / len(terms)

def classify_arousal(arousal):
    """Map a fused arousal z-score to a (label, color) pair."""
    if arousal >= AGITATED_Z:
        return "agitated", "red"
    if arousal >= TENSE_Z:
        return "tense", "yellow"
    return "calm", "green"

def render_bar(fraction, width=BAR_WIDTH):
    fraction = min(1.0, max(0.0, fraction))
    filled = int(round(fraction * width))
    return "█" * filled + "░" * (width - filled)

def feature_marker(z):
    """A small +/-/· glyph showing whether one feature is up vs its baseline."""
    if z is None:
        return colored("·", "grey")  # unvoiced / unavailable this chunk
    if z >= FEATURE_ELEVATED_Z:
        return colored("+", "red")
    if z <= -FEATURE_ELEVATED_Z:
        return colored("-", "blue")
    return colored("·", "grey")

def interpret_stress(volume, pitch, centroid, baseline):
    """Build the colored one-line stress readout for a single chunk."""
    v_mean, v_std = baseline["volume"]
    p_mean, p_std = baseline["pitch"]
    c_mean, c_std = baseline["centroid"]

    z_volume = zscore(volume, v_mean, v_std)
    z_centroid = zscore(centroid, c_mean, c_std)
    # Only score pitch when this chunk is voiced and we have a pitch baseline.
    z_pitch = zscore(pitch, p_mean, p_std) if pitch > 0 and p_mean > 0 else None

    arousal = fuse_arousal(z_volume, z_pitch, z_centroid)
    label, color = classify_arousal(arousal)

    fraction = (arousal - BAR_MIN) / (BAR_MAX - BAR_MIN)
    bar = render_bar(fraction)

    markers = (f"V{feature_marker(z_volume)} "
               f"P{feature_marker(z_pitch)} "
               f"C{feature_marker(z_centroid)}")

    return (f"Stress [{bar}] {arousal:+.2f}  "
            f"{colored(label.ljust(8), color)}  {markers}")


# --- Audio I/O -------------------------------------------------------------

def read_chunk(stream):
    """Read one CHUNK of mono float32 audio, tolerating input overflows."""
    raw = stream.read(CHUNK, exception_on_overflow=False)
    return np.frombuffer(raw, dtype=np.float32)

def collect_baseline(stream, tempo_buffer):
    """Listen for CALIBRATION_SECONDS and record per-feature mean/std.

    Pitch is collected only from voiced frames (aubio reports 0 MIDI for
    silence/unvoiced), so the pitch baseline reflects actual speech.
    """
    print(f"Calibrating for {CALIBRATION_SECONDS}s — speak normally…")
    volumes, pitches, centroids = [], [], []
    for _ in range(CALIBRATION_CHUNKS):
        audio = read_chunk(stream)
        tempo_buffer.extend(audio)
        volumes.append(calculate_volume(audio))
        pitch = calculate_pitch(audio)
        if pitch > 0:
            pitches.append(pitch)
        centroids.append(calculate_spectral_centroid(audio, RATE))

    baseline = {
        "volume": (float(np.mean(volumes)), float(np.std(volumes))),
        "pitch": (float(np.mean(pitches)), float(np.std(pitches))) if pitches else (0.0, 0.0),
        "centroid": (float(np.mean(centroids)), float(np.std(centroids))),
    }
    print("Baseline set. Listening — Ctrl+C to stop.\n")
    return baseline


def main():
    # Initialize PyAudio
    p = pyaudio.PyAudio()

    # Open stream
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    # Rolling buffer of recent samples, used only for the tempo estimate.
    tempo_buffer = collections.deque(maxlen=TEMPO_BUFFER_SAMPLES)
    tempo = 0.0
    chunk_count = 0

    try:
        baseline = collect_baseline(stream, tempo_buffer)

        while True:
            audio_data = read_chunk(stream)

            # Keep the rolling buffer fed for tempo estimation.
            tempo_buffer.extend(audio_data)

            # Instantaneous per-chunk features drive the calibrated stress score.
            volume = calculate_volume(audio_data)
            pitch = calculate_pitch(audio_data)
            centroid = calculate_spectral_centroid(audio_data, RATE)

            # Tempo is estimated from the rolling buffer, and only periodically to
            # keep the loop responsive. It is shown as a secondary raw readout
            # rather than folded into the stress score: a per-chunk BPM has no
            # distribution to calibrate a z-score against.
            chunk_count += 1
            if chunk_count % TEMPO_UPDATE_EVERY_CHUNKS == 0 and len(tempo_buffer) >= RATE:
                tempo = calculate_tempo(np.array(tempo_buffer, dtype=np.float32), RATE)

            line = interpret_stress(volume, pitch, centroid, baseline)
            print(f"{line}  |  ~{tempo:5.1f} BPM")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Close the stream
        stream.stop_stream()
        stream.close()
        p.terminate()


if __name__ == "__main__":
    main()
