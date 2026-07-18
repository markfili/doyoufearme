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

# Interpretation thresholds (tune these to taste).
VOLUME_THRESHOLD = 0.5
PITCH_THRESHOLD = 60      # MIDI note
TEMPO_THRESHOLD = 120     # BPM
CENTROID_THRESHOLD = 2000  # Hz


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

def interpret_results(volume, pitch, tempo, spectral_centroid):
    # Map volume to colors
    volume_color = 'red' if volume > VOLUME_THRESHOLD else 'green'

    # Map pitch to colors
    pitch_color = 'magenta' if pitch > PITCH_THRESHOLD else 'cyan'

    # Map tempo to colors
    tempo_color = 'yellow' if tempo > TEMPO_THRESHOLD else 'blue'

    # Map spectral centroid to colors
    centroid_color = 'white' if spectral_centroid > CENTROID_THRESHOLD else 'grey'

    # Combine colors
    overall_color = f"Volume: {colored('■', volume_color)} | Pitch: {colored('■', pitch_color)} | Tempo: {colored('■', tempo_color)} | Spectral Centroid: {colored('■', centroid_color)}"

    return overall_color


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
    while True:
        # Read audio data from the stream
        audio_data = np.frombuffer(stream.read(CHUNK, exception_on_overflow = False), dtype=np.float32)

        # Keep the rolling buffer fed for tempo estimation.
        tempo_buffer.extend(audio_data)

        # Calculate features
        volume = calculate_volume(audio_data)
        pitch = calculate_pitch(audio_data)
        spectral_centroid = calculate_spectral_centroid(audio_data, RATE)

        # Tempo is estimated from the rolling buffer, and only periodically to
        # keep the loop responsive. Until enough audio has accumulated the last
        # known value (initially 0) is reused.
        chunk_count += 1
        if chunk_count % TEMPO_UPDATE_EVERY_CHUNKS == 0 and len(tempo_buffer) >= RATE:
            tempo = calculate_tempo(np.array(tempo_buffer, dtype=np.float32), RATE)

        # Interpret results and print colored output
        colored_output = interpret_results(volume, pitch, tempo, spectral_centroid)
        print(colored_output)

except KeyboardInterrupt:
    print("Interrupted by user")

finally:
    # Close the stream
    stream.stop_stream()
    stream.close()
    p.terminate()
