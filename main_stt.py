import sounddevice as sd
import numpy as np
import traceback
import time
from faster_whisper import WhisperModel

TRANSCRIBE_MODEL = WhisperModel(
  "base.en",
  device="cpu",
  compute_type="int8"
)

FS = 16000
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = int(FS * CHUNK_DURATION_MS / 1000)
SILENCE_TIMEOUT = 0.75
VOLUME_THRESHOLD = 0.01

def take_input():
  try:
    print("Listening...")
    recorded_chunks = []
    speech_started = False
    last_speech_time = None

    with sd.InputStream(
      samplerate=FS,
      channels=1,
      dtype="float32",
      blocksize=CHUNK_SAMPLES
    ) as stream:
      while True:
        chunk, overflowed = stream.read(CHUNK_SAMPLES)
        chunk = chunk.flatten()
        volume = np.sqrt(np.mean(chunk ** 2))

        if volume > VOLUME_THRESHOLD:
          if not speech_started:
            print("Speech detected...")
          speech_started = True
          last_speech_time = time.time()

        if speech_started:
          recorded_chunks.append(chunk)
            
        if (
          speech_started and
          last_speech_time is not None and
          (time.time() - last_speech_time) > SILENCE_TIMEOUT
        ):
          print("Silence detected. Processing...")
          break

    if not recorded_chunks:
      return ""

    audio = np.concatenate(recorded_chunks)
    segments, info = TRANSCRIBE_MODEL.transcribe(
      audio,
      multilingual=False
    )
    user_input = " ".join(segment.text.strip() for segment in segments)

    return user_input.strip()
  except Exception:
    print(f"Error :: take_input :: {traceback.format_exc()}")
    return ""

if __name__ == "__main__":
  text = take_input()
  if text:
    print(f"\nYou said: {text}\n")