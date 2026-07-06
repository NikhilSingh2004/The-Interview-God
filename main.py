import tempfile
from llama_cpp import Llama
from datetime import datetime
import traceback
import subprocess
import simpleaudio as sa
import os
from faster_whisper import WhisperModel
import sounddevice as sd
import numpy as np
import time

LLM = Llama(
    model_path="models/phi-3-mini-4k-instruct-q4_k_m.gguf",
    n_ctx=4096,
    n_threads=10,
    verbose=False
)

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

def speak(text):
  try:
    if not text.strip():
      return

    with tempfile.NamedTemporaryFile(suffix=".wav",delete=False) as tmp:
      wav_file = tmp.name

    subprocess.run(
      [
        "piper/piper.exe",
        "-m",
        "piper/en_US-lessac-medium.onnx",
        "-f",
        wav_file
      ],
      input=text.encode("utf-8"),
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL
    )

    wave = sa.WaveObject.from_wave_file(wav_file)
    play = wave.play()
    play.wait_done()
    os.remove(wav_file)
  except:
    print(f"Error :: speak :: {traceback.format_exc()}")

def main(user_input):
  try:
    if not user_input.strip():
      print("No input provided.")
      return
    
    messages = [
      {
        "role": "system",
        "content": "You are a concise assistant."
      },
      {
        "role": "user",
        "content": user_input
      }
    ]
    start_time = datetime.now()
    response = LLM.create_chat_completion(
        messages=messages,
        max_tokens=100,
        stream=True,
        stop=["<|end|>"]
    )
    
    end_time = datetime.now()
    elapsed_time = end_time - start_time
    buffer = ""
    for chunk in response:
      delta = chunk["choices"][0]["delta"]
      if "content" not in delta:
          continue
        
      token = delta["content"]
      print(token, end="", flush=True)
      buffer += token
      
      if any(p in buffer for p in [".", "!", "?"]):
        idx = max(
          buffer.rfind("."),
          buffer.rfind("!"),
          buffer.rfind("?")
        )
        sentence = buffer[:idx + 1]
        buffer = buffer[idx + 1:]
        speak(sentence)

    if buffer.strip():
      speak(buffer)

    print(f"\nTime taken: {elapsed_time}")
  except:
    print(f"Error :: main :: {traceback.format_exc()}")
    
if __name__ == "__main__":
  main(take_input())