import subprocess
import simpleaudio as sa

test_text = "Hey my name is Nikhil Singh"

process = subprocess.run(
  [
    "piper/piper.exe",
    "-m",
    "piper/en_US-lessac-medium.onnx",
    "-f",
    "output.wav"
  ],
  input=test_text.encode("utf-8")
)

wave = sa.WaveObject.from_wave_file("output.wav")
play = wave.play()
play.wait_done()