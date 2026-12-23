
import sounddevice as sd
from scipy.io.wavfile import write

sample_rate = 16000
duration = 5

print("JARVIS is listening...")
print("Speak something in English or Hindi.")

try:
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    write("jarvis_test.wav", sample_rate, recording)

    print("Recording completed!")

    import mlx_whisper

    print("Transcribing your voice...")

    result = mlx_whisper.transcribe(
        "jarvis_test.wav",
        path_or_hf_repo="mlx-community/whisper-base-mlx"
    )

    print("\nJARVIS understood:")
    print(result["text"])

except Exception as error:
    print("ERROR:", error)

