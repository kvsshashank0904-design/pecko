"""
"Hey JARVIS" wake word, using openWakeWord's ready-made hey_jarvis model (runs on onnxruntime, ~5% of one
CPU core). The first run downloads the small model files (~10 MB) into the openwakeword package folder.

    python wakeword.py     # test: say "hey jarvis" and watch the score
"""

import sys
import types

import numpy as np
import sounddevice as sd

# openwakeword's __init__ imports a training helper that needs scipy + scikit-learn (~60 MB we don't need).
sys.modules.setdefault("openwakeword.custom_verifier_model",
                       types.SimpleNamespace(train_custom_verifier=None))
import openwakeword  # noqa: E402
from openwakeword.model import Model  # noqa: E402
from openwakeword.utils import download_models  # noqa: E402

NAME = "hey_jarvis_v0.1"
RATE, BLOCK = 16000, 1280  # openWakeWord works on 80 ms blocks of 16 kHz audio


class WakeWord:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        try:
            self.model = Model(wakeword_models=[NAME], inference_framework="onnx")
        except Exception:
            print("Downloading the wake-word model (~10 MB, one time)...")
            download_models([NAME])
            self.model = Model(wakeword_models=[NAME], inference_framework="onnx")

    def wait(self, show_score: bool = False) -> None:
        """Block until someone says "hey jarvis"."""
        self.model.reset()
        with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=BLOCK) as stream:
            while True:
                audio, _ = stream.read(BLOCK)
                score = max(self.model.predict(audio[:, 0]).values())
                if show_score and score > 0.05:
                    print(f"  score {score:.2f}", end="\r")
                if score >= self.threshold:
                    return


if __name__ == "__main__":
    ww = WakeWord()
    print('Say "hey jarvis" (Ctrl-C to stop)...')
    while True:
        ww.wait(show_score=True)
        print("\nWake word heard!")
