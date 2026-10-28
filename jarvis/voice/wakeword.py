"""Wake-word detection ("Jarvis" / "Hey Jarvis").

Engines:
  porcupine     - Picovoice, very accurate, built-in "jarvis" keyword (free key from console.picovoice.ai)
  openwakeword  - fully open-source, built-in "hey_jarvis" model, no key needed
  none          - button mode / direct voice activation
"""
from __future__ import annotations

import threading
import time

from ..config import Config


def _porcupine(stop_event: threading.Event | None = None) -> bool:
    import pvporcupine
    from pvrecorder import PvRecorder

    kw = Config.WAKE_WORD.lower().replace("hey ", "")
    porcupine = pvporcupine.create(access_key=Config.PICOVOICE_ACCESS_KEY, keywords=[kw])
    rec = PvRecorder(frame_length=porcupine.frame_length)
    rec.start()
    try:
        while True:
            if stop_event and stop_event.is_set():
                return False
            if porcupine.process(rec.read()) >= 0:
                return True
    finally:
        rec.stop()
        rec.delete()
        porcupine.delete()


_oww_model = None


def _openwakeword(stop_event: threading.Event | None = None) -> bool:
    global _oww_model
    import numpy as np
    import pyaudio
    from openwakeword.model import Model

    if _oww_model is None:
        try:
            import openwakeword.utils

            openwakeword.utils.download_models(["hey_jarvis"])
        except Exception:
            pass
        _oww_model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    pa = pyaudio.PyAudio()
    stream = pa.open(rate=16000, channels=1, format=pyaudio.paInt16, input=True, frames_per_buffer=1280)
    try:
        _oww_model.reset()
        thresh = min(float(getattr(Config, "WAKE_THRESHOLD", 0.5) or 0.5), 0.38)
        while True:
            if stop_event and stop_event.is_set():
                return False
            frame = np.frombuffer(stream.read(1280, exception_on_overflow=False), dtype=np.int16)
            scores = _oww_model.predict(frame)
            if max(scores.values()) > thresh:
                return True
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


def wait_for_wake_word(stop_event: threading.Event | None = None) -> bool:
    """Wait for wake word or until stop_event fires. Returns True if wake word heard, False if stopped/interrupted."""
    eng = Config.WAKE_WORD_ENGINE
    if eng == "porcupine" and Config.PICOVOICE_ACCESS_KEY:
        return _porcupine(stop_event)
    if eng in ("openwakeword", "porcupine"):
        try:
            return _openwakeword(stop_event)
        except Exception as e:
            print(f"[wake] openwakeword fallback: {e}")

    # If no wake word engine is active or if wake-word is none, wait on stop_event
    if stop_event:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.25)
        return False
    time.sleep(0.5)
    return True
