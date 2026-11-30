"""Wake-word & audio trigger detection ("Hey Jarvis" / Double-Clap).

Engines:
  clap          - 100% local zero-latency double-clap detector (no key/model needed)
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


class ClapDetector:
    """Detect a crisp double hand-clap using adaptive noise floor, crest factor, and 1-7 kHz energy."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_size: int = 512,
        min_rms: float = 900.0,
        spike_ratio: float = 4.5,
        min_crest: float = 2.2,
        min_hf_ratio: float = 0.35,
        min_gap: float = 0.15,
        max_gap: float = 0.75,
        refractory: float = 0.10,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.min_rms = min_rms
        self.spike_ratio = spike_ratio
        self.min_crest = min_crest
        self.min_hf_ratio = min_hf_ratio
        self.min_gap = min_gap
        self.max_gap = max_gap
        self.refractory = refractory
        self._noise_floor = 0.0
        self._frames = 0
        self._first_clap_ts = 0.0
        self._last_clap_ts = 0.0

    def reset(self) -> None:
        self._first_clap_ts = 0.0
        self._last_clap_ts = 0.0

    def process_frame(self, samples, now: float | None = None) -> bool:
        import numpy as np

        ts = time.monotonic() if now is None else float(now)
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return False
        rms = float(np.sqrt(np.mean(arr * arr)))
        peak = float(np.max(np.abs(arr)))

        if self._frames == 0:
            self._noise_floor = rms
        self._frames += 1
        if self._frames <= 10:
            self._noise_floor = 0.94 * self._noise_floor + 0.06 * rms
            return False

        if self._first_clap_ts and (ts - self._first_clap_ts) > self.max_gap:
            self._first_clap_ts = 0.0

        threshold = max(self.min_rms, self._noise_floor * self.spike_ratio)
        crest = peak / (rms + 1e-6)
        is_clap = False
        if rms > threshold and crest >= self.min_crest:
            spec = np.abs(np.fft.rfft(arr)) ** 2
            freqs = np.fft.rfftfreq(len(arr), d=1.0 / self.sample_rate)
            total_e = float(np.sum(spec)) + 1e-9
            hf_e = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 7000.0)]))
            if (hf_e / total_e) >= self.min_hf_ratio:
                is_clap = True

        if not is_clap:
            self._noise_floor = 0.94 * self._noise_floor + 0.06 * rms
            return False

        if self._last_clap_ts and (ts - self._last_clap_ts) < self.refractory:
            return False

        self._last_clap_ts = ts
        if not self._first_clap_ts:
            self._first_clap_ts = ts
            return False

        gap = ts - self._first_clap_ts
        if self.min_gap <= gap <= self.max_gap:
            self._first_clap_ts = 0.0
            return True

        self._first_clap_ts = ts
        return False


def _clap_wake(stop_event: threading.Event | None = None) -> bool:
    import numpy as np
    import pyaudio

    detector = ClapDetector()
    pa = pyaudio.PyAudio()
    stream = pa.open(
        rate=detector.sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=detector.frame_size,
    )
    try:
        while True:
            if stop_event and stop_event.is_set():
                return False
            raw = stream.read(detector.frame_size, exception_on_overflow=False)
            frame = np.frombuffer(raw, dtype=np.int16)
            if detector.process_frame(frame):
                return True
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


def wait_for_wake_word(stop_event: threading.Event | None = None) -> bool:
    """Wait for wake trigger (double clap or wake word) or until stop_event fires."""
    eng = Config.WAKE_WORD_ENGINE
    if eng == "clap":
        try:
            return _clap_wake(stop_event)
        except Exception as e:
            print(f"[wake] clap detector error: {e}")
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
