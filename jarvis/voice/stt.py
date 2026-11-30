"""Speech-to-text: record from the microphone and transcribe.

Engines:
  whisper_mlx   - Apple Silicon GPU-accelerated Whisper via mlx-whisper (fast, offline, accurate)
  whisper_local - CPU Whisper via faster-whisper (offline)
  groq / openai - Cloud Whisper API
  google        - Free Google Web Speech API fallback
"""
from __future__ import annotations

import io
import re
import threading
import time
from typing import Callable

import numpy as np
import speech_recognition as sr

from ..config import Config

_rec = sr.Recognizer()
# Fine-tuned for natural speaking pace without cutting off mid-sentence
_rec.pause_threshold = 1.8           # Tolerate natural mid-sentence pauses before ending phrase
_rec.phrase_threshold = 0.2          # Start capturing quickly on speech onset
_rec.non_speaking_duration = 0.55    # Trailing silence buffer
_rec.energy_threshold = 280          # Base microphone sensitivity
_rec.dynamic_energy_threshold = True # Adapt to room acoustics
_rec.dynamic_energy_ratio = 1.5
_rec.dynamic_energy_adjustment_damping = 0.15

_MIN_ENERGY = 150
_MAX_ENERGY = 750

_whisper = None
_calibrated = False
_mlx_lock = threading.Lock()

# Common Whisper hallucinations on pure silence / room noise
_HALLUCINATIONS = {
    "", "you", "you.", "thank you", "thank you.", "thanks.", "thanks for watching",
    "thanks for watching.", "thank you for watching", "thank you for watching.",
    "bye", "bye.", "bye-bye.", "okay.", "ok.", "uh", "um", "hmm", "...", ".",
    "subtitles by the amara.org community", "please subscribe",
}


def _clean_transcript(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if t.lower() in _HALLUCINATIONS:
        return ""
    return t


def _audio_to_float32(audio: sr.AudioData) -> np.ndarray:
    """Convert SpeechRecognition AudioData to 16kHz mono float32 numpy array for Whisper."""
    raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def preload() -> None:
    """Warm up the local Whisper model in the background so the first command has no lag."""
    eng = Config.STT_ENGINE
    if eng == "whisper_mlx":
        def _warm():
            try:
                import mlx_whisper
                with _mlx_lock:
                    mlx_whisper.transcribe(
                        np.zeros(16000, dtype=np.float32),
                        path_or_hf_repo=Config.WHISPER_MLX_MODEL,
                        language=(Config.STT_LANGUAGE or "en")[:2],
                        condition_on_previous_text=False,
                    )
            except Exception as e:
                print(f"[stt] mlx-whisper preload warning: {e}")
        threading.Thread(target=_warm, daemon=True).start()
    elif eng == "whisper_local":
        def _warm_local():
            global _whisper
            try:
                from faster_whisper import WhisperModel
                if _whisper is None:
                    _whisper = WhisperModel(Config.WHISPER_LOCAL_MODEL, device="cpu", compute_type="int8")
            except Exception as e:
                print(f"[stt] faster-whisper preload warning: {e}")
        threading.Thread(target=_warm_local, daemon=True).start()


def calibrate(duration: float = 0.5) -> None:
    """Calibrate microphone for ambient noise in the room."""
    global _calibrated
    try:
        with sr.Microphone() as src:
            _rec.adjust_for_ambient_noise(src, duration=duration)
            _rec.energy_threshold = max(_MIN_ENERGY, min(_rec.energy_threshold, _MAX_ENERGY))
            _calibrated = True
    except Exception:
        pass


def listen(
    timeout: float = 7,
    phrase_limit: float = 60,
    on_ready: Callable[[], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Record one utterance and return its transcript ('' on silence or cancellation).

    `on_ready` is invoked only after the microphone stream is open and calibrated.
    """
    global _calibrated
    if cancel_event and cancel_event.is_set():
        return ""
    # Prevent dynamic_energy_threshold from drifting so high that normal speech is ignored
    _rec.energy_threshold = max(_MIN_ENERGY, min(_rec.energy_threshold, _MAX_ENERGY))
    with sr.Microphone() as src:
        if cancel_event and cancel_event.is_set():
            return ""
        if not _calibrated:
            _rec.adjust_for_ambient_noise(src, duration=0.4)
            _rec.energy_threshold = max(_MIN_ENERGY, min(_rec.energy_threshold, _MAX_ENERGY))
            _calibrated = True
        if cancel_event and cancel_event.is_set():
            return ""
        if on_ready is not None:
            try:
                on_ready()
            except Exception:
                pass
        deadline = time.monotonic() + max(0.5, float(timeout))
        audio = None
        while True:
            if cancel_event and cancel_event.is_set():
                return ""
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ""
            slice_timeout = min(remaining, 1.5) if cancel_event is not None else remaining
            try:
                audio = _rec.listen(src, timeout=slice_timeout, phrase_time_limit=phrase_limit)
                break
            except sr.WaitTimeoutError:
                if cancel_event is None:
                    return ""
                continue
    if audio is None or (cancel_event and cancel_event.is_set()):
        return ""
    return transcribe(audio)


def _transcribe_whisper_local(audio: sr.AudioData, lang_code: str) -> str:
    global _whisper
    from faster_whisper import WhisperModel
    samples = _audio_to_float32(audio)
    if float(np.sqrt(np.mean(samples ** 2))) < 0.004:
        return ""
    if _whisper is None:
        _whisper = WhisperModel(Config.WHISPER_LOCAL_MODEL, device="cpu", compute_type="int8")
    segs, _ = _whisper.transcribe(
        samples,
        language=lang_code,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=f"{Config.ASSISTANT_NAME}, {Config.USER_NAME}, Spotify, YouTube, WhatsApp, Chrome, Brave, VS Code, Terminal, Reminders, Calendar.",
    )
    return _clean_transcript(" ".join(s.text for s in segs))


def transcribe(audio: sr.AudioData) -> str:
    eng = Config.STT_ENGINE
    lang_code = (Config.STT_LANGUAGE or "en")[:2]
    try:
        if eng == "whisper_mlx":
            import mlx_whisper
            samples = _audio_to_float32(audio)
            # Ignore very quiet clips (RMS < 0.004) to avoid Whisper hallucinations
            if float(np.sqrt(np.mean(samples ** 2))) < 0.004:
                return ""
            with _mlx_lock:
                res = mlx_whisper.transcribe(
                    samples,
                    path_or_hf_repo=Config.WHISPER_MLX_MODEL,
                    language=lang_code,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                )
            return _clean_transcript(res.get("text", ""))

        if eng == "whisper_local":
            return _transcribe_whisper_local(audio, lang_code)

        if eng in ("openai", "groq"):
            samples = _audio_to_float32(audio)
            if float(np.sqrt(np.mean(samples ** 2))) < 0.004:
                return ""
            from openai import OpenAI
            if eng == "groq":
                try:
                    cli = OpenAI(api_key=Config.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
                    f = io.BytesIO(audio.get_wav_data())
                    f.name = "speech.wav"
                    return _clean_transcript(
                        cli.audio.transcriptions.create(
                            model="whisper-large-v3-turbo",
                            file=f,
                            language=lang_code,
                        ).text
                    )
                except Exception as ge:
                    print(f"[stt] groq failed ({ge}); falling back to whisper_local")
                    return _transcribe_whisper_local(audio, lang_code)
            cli = OpenAI(api_key=Config.OPENAI_API_KEY)
            f = io.BytesIO(audio.get_wav_data())
            f.name = "speech.wav"
            return _clean_transcript(cli.audio.transcriptions.create(model="whisper-1", file=f, language=lang_code).text)

        # Primary Google STT engine with fallback
        lang = Config.STT_LANGUAGE or "en-IN"
        try:
            text = _rec.recognize_google(audio, language=lang)
            if text and text.strip():
                return text.strip()
        except sr.UnknownValueError:
            pass

        if lang != "en-US":
            try:
                return _rec.recognize_google(audio, language="en-US").strip()
            except sr.UnknownValueError:
                return ""

        return ""
    except Exception as e:
        print(f"[stt] error: {e}")
        return ""
