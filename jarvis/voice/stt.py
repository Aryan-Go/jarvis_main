"""Speech-to-text: record from the microphone and transcribe (Google free / local Whisper / OpenAI / Groq)."""
from __future__ import annotations

import io
import time

import speech_recognition as sr

from ..config import Config

_rec = sr.Recognizer()
# Fine-tuned for natural speaking pace without cutting off mid-sentence
_rec.pause_threshold = 1.4           # Wait 1.4s of silence before ending phrase (prevents cutting off mid-thought)
_rec.phrase_threshold = 0.2          # Start capturing immediately on speech onset (prevents missing first word)
_rec.non_speaking_duration = 0.4     # Trailing silence buffer
_rec.energy_threshold = 300          # Base microphone sensitivity
_rec.dynamic_energy_threshold = True # Adapt to room acoustics
_rec.dynamic_energy_ratio = 1.5      # Avoid drifting threshold too high
_rec.dynamic_energy_adjustment_damping = 0.15

_whisper = None
_calibrated = False


def calibrate(duration: float = 0.5) -> None:
    """Calibrate microphone for ambient noise in the room."""
    global _calibrated
    try:
        with sr.Microphone() as src:
            _rec.adjust_for_ambient_noise(src, duration=duration)
            _calibrated = True
    except Exception:
        pass


def listen(timeout: float = 7, phrase_limit: float = 30) -> str:
    """Record one utterance and return its transcript ('' on silence)."""
    global _calibrated
    with sr.Microphone() as src:
        if not _calibrated:
            _rec.adjust_for_ambient_noise(src, duration=0.4)
            _calibrated = True
        try:
            audio = _rec.listen(src, timeout=timeout, phrase_time_limit=phrase_limit)
        except sr.WaitTimeoutError:
            return ""
    return transcribe(audio)


def transcribe(audio: sr.AudioData) -> str:
    eng = Config.STT_ENGINE
    try:
        if eng == "whisper_local":
            global _whisper
            from faster_whisper import WhisperModel
            if _whisper is None:
                _whisper = WhisperModel(Config.WHISPER_LOCAL_MODEL, device="cpu", compute_type="int8")
            segs, _ = _whisper.transcribe(io.BytesIO(audio.get_wav_data()), language=Config.STT_LANGUAGE[:2])
            return " ".join(s.text for s in segs).strip()

        if eng in ("openai", "groq"):
            from openai import OpenAI
            if eng == "groq":
                cli, model = OpenAI(api_key=Config.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1"), "whisper-large-v3-turbo"
            else:
                cli, model = OpenAI(api_key=Config.OPENAI_API_KEY), "whisper-1"
            f = io.BytesIO(audio.get_wav_data())
            f.name = "speech.wav"
            return cli.audio.transcriptions.create(model=model, file=f, language=Config.STT_LANGUAGE[:2]).text.strip()

        # Primary Google STT engine with fallback for high accuracy
        lang = Config.STT_LANGUAGE or "en-IN"
        try:
            text = _rec.recognize_google(audio, language=lang)
            if text and text.strip():
                return text.strip()
        except sr.UnknownValueError:
            pass

        # Fallback to en-US if primary language didn't match (prevents dropping words on accents / tech terms)
        if lang != "en-US":
            try:
                return _rec.recognize_google(audio, language="en-US").strip()
            except sr.UnknownValueError:
                return ""

        return ""
    except Exception as e:
        print(f"[stt] error: {e}")
        return ""
