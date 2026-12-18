"""Speech-to-text: microphone capture and transcription via whisper_mlx, whisper_local, groq/openai, or Google."""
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
# Snappy Freefall/Skydive-style endpointing while tolerating natural speech
_rec.pause_threshold = Config.STT_PAUSE_THRESHOLD  # Default 0.95s (was 1.8s)
_rec.phrase_threshold = 0.15                       # Start capturing quickly on speech onset
_rec.non_speaking_duration = 0.35                  # Tight trailing silence buffer (was 0.55s)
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


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _clean_transcript(text: str) -> str:
    t = _normalize(text)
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


def listen(
    timeout: float = 7,
    phrase_limit: float = 60,
    on_ready: Callable[[], None] | None = None,
    cancel_event: threading.Event | None = None,
    keep_short: bool = False,
) -> str:
    """Record one utterance and return its transcript ('' on silence or cancellation).

    `on_ready` is invoked only after the microphone stream is open and calibrated.
    `keep_short` preserves short one-word answers (e.g. "ok", "yes") that the
    hallucination filter would otherwise discard — used for permission prompts.
    """
    global _calibrated
    if cancel_event and cancel_event.is_set():
        return ""
    # Prevent dynamic_energy_threshold from drifting so high that normal speech is ignored
    _rec.energy_threshold = max(_MIN_ENERGY, min(_rec.energy_threshold, _MAX_ENERGY))

    saved_pause = _rec.pause_threshold
    saved_phrase = _rec.phrase_threshold
    saved_energy = _rec.dynamic_energy_ratio
    saved_threshold = _rec.energy_threshold
    if keep_short:
        # One-word answers ("yes"/"no"/"ok") end almost immediately — snap the
        # phrase endpoint while keeping energy threshold guarded against room hum.
        _rec.pause_threshold = 0.7
        _rec.phrase_threshold = 0.1
        _rec.dynamic_energy_ratio = 1.2
        _rec.energy_threshold = max(_MIN_ENERGY, min(saved_threshold, 350))
    try:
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
    finally:
        if keep_short:
            _rec.pause_threshold = saved_pause
            _rec.phrase_threshold = saved_phrase
            _rec.dynamic_energy_ratio = saved_energy
            _rec.energy_threshold = saved_threshold
    if audio is None or (cancel_event and cancel_event.is_set()):
        return ""
    return transcribe(audio, keep_short=keep_short)


def _transcribe_whisper_local(audio: sr.AudioData, lang_code: str, keep_short: bool = False) -> str:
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
        initial_prompt=f"{Config.ASSISTANT_NAME}, {Config.USER_NAME}, Ghostty, Spotify, YouTube, WhatsApp, Chrome, Brave, VS Code, Terminal, Reminders, Calendar, new tab, split view.",
    )
    text = " ".join(s.text for s in segs)
    return _normalize(text) if keep_short else _clean_transcript(text)


def transcribe(audio: sr.AudioData, keep_short: bool = False) -> str:
    eng = Config.STT_ENGINE
    lang_code = (Config.STT_LANGUAGE or "en")[:2]

    def _finish(raw: str) -> str:
        return _normalize(raw) if keep_short else _clean_transcript(raw)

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
            return _finish(res.get("text", ""))

        if eng == "whisper_local":
            return _transcribe_whisper_local(audio, lang_code, keep_short=keep_short)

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
                    return _finish(
                        cli.audio.transcriptions.create(
                            model="whisper-large-v3-turbo",
                            file=f,
                            language=lang_code,
                        ).text
                    )
                except Exception as ge:
                    print(f"[stt] groq failed ({ge}); falling back to whisper_local")
                    return _transcribe_whisper_local(audio, lang_code, keep_short=keep_short)
            cli = OpenAI(api_key=Config.OPENAI_API_KEY)
            f = io.BytesIO(audio.get_wav_data())
            f.name = "speech.wav"
            return _finish(cli.audio.transcriptions.create(model="whisper-1", file=f, language=lang_code).text)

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
