"""Streaming mic capture with fast partial transcripts and early actions while speaking."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np
import speech_recognition as sr

from ..config import Config
from . import stt

_RATE = 16000
_CHUNK = 640  # 40ms frames at 16kHz

_EARLY_APPS: dict[str, str] = {
    "spotify": "Spotify",
    "safari": "Safari",
    "brave": "Brave Browser",
    "brave browser": "Brave Browser",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "arc": "Arc",
    "firefox": "Firefox",
    "finder": "Finder",
    "terminal": "Terminal",
    "notes": "Notes",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "reminders": "Reminders",
    "music": "Music",
    "apple music": "Music",
    "messages": "Messages",
    "whatsapp": "WhatsApp",
    "mail": "Mail",
    "settings": "System Settings",
    "system settings": "System Settings",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "slack": "Slack",
    "discord": "Discord",
}

_EARLY_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "google": "https://www.google.com",
    "reddit": "https://www.reddit.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.in",
    "linkedin": "https://www.linkedin.com",
    "wikipedia": "https://www.wikipedia.org",
}

_EARLY_RE = re.compile(
    r"\b(?:open|launch|switch\s+to|go\s+to)\s+(?:the\s+)?([a-z][a-z0-9 ]{1,20})\b",
    re.I,
)

_partial_model = None
_partial_lock = threading.Lock()


def _get_partial_whisper():
    """Return a fast local faster-whisper model (tiny/base or already-loaded stt model)."""
    global _partial_model
    if stt._whisper is not None:
        return stt._whisper
    with _partial_lock:
        if _partial_model is None:
            from faster_whisper import WhisperModel

            _partial_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        return _partial_model


def preload_partial_model() -> None:
    """Warm up the lightweight partial-STT model in a background thread."""
    if not Config.LIVE_PARTIAL_STT:
        return

    def _warm():
        try:
            _get_partial_whisper()
        except Exception as e:
            print(f"[live_stt] partial model preload skipped: {e}", file=sys.stderr)

    threading.Thread(target=_warm, name="jarvis-partial-stt-warm", daemon=True).start()


def extract_early_action(partial_text: str) -> tuple[str, str, str] | None:
    """Detect a safe, idempotent early action from an in-progress partial transcript.

    Returns (kind, target, display_label) where kind in {'app', 'url'}, or None.
    """
    low = re.sub(r"[^\w\s]", " ", (partial_text or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    if not low:
        return None
    for m in _EARLY_RE.finditer(low):
        phrase = m.group(1).strip()
        words = phrase.split()
        # Check longest matching prefix (2 words then 1 word)
        for n in (2, 1):
            if len(words) >= n:
                cand = " ".join(words[:n])
                if cand in _EARLY_APPS:
                    app_name = _EARLY_APPS[cand]
                    return ("app", app_name, f"Opening {app_name}")
                if cand in _EARLY_SITES:
                    return ("url", _EARLY_SITES[cand], f"Opening {cand.title()}")
    return None


def fire_early_action(kind: str, target: str) -> None:
    """Execute a safe early action non-blockingly so the app is ready before speech ends."""
    try:
        if kind == "app":
            subprocess.Popen(
                ["open", "-a", target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif kind == "url":
            subprocess.Popen(
                ["open", target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass


def _transcribe_partial(pcm_bytes: bytes) -> str:
    try:
        model = _get_partial_whisper()
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) < int(_RATE * 0.4):
            return ""
        segs, _ = model.transcribe(
            samples,
            language="en",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(s.text for s in segs).strip()
    except Exception:
        return ""


def listen_streaming(
    timeout: float = 7.0,
    phrase_limit: float = 35.0,
    on_ready: Callable[[], None] | None = None,
    on_early_action: Callable[[str, str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Record speech via PyAudio, firing safe early actions mid-sentence while you speak.

    Falls back cleanly to `stt.listen()` if PyAudio is unavailable.
    """
    if cancel_event and cancel_event.is_set():
        return ""
    try:
        import pyaudio
    except Exception:
        return stt.listen(
            timeout=timeout,
            phrase_limit=phrase_limit,
            on_ready=on_ready,
            cancel_event=cancel_event,
        )

    pa = None
    stream = None
    try:
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=_RATE,
            input=True,
            frames_per_buffer=_CHUNK,
        )
    except Exception:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
        return stt.listen(
            timeout=timeout,
            phrase_limit=phrase_limit,
            on_ready=on_ready,
            cancel_event=cancel_event,
        )

    frames: list[bytes] = []
    pre_roll: list[bytes] = []
    speech_started = False
    early_fired = False
    partial_busy = threading.Event()
    pause_limit = max(0.55, min(float(Config.STT_PAUSE_THRESHOLD), 0.9))

    try:
        # Quick 160ms ambient floor sample (4 chunks)
        noise_vals: list[float] = []
        for _ in range(4):
            if cancel_event and cancel_event.is_set():
                return ""
            data = stream.read(_CHUNK, exception_on_overflow=False)
            arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            noise_vals.append(float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0)
        ambient = float(np.median(noise_vals)) if noise_vals else 200.0
        speech_thresh = max(260.0, min(ambient * 2.2, 900.0))

        if on_ready is not None:
            try:
                on_ready()
            except Exception:
                pass

        t_listen_start = time.monotonic()
        t_speech_start = 0.0
        t_last_voice = 0.0
        t_last_partial = 0.0

        def _run_partial(buf: bytes) -> None:
            nonlocal early_fired
            try:
                txt = _transcribe_partial(buf)
                if not txt or early_fired or (cancel_event and cancel_event.is_set()):
                    return
                early = extract_early_action(txt)
                if early:
                    early_fired = True
                    kind, target, label = early
                    print(f"[live_stt] Early action mid-speech: {label} (partial={txt!r})", file=sys.stderr)
                    fire_early_action(kind, target)
                    if on_early_action is not None:
                        try:
                            on_early_action(kind, target, label)
                        except Exception:
                            pass
            finally:
                partial_busy.clear()

        while True:
            if cancel_event and cancel_event.is_set():
                return ""
            now = time.monotonic()
            if not speech_started and (now - t_listen_start) > timeout:
                return ""
            if speech_started and (now - t_speech_start) > phrase_limit:
                break

            data = stream.read(_CHUNK, exception_on_overflow=False)
            arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0

            if not speech_started:
                pre_roll.append(data)
                if len(pre_roll) > 6:
                    pre_roll.pop(0)
                if rms >= speech_thresh:
                    speech_started = True
                    t_speech_start = now
                    t_last_voice = now
                    t_last_partial = now
                    frames.extend(pre_roll)
                    pre_roll.clear()
            else:
                frames.append(data)
                if rms >= speech_thresh * 0.75:
                    t_last_voice = now
                elif (now - t_last_voice) >= pause_limit:
                    break

                # Fire a non-blocking partial check every ~0.65s while user is still talking
                if (
                    not early_fired
                    and not partial_busy.is_set()
                    and (now - t_speech_start) >= 0.7
                    and (now - t_last_partial) >= 0.65
                ):
                    t_last_partial = now
                    partial_busy.set()
                    snap = b"".join(frames)
                    threading.Thread(target=_run_partial, args=(snap,), daemon=True).start()
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        try:
            pa.terminate()
        except Exception:
            pass

    if not frames or (cancel_event and cancel_event.is_set()):
        return ""
    pcm = b"".join(frames)
    audio = sr.AudioData(pcm, _RATE, 2)
    return stt.transcribe(audio)
