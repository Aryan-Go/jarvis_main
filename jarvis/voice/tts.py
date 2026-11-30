"""Text-to-speech engines: macOS `say`, Microsoft Edge neural voices (free), ElevenLabs, OpenAI."""
from __future__ import annotations

import asyncio
import re
import subprocess
import tempfile
import threading

import requests

from ..config import Config

_current: subprocess.Popen | None = None
_lock = threading.Lock()
_aborted = threading.Event()


def _clean(text: str) -> str:
    text = re.sub(r"\[\[JARVIS_MCQ:.*?\]\]", "", text, flags=re.S)
    text = re.sub(r"```.*?```", " code omitted ", text, flags=re.S)
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"(?:/Users/|~/)\S+", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"[*_#`>|]", "", text).strip()


def _play(path: str) -> None:
    global _current
    with _lock:
        if _aborted.is_set():
            return
        proc = subprocess.Popen(["afplay", path])
        _current = proc
    proc.wait()


def stop() -> None:
    """Immediately stop any active or pending speech output."""
    _aborted.set()
    with _lock:
        proc = _current
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=0.1)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _say(text: str) -> None:
    global _current
    voice = Config.SAY_VOICE
    with _lock:
        if _aborted.is_set():
            return
        proc = subprocess.Popen(["say", "-r", str(Config.TTS_RATE)] + (["-v", voice] if voice else []) + [text])
        _current = proc
    proc.wait()


def _edge(text: str) -> None:
    import edge_tts
    path = tempfile.mktemp(suffix=".mp3")
    asyncio.run(edge_tts.Communicate(text, Config.TTS_VOICE, rate="+8%").save(path))
    if not _aborted.is_set():
        _play(path)


def _elevenlabs(text: str) -> None:
    r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{Config.ELEVENLABS_VOICE_ID}",
                      headers={"xi-api-key": Config.ELEVENLABS_API_KEY},
                      json={"text": text, "model_id": "eleven_flash_v2_5"}, timeout=60)
    r.raise_for_status()
    if _aborted.is_set():
        return
    path = tempfile.mktemp(suffix=".mp3")
    open(path, "wb").write(r.content)
    _play(path)


def _openai(text: str) -> None:
    r = requests.post("https://api.openai.com/v1/audio/speech", headers={"Authorization": f"Bearer {Config.OPENAI_API_KEY}"},
                      json={"model": "gpt-4o-mini-tts", "voice": Config.OPENAI_TTS_VOICE, "input": text}, timeout=60)
    r.raise_for_status()
    if _aborted.is_set():
        return
    path = tempfile.mktemp(suffix=".mp3")
    open(path, "wb").write(r.content)
    _play(path)


ENGINES = {"say": _say, "edge": _edge, "elevenlabs": _elevenlabs, "openai": _openai}


def speak(text: str) -> None:
    text = _clean(text)
    if not text:
        return
    _aborted.clear()
    try:
        ENGINES.get(Config.TTS_ENGINE, _say)(text)
    except Exception as e:  # fall back to the always-available macOS voice unless muted
        if _aborted.is_set():
            return
        print(f"[tts] {Config.TTS_ENGINE} failed ({e}); using macOS say")
        _say(text)
