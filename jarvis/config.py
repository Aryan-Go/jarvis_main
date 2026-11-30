"""Central configuration — everything is read from the .env file."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _bool(name: str, default: bool = False) -> bool:
    return _get(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except ValueError:
        return default


# ---- LLM provider presets (all speak the OpenAI-compatible chat API) ----
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "gpt-4o", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", "GEMINI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "qwen/qwen3.8-27b", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "llama3.2:latest", ""),
    # NVIDIA-hosted open models (build.nvidia.com), e.g. Nemotron
    "nvidia": ("https://integrate.api.nvidia.com/v1", "nvidia/llama-3.3-nemotron-super-49b-v1", "NVIDIA_API_KEY"),
    # Nebius serverless inference (Token Factory) serving open models incl. NVIDIA Nemotron; override LLM_MODEL as needed
    "nebius": ("https://api.tokenfactory.nebius.com/v1/", "nvidia/Llama-3_1-Nemotron-Ultra-253B-v1", "NEBIUS_API_KEY"),
}


class Config:
    # Identity
    ASSISTANT_NAME = _get("ASSISTANT_NAME", "Jarvis")
    USER_NAME = _get("USER_NAME", "Sir")
    USER_LOCATION = _get("USER_LOCATION", "")
    TIMEZONE = _get("TIMEZONE", "")

    # LLM
    LLM_PROVIDER = _get("LLM_PROVIDER", "openai").lower()
    _base, _model, _key_env = PROVIDERS.get(LLM_PROVIDER, PROVIDERS["openai"])
    LLM_BASE_URL = _get("LLM_BASE_URL") or _base
    LLM_MODEL = _get("LLM_MODEL") or _model
    LLM_API_KEY = _get("LLM_API_KEY") or (_get(_key_env) if _key_env else "") or "ollama"
    LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", "0.3") or 0.3)
    # Vision model (for "look at my screen"). Defaults to the main model.
    VISION_MODEL = _get("VISION_MODEL") or LLM_MODEL
    MAX_AGENT_STEPS = _int("MAX_AGENT_STEPS", 25)
    OLLAMA_NUM_CTX = _int("OLLAMA_NUM_CTX", 4096)

    # Fallback LLM (used automatically when primary is unconfigured or offline)
    LLM_FALLBACK_PROVIDER = _get("LLM_FALLBACK_PROVIDER", "ollama").lower()
    _fb_base, _fb_model, _fb_key_env = PROVIDERS.get(LLM_FALLBACK_PROVIDER, PROVIDERS["ollama"])
    LLM_FALLBACK_BASE_URL = _get("LLM_FALLBACK_BASE_URL") or _fb_base
    LLM_FALLBACK_MODEL = _get("LLM_FALLBACK_MODEL") or "qwen2.5:7b"
    LLM_FALLBACK_API_KEY = _get("LLM_FALLBACK_API_KEY") or (_get(_fb_key_env) if _fb_key_env else "") or "ollama"
    OLLAMA_VISION_MODEL = _get("OLLAMA_VISION_MODEL", "qwen3-vl:8b-instruct")

    # Selective online cloud LLM (used only when local LLM gets stuck)
    LLM_CLOUD_PROVIDER = _get("LLM_CLOUD_PROVIDER", "gemini").lower()
    _cl_base, _cl_model, _cl_key_env = PROVIDERS.get(LLM_CLOUD_PROVIDER, PROVIDERS["gemini"])
    LLM_CLOUD_BASE_URL = _get("LLM_CLOUD_BASE_URL") or _cl_base
    LLM_CLOUD_MODEL = _get("LLM_CLOUD_MODEL") or _cl_model
    LLM_CLOUD_API_KEY = _get("LLM_CLOUD_API_KEY") or (_get(_cl_key_env) if _cl_key_env else "") or ""
    GROQ_SECONDARY_MODEL = _get("GROQ_SECONDARY_MODEL", "openai/gpt-oss-20b")

    # Dedicated Q&A model (normal questions & Q&A PDF/image outputs)
    QA_LLM_PROVIDER = _get("QA_LLM_PROVIDER", "gemini").lower()
    _qa_base, _qa_model, _qa_key_env = PROVIDERS.get(QA_LLM_PROVIDER, PROVIDERS["gemini"])
    QA_LLM_BASE_URL = _get("QA_LLM_BASE_URL") or _qa_base
    QA_LLM_MODEL = _get("QA_LLM_MODEL") or "gemini-2.5-flash"
    QA_LLM_FALLBACK_MODEL = _get("QA_LLM_FALLBACK_MODEL") or "gemini-2.5-flash-lite"
    QA_LLM_API_KEY = _get("QA_LLM_API_KEY") or (_get(_qa_key_env) if _qa_key_env else "") or ""

    # Safety
    CONFIRM_MODE = _get("CONFIRM_MODE", "dangerous").lower()  # always | dangerous | never

    # Voice
    WAKE_WORD_ENGINE = _get("WAKE_WORD_ENGINE", "openwakeword").lower()  # porcupine | openwakeword | none
    WAKE_WORD = _get("WAKE_WORD", "jarvis")
    PICOVOICE_ACCESS_KEY = _get("PICOVOICE_ACCESS_KEY")
    STT_ENGINE = _get("STT_ENGINE", "whisper_local").lower()  # whisper_local | whisper_mlx | google | openai | groq
    STT_LANGUAGE = _get("STT_LANGUAGE", "en-IN")
    WHISPER_LOCAL_MODEL = _get("WHISPER_LOCAL_MODEL", "small")
    WHISPER_MLX_MODEL = _get("WHISPER_MLX_MODEL", "mlx-community/whisper-large-v3-turbo")
    TTS_ENGINE = _get("TTS_ENGINE", "edge").lower()  # say | edge | elevenlabs | openai
    TTS_VOICE = _get("TTS_VOICE", "en-GB-RyanNeural")
    TTS_RATE = _int("TTS_RATE", 190)
    SAY_VOICE = _get("SAY_VOICE", "Daniel")
    OPENAI_TTS_VOICE = _get("OPENAI_TTS_VOICE", "onyx")
    WAKE_THRESHOLD = float(_get("WAKE_THRESHOLD", "0.5") or 0.5)
    FOLLOW_UP_SECONDS = float(_get("FOLLOW_UP_SECONDS", "6") or 6)
    ELEVENLABS_API_KEY = _get("ELEVENLABS_API_KEY")
    ELEVENLABS_VOICE_ID = _get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    GEMINI_API_KEY = _get("GEMINI_API_KEY")
    OPENAI_API_KEY = _get("OPENAI_API_KEY")
    GROQ_API_KEY = _get("GROQ_API_KEY")

    # Email (IMAP/SMTP — works with Gmail App Passwords, Outlook, iCloud, ...)
    EMAIL_ADDRESS = _get("EMAIL_ADDRESS")
    EMAIL_PASSWORD = _get("EMAIL_APP_PASSWORD")
    IMAP_SERVER = _get("IMAP_SERVER", "imap.gmail.com")
    IMAP_PORT = _int("IMAP_PORT", 993)
    SMTP_SERVER = _get("SMTP_SERVER", "smtp.gmail.com")
    SMTP_PORT = _int("SMTP_PORT", 465)

    # Web
    TAVILY_API_KEY = _get("TAVILY_API_KEY")
    OPENWEATHER_API_KEY = _get("OPENWEATHER_API_KEY")
    NEWS_API_KEY = _get("NEWS_API_KEY")

    # Media
    SPOTIFY_CLIENT_ID = _get("SPOTIFY_CLIENT_ID")
    SPOTIFY_CLIENT_SECRET = _get("SPOTIFY_CLIENT_SECRET")

    # Messaging
    WHATSAPP_SEND_DELAY = float(_get("WHATSAPP_SEND_DELAY", "3") or 3)
    DEFAULT_COUNTRY_CODE = _get("DEFAULT_COUNTRY_CODE", "91")

    # Telegram remote control
    TELEGRAM_BOT_TOKEN = _get("TELEGRAM_BOT_TOKEN")
    TELEGRAM_ALLOWED_USER_IDS = [
        int(x) for x in _get("TELEGRAM_ALLOWED_USER_IDS").replace(" ", "").split(",") if x.isdigit()
    ]

    # Files / storage
    DATA_DIR = Path(_get("DATA_DIR") or ROOT_DIR / "data").expanduser()
    CONTACTS_FILE = Path(_get("CONTACTS_FILE") or ROOT_DIR / "contacts.json").expanduser()
    SEARCH_ROOTS = [
        str(Path(p).expanduser()) for p in (_get("SEARCH_ROOTS") or "~").split(",") if p.strip()
    ]


Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
