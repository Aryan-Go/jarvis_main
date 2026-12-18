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
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash-lite", "GEMINI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "qwen/qwen3.8-27b", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "llama3.2:latest", ""),
    # Apple Silicon native local MLX server (mlx_lm.server --port 8080)
    "mlx": ("http://localhost:8080/v1", "mlx-community/Qwen3-8B-4bit", ""),
    # Free ultra-fast / fallback cloud providers (OpenAI-compatible)
    "cerebras": ("https://api.cerebras.ai/v1", "llama3.1-8b", "CEREBRAS_API_KEY"),
    "sambanova": ("https://api.sambanova.ai/v1", "Meta-Llama-3.3-70B-Instruct", "SAMBANOVA_API_KEY"),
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

    # LLM (2-model Skydive/Freefall architecture: Gemini Live + fast Worker model)
    LLM_PROVIDER = _get("LLM_PROVIDER", "gemini").lower()
    _base, _model, _key_env = PROVIDERS.get(LLM_PROVIDER, PROVIDERS["gemini"])
    LLM_BASE_URL = _get("LLM_BASE_URL") or _base
    LLM_MODEL = _get("LLM_MODEL") or _model
    LLM_API_KEY = _get("LLM_API_KEY") or (_get(_key_env) if _key_env else "") or "ollama"
    LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", "0.3") or 0.3)
    # Vision model (for "look at my screen"). Defaults to the main model.
    VISION_MODEL = _get("VISION_MODEL") or LLM_MODEL
    MAX_AGENT_STEPS = _int("MAX_AGENT_STEPS", 25)
    OLLAMA_NUM_CTX = _int("OLLAMA_NUM_CTX", 4096)
    CONTEXT_CHARS = _int("CONTEXT_CHARS", 0)
    TOOL_RESULT_CHARS = _int("TOOL_RESULT_CHARS", 4000)

    # Fallback LLM (used automatically when primary is unconfigured or offline)
    LLM_FALLBACK_PROVIDER = _get("LLM_FALLBACK_PROVIDER", "ollama").lower()
    _fb_base, _fb_model, _fb_key_env = PROVIDERS.get(LLM_FALLBACK_PROVIDER, PROVIDERS["ollama"])
    LLM_FALLBACK_BASE_URL = _get("LLM_FALLBACK_BASE_URL") or _fb_base
    LLM_FALLBACK_MODEL = _get("LLM_FALLBACK_MODEL") or "qwen2.5:7b"
    LLM_FALLBACK_API_KEY = _get("LLM_FALLBACK_API_KEY") or (_get(_fb_key_env) if _fb_key_env else "") or "ollama"
    OLLAMA_VISION_MODEL = _get("OLLAMA_VISION_MODEL", "gemma4:e2b")

    # Selective online cloud LLM (used only when local LLM gets stuck)
    LLM_CLOUD_PROVIDER = _get("LLM_CLOUD_PROVIDER", "gemini").lower()
    _cl_base, _cl_model, _cl_key_env = PROVIDERS.get(LLM_CLOUD_PROVIDER, PROVIDERS["gemini"])
    LLM_CLOUD_BASE_URL = _get("LLM_CLOUD_BASE_URL") or _cl_base
    LLM_CLOUD_MODEL = _get("LLM_CLOUD_MODEL") or _cl_model
    LLM_CLOUD_API_KEY = _get("LLM_CLOUD_API_KEY") or (_get(_cl_key_env) if _cl_key_env else "") or ""
    GROQ_SECONDARY_MODEL = _get("GROQ_SECONDARY_MODEL", "openai/gpt-oss-20b")
    GROQ_MODEL_POOL = [
        m.strip() for m in _get(
            "GROQ_MODEL_POOL",
            "qwen/qwen3.8-27b,openai/gpt-oss-120b,openai/gpt-oss-20b",
        ).split(",") if m.strip()
    ]
    GEMINI_MODEL_POOL = [
        m.strip() for m in _get(
            "GEMINI_MODEL_POOL",
            "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash,gemini-flash-lite-latest",
        ).split(",") if m.strip()
    ]

    # Dedicated Q&A model (normal questions & Q&A PDF/image outputs)
    QA_LLM_PROVIDER = _get("QA_LLM_PROVIDER", "gemini").lower()
    _qa_base, _qa_model, _qa_key_env = PROVIDERS.get(QA_LLM_PROVIDER, PROVIDERS["gemini"])
    QA_LLM_BASE_URL = _get("QA_LLM_BASE_URL") or _qa_base
    QA_LLM_MODEL = _get("QA_LLM_MODEL") or "gemini-3.5-flash-lite"
    QA_LLM_FALLBACK_MODEL = _get("QA_LLM_FALLBACK_MODEL") or "gemini-3.1-flash-lite"
    QA_LLM_API_KEY = _get("QA_LLM_API_KEY") or (_get(_qa_key_env) if _qa_key_env else "") or ""

    # Skydive/Freefall-style UI control
    AGENT_FAST_MODE = _bool("AGENT_FAST_MODE", True)
    UI_BACKGROUND_MODE = _bool("UI_BACKGROUND_MODE", True)
    UI_DRY_RUN = _bool("UI_DRY_RUN", False)
    UI_STREAM_ACTIONS = _bool("UI_STREAM_ACTIONS", True)
    DIRECT_VISION_BRAIN = _bool("DIRECT_VISION_BRAIN", True)
    CONTINUOUS_BARGE_IN = _bool("CONTINUOUS_BARGE_IN", True)
    GEMINI_LIVE_MODE = _bool("GEMINI_LIVE_MODE", True)
    GEMINI_LIVE_MODEL = _get("GEMINI_LIVE_MODEL", "gemini-4-live")
    LIVE_PUSH_TO_TALK = _bool("LIVE_PUSH_TO_TALK", True)
    SCREEN_WATCHER_ENABLED = _bool("SCREEN_WATCHER_ENABLED", True)
    LIVE_PARTIAL_STT = _bool("LIVE_PARTIAL_STT", True)
    STT_PAUSE_THRESHOLD = float(_get("STT_PAUSE_THRESHOLD", "0.95") or 0.95)

    # Safety
    CONFIRM_MODE = _get("CONFIRM_MODE", "dangerous").lower()  # always | dangerous | never

    # Voice
    WAKE_WORD_ENGINE = _get("WAKE_WORD_ENGINE", "openwakeword").lower()  # clap | porcupine | openwakeword | none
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
    ELEVENLABS_API_KEY = _get("ELEVENLABS_API_KEY")
    ELEVENLABS_VOICE_ID = _get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    GEMINI_API_KEY = _get("GEMINI_API_KEY")
    OPENAI_API_KEY = _get("OPENAI_API_KEY")
    GROQ_API_KEY = _get("GROQ_API_KEY")
    OPENROUTER_API_KEY = _get("OPENROUTER_API_KEY")
    CEREBRAS_API_KEY = _get("CEREBRAS_API_KEY")
    SAMBANOVA_API_KEY = _get("SAMBANOVA_API_KEY")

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


BUILTIN_MODELS: list[dict] = [
    {"id": "qwen/qwen3.8-27b", "provider": "groq", "role": "execution", "min_ram_gb": 0, "notes": "Ultra-fast cloud tool execution (~0.11s)"},
    {"id": "openai/gpt-oss-120b", "provider": "groq", "role": "execution", "min_ram_gb": 0, "notes": "Large Groq reasoning & execution pool member (~0.40s)"},
    {"id": "openai/gpt-oss-20b", "provider": "groq", "role": "execution", "min_ram_gb": 0, "notes": "Fast Groq execution pool member (~0.15s)"},
    {"id": "gemini-3.5-flash-lite", "provider": "gemini", "role": "qa", "min_ram_gb": 0, "notes": "Fastest Gemini 3.5 decision, JSON overflow & Q&A model"},
    {"id": "gemini-3.1-flash-lite", "provider": "gemini", "role": "qa", "min_ram_gb": 0, "notes": "Ultra-fast Gemini 3.1 pool member (~0.70s)"},
    {"id": "gemini-2.5-flash", "provider": "gemini", "role": "qa", "min_ram_gb": 0, "notes": "Gemini 2.5 deep Q&A & research (~1.45s)"},
    {"id": "gemini-flash-lite-latest", "provider": "gemini", "role": "qa", "min_ram_gb": 0, "notes": "Rolling latest Gemini Flash-Lite pool member"},
    {"id": "llama3.1-8b", "provider": "cerebras", "role": "execution", "min_ram_gb": 0, "notes": "Optional Cerebras Wafer-Scale Engine free overflow"},
    {"id": "Meta-Llama-3.3-70B-Instruct", "provider": "sambanova", "role": "execution", "min_ram_gb": 0, "notes": "Optional SambaNova free overflow (20 RPM)"},
    {"id": "openrouter/free", "provider": "openrouter", "role": "qa", "min_ram_gb": 0, "notes": "Optional OpenRouter auto-routed free pool"},
    {"id": "qwen3:4b-instruct-2507-q4_K_M", "provider": "ollama", "role": "local", "min_ram_gb": 6, "notes": "Fastest local offline execution fallback"},
    {"id": "qwen3:8b", "provider": "ollama", "role": "local", "min_ram_gb": 8, "notes": "Balanced local reasoning + tool calling (16GB Mac)"},
    {"id": "gemma3:4b", "provider": "ollama", "role": "local", "min_ram_gb": 6, "notes": "Lightweight fast local Q&A"},
    {"id": "gemma3:12b", "provider": "ollama", "role": "local", "min_ram_gb": 12, "notes": "High-quality local Q&A for 16GB+ unified memory"},
    {"id": "qwen3-vl:8b-instruct", "provider": "ollama", "role": "vision", "min_ram_gb": 10, "notes": "Local screen & image understanding"},
    {"id": "mlx-community/Qwen3-8B-4bit", "provider": "mlx", "role": "local", "min_ram_gb": 8, "notes": "Apple Silicon native MLX fastest local inference"},
    {"id": "mlx-community/gemma-3-12b-it-4bit", "provider": "mlx", "role": "local", "min_ram_gb": 12, "notes": "Apple Silicon native MLX 12B Q&A"},
]


def recommend_models_for_hardware() -> dict:
    """Detect total Mac RAM and return OpenJarvis-style compatible models for this machine."""
    import subprocess
    ram_bytes = 0
    try:
        ram_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            ram_bytes = int(out)
        except Exception:
            ram_bytes = 0
    ram_gb = round(ram_bytes / (1024 ** 3), 1) if ram_bytes > 0 else 16.0
    recs = [m for m in BUILTIN_MODELS if m["min_ram_gb"] <= ram_gb]
    return {"ram_gb": ram_gb, "recommended": recs}


Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
Config.BUILTIN_MODELS = BUILTIN_MODELS
Config.recommend_models_for_hardware = staticmethod(recommend_models_for_hardware)
