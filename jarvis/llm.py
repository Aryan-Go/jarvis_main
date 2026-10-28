"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, Gemini, Claude, Groq, Ollama...)."""
from __future__ import annotations

import base64

from openai import OpenAI

from .config import Config

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if Config.LLM_PROVIDER != "ollama" and (not Config.LLM_API_KEY or Config.LLM_API_KEY == "ollama"):
            raise ValueError(
                f"Missing API key for provider '{Config.LLM_PROVIDER}'. "
                f"Please set your key in .env (e.g. GEMINI_API_KEY=... or OPENAI_API_KEY=...) "
                f"or set LLM_PROVIDER=ollama for local offline use."
            )
        _client = OpenAI(api_key=Config.LLM_API_KEY, base_url=Config.LLM_BASE_URL, timeout=120)
    return _client


def chat(messages: list[dict], tools: list[dict] | None = None, model: str | None = None):
    kwargs = dict(model=model or Config.LLM_MODEL, messages=messages, temperature=Config.LLM_TEMPERATURE)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return client().chat.completions.create(**kwargs).choices[0].message


def ask_about_image(image_bytes: bytes, question: str, mime: str = "image/png") -> str:
    """Send an image + question to the vision model and return its text answer."""
    b64 = base64.b64encode(image_bytes).decode()
    msg = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }
    ]
    resp = client().chat.completions.create(model=Config.VISION_MODEL, messages=msg, temperature=0.1)
    return resp.choices[0].message.content or ""


def summarize(text: str, instruction: str = "Summarize concisely.") -> str:
    msg = [{"role": "system", "content": instruction}, {"role": "user", "content": text[:60000]}]
    return client().chat.completions.create(model=Config.LLM_MODEL, messages=msg).choices[0].message.content or ""
