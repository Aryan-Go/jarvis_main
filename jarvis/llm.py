"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, Gemini, Claude, Groq, Ollama...)."""
from __future__ import annotations

import base64
import json
import re
import sys
import time

from openai import OpenAI

from .config import Config

_client: OpenAI | None = None
_fallback_client: OpenAI | None = None
_cloud_client: OpenAI | None = None
_qa_client: OpenAI | None = None
_primary_cooldown_until: float = 0.0
_cloud_cooldown_until: float = 0.0
_qa_cooldown_until: float = 0.0
_unhealthy_until: dict[str, float] = {}
_usage: dict[str, int] = {"local": 0, "local_vision": 0, "cloud": 0, "cloud_failed": 0}


def reset_usage() -> None:
    """Zero per-command LLM call counters."""
    for k in _usage:
        _usage[k] = 0


def get_usage() -> dict[str, int]:
    """Return a snapshot of per-command LLM call counts."""
    return dict(_usage)


def _record_usage(provider: str, is_vision: bool = False) -> None:
    if provider == "ollama":
        _usage["local_vision" if is_vision else "local"] += 1
    else:
        _usage["cloud"] += 1


def _is_rate_limit(err: Exception) -> bool:
    low = str(err).lower()
    return "429" in low or "resource_exhausted" in low or "rate" in low


def _is_quota_or_size_err(err: Exception) -> bool:
    low = str(err).lower()
    return _is_rate_limit(err) or "413" in low or "request too large" in low


def _mark_unhealthy(model: str, seconds: float = 600.0) -> None:
    if model:
        _unhealthy_until[model] = time.monotonic() + seconds


def _is_model_healthy(model: str) -> bool:
    return bool(model) and time.monotonic() >= _unhealthy_until.get(model, 0.0)


def _primary_on_cooldown() -> bool:
    return Config.LLM_PROVIDER != "ollama" and time.monotonic() < _primary_cooldown_until


def _note_primary_error(err: Exception) -> None:
    global _primary_cooldown_until
    if _is_rate_limit(err):
        _primary_cooldown_until = time.monotonic() + 60.0


def _note_cloud_error(err: Exception) -> None:
    global _cloud_cooldown_until
    if _is_rate_limit(err):
        _cloud_cooldown_until = time.monotonic() + 60.0


def _note_qa_error(err: Exception) -> None:
    global _qa_cooldown_until
    if _is_rate_limit(err):
        _qa_cooldown_until = time.monotonic() + 60.0


def qa_ready() -> bool:
    """Return True if the dedicated Q&A LLM is configured and not rate-limited."""
    qp = Config.QA_LLM_PROVIDER
    if not qp or qp in ("none", "ollama"):
        return False
    if time.monotonic() < _qa_cooldown_until:
        return False
    return bool(Config.QA_LLM_API_KEY and Config.QA_LLM_API_KEY != "ollama")


def qa_client() -> OpenAI | None:
    """Return an OpenAI-compatible client for the dedicated Q&A LLM, or None."""
    global _qa_client
    if not qa_ready():
        return None
    if _qa_client is None:
        _qa_client = OpenAI(
            api_key=Config.QA_LLM_API_KEY,
            base_url=Config.QA_LLM_BASE_URL,
            timeout=15,
            max_retries=0,
        )
    return _qa_client


def cloud_ready() -> bool:
    """Return True if selective cloud LLM is configured, keyed, and not rate-limited."""
    cp = Config.LLM_CLOUD_PROVIDER
    if not cp or cp in ("none", "ollama"):
        return False
    if time.monotonic() < _cloud_cooldown_until:
        return False
    return bool(Config.LLM_CLOUD_API_KEY and Config.LLM_CLOUD_API_KEY != "ollama")


def cloud_client() -> OpenAI | None:
    """Return an OpenAI-compatible client for selective cloud escalation, or None."""
    global _cloud_client
    if not cloud_ready():
        return None
    if _cloud_client is None:
        _cloud_client = OpenAI(
            api_key=Config.LLM_CLOUD_API_KEY,
            base_url=Config.LLM_CLOUD_BASE_URL,
            timeout=15,
            max_retries=0,
        )
    return _cloud_client


def primary_ready() -> bool:
    """Return True if the primary LLM provider has credentials (or is local Ollama)."""
    if Config.LLM_PROVIDER == "ollama":
        return True
    if _primary_on_cooldown():
        return False
    return bool(Config.LLM_API_KEY and Config.LLM_API_KEY != "ollama")


def will_use_ollama() -> bool:
    """Return True if calls will currently route to local Ollama (primary or active fallback)."""
    if Config.LLM_PROVIDER == "ollama":
        return True
    return not primary_ready() and Config.LLM_FALLBACK_PROVIDER == "ollama"


def client() -> OpenAI:
    global _client
    if _client is None:
        if not primary_ready():
            raise ValueError(
                f"Missing API key for provider '{Config.LLM_PROVIDER}'. "
                f"Please set your key in .env (e.g. GEMINI_API_KEY=... or OPENAI_API_KEY=...) "
                f"or set LLM_PROVIDER=ollama for local offline use."
            )
        timeout = 30 if Config.LLM_PROVIDER == "ollama" else 15
        _client = OpenAI(
            api_key=Config.LLM_API_KEY,
            base_url=Config.LLM_BASE_URL,
            timeout=timeout,
            max_retries=0,
        )
    return _client


def fallback_client() -> OpenAI | None:
    """Return an OpenAI-compatible client for the configured fallback LLM, or None."""
    global _fallback_client
    fb = Config.LLM_FALLBACK_PROVIDER
    if not fb or fb == "none":
        return None
    if fb != "ollama" and (not Config.LLM_FALLBACK_API_KEY or Config.LLM_FALLBACK_API_KEY == "ollama"):
        return None
    if _fallback_client is None:
        timeout = 30 if fb == "ollama" else 15
        _fallback_client = OpenAI(
            api_key=Config.LLM_FALLBACK_API_KEY,
            base_url=Config.LLM_FALLBACK_BASE_URL,
            timeout=timeout,
            max_retries=0,
        )
    return _fallback_client


def _call_chat(cli: OpenAI, provider: str, model: str, messages: list[dict], tools: list[dict] | None):
    kwargs = dict(model=model, messages=messages, temperature=Config.LLM_TEMPERATURE)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if provider == "ollama":
        kwargs["extra_body"] = {"options": {"num_ctx": Config.OLLAMA_NUM_CTX}}
    t0 = time.monotonic()
    msg = cli.chat.completions.create(**kwargs).choices[0].message
    _record_usage(provider)
    print(f"[llm] {provider}/{model} ok {time.monotonic() - t0:.1f}s", file=sys.stderr)
    return msg


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    prefer_cloud: bool = False,
    use_qa: bool = False,
):
    if use_qa and qa_ready():
        q_cli = qa_client()
        if q_cli is not None:
            fb_qa = Config.QA_LLM_FALLBACK_MODEL
            first_qa = Config.QA_LLM_MODEL if _is_model_healthy(Config.QA_LLM_MODEL) else (fb_qa or Config.QA_LLM_MODEL)
            try:
                return _call_chat(q_cli, Config.QA_LLM_PROVIDER, first_qa, messages, tools)
            except Exception as e:
                if not _is_rate_limit(e) and first_qa == Config.QA_LLM_MODEL and fb_qa and fb_qa != Config.QA_LLM_MODEL:
                    _mark_unhealthy(Config.QA_LLM_MODEL, 600.0)
                    try:
                        print(
                            f"[llm] Q&A model '{Config.QA_LLM_MODEL}' unhealthy ({e}); switching to '{fb_qa}'.",
                            file=sys.stderr,
                        )
                        return _call_chat(q_cli, Config.QA_LLM_PROVIDER, fb_qa, messages, tools)
                    except Exception as e2:
                        e = e2
                _note_qa_error(e)
                print(
                    f"[llm] Q&A '{Config.QA_LLM_PROVIDER}' failed ({e}); falling back to '{Config.LLM_PROVIDER}'.",
                    file=sys.stderr,
                )

    if prefer_cloud:
        cl_cli = cloud_client()
        if cl_cli is not None:
            try:
                return _call_chat(cl_cli, Config.LLM_CLOUD_PROVIDER, Config.LLM_CLOUD_MODEL, messages, tools)
            except Exception as e:
                _usage["cloud_failed"] += 1
                _note_cloud_error(e)
                print(f"[llm] Selective cloud '{Config.LLM_CLOUD_PROVIDER}' failed ({e}); returning to '{Config.LLM_PROVIDER}'.", file=sys.stderr)

    if primary_ready():
        pri_cli = client()
        pri_model = model or Config.LLM_MODEL
        sec_groq = Config.GROQ_SECONDARY_MODEL if Config.LLM_PROVIDER == "groq" else ""
        chosen_model = pri_model if _is_model_healthy(pri_model) else (sec_groq if sec_groq and _is_model_healthy(sec_groq) else pri_model)
        try:
            return _call_chat(pri_cli, Config.LLM_PROVIDER, chosen_model, messages, tools)
        except Exception as e:
            if _is_rate_limit(e):
                _mark_unhealthy(chosen_model, 45.0)
            if (
                Config.LLM_PROVIDER == "groq"
                and _is_quota_or_size_err(e)
                and sec_groq
                and chosen_model != sec_groq
                and _is_model_healthy(sec_groq)
            ):
                try:
                    print(
                        f"[llm] Groq '{chosen_model}' hit quota/size ({e}); failing over immediately to '{sec_groq}'.",
                        file=sys.stderr,
                    )
                    return _call_chat(pri_cli, Config.LLM_PROVIDER, sec_groq, messages, tools)
                except Exception as e2:
                    if _is_rate_limit(e2):
                        _mark_unhealthy(sec_groq, 45.0)
                    e = e2
            _note_primary_error(e)
            fb_cli = fallback_client()
            if fb_cli is None:
                raise
            print(f"[llm] Primary '{Config.LLM_PROVIDER}' failed ({e}); falling back to '{Config.LLM_FALLBACK_PROVIDER}'.", file=sys.stderr)
            return _call_chat(fb_cli, Config.LLM_FALLBACK_PROVIDER, Config.LLM_FALLBACK_MODEL, messages, tools)

    fb_cli = fallback_client()
    if fb_cli is not None:
        return _call_chat(fb_cli, Config.LLM_FALLBACK_PROVIDER, Config.LLM_FALLBACK_MODEL, messages, tools)
    # Trigger standard missing-key error if no fallback is configured either
    return _call_chat(client(), Config.LLM_PROVIDER, model or Config.LLM_MODEL, messages, tools)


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
    vis_model = Config.OLLAMA_VISION_MODEL if Config.LLM_PROVIDER == "ollama" else Config.VISION_MODEL
    if primary_ready():
        try:
            resp = client().chat.completions.create(model=vis_model, messages=msg, temperature=0.1)
            return resp.choices[0].message.content or ""
        except Exception as e:
            _note_primary_error(e)
            fb_cli = fallback_client()
            if fb_cli is None:
                raise
            print(f"[llm] Vision '{Config.LLM_PROVIDER}' failed ({e}); falling back to '{Config.LLM_FALLBACK_PROVIDER}'.", file=sys.stderr)
            fb_vision = Config.OLLAMA_VISION_MODEL if Config.LLM_FALLBACK_PROVIDER == "ollama" else Config.LLM_FALLBACK_MODEL
            resp = fb_cli.chat.completions.create(model=fb_vision, messages=msg, temperature=0.1)
            return resp.choices[0].message.content or ""

    fb_cli = fallback_client()
    if fb_cli is not None:
        fb_vision = Config.OLLAMA_VISION_MODEL if Config.LLM_FALLBACK_PROVIDER == "ollama" else Config.LLM_FALLBACK_MODEL
        resp = fb_cli.chat.completions.create(model=fb_vision, messages=msg, temperature=0.1)
        return resp.choices[0].message.content or ""
    resp = client().chat.completions.create(model=vis_model, messages=msg, temperature=0.1)
    return resp.choices[0].message.content or ""


def summarize(text: str, instruction: str = "Summarize concisely.") -> str:
    msg = [{"role": "system", "content": instruction}, {"role": "user", "content": text[:60000]}]
    if primary_ready():
        try:
            return client().chat.completions.create(model=Config.LLM_MODEL, messages=msg).choices[0].message.content or ""
        except Exception as e:
            _note_primary_error(e)
            fb_cli = fallback_client()
            if fb_cli is None:
                raise
            print(f"[llm] Summarize '{Config.LLM_PROVIDER}' failed ({e}); falling back to '{Config.LLM_FALLBACK_PROVIDER}'.", file=sys.stderr)
            return fb_cli.chat.completions.create(model=Config.LLM_FALLBACK_MODEL, messages=msg).choices[0].message.content or ""

    fb_cli = fallback_client()
    if fb_cli is not None:
        return fb_cli.chat.completions.create(model=Config.LLM_FALLBACK_MODEL, messages=msg).choices[0].message.content or ""
    return client().chat.completions.create(model=Config.LLM_MODEL, messages=msg).choices[0].message.content or ""


def _parse_json_dict(raw: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", (raw or ""), flags=re.DOTALL).strip()
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        m2 = re.search(r"\{.*\}", text, re.DOTALL)
        if m2:
            try:
                parsed = json.loads(m2.group(0))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        return None


def _call_json(cli: OpenAI, provider: str, model: str, messages: list[dict], is_vision: bool = False) -> dict | None:
    kwargs: dict = dict(model=model, messages=messages, temperature=0.1)
    if provider == "ollama":
        kwargs["extra_body"] = {"format": "json", "options": {"num_ctx": Config.OLLAMA_NUM_CTX, "num_predict": 256}}
    else:
        if "gpt-oss" not in (model or "").lower():
            kwargs["response_format"] = {"type": "json_object"}
        kwargs["max_tokens"] = 300
    t0 = time.monotonic()
    try:
        raw = cli.chat.completions.create(**kwargs).choices[0].message.content or ""
    except Exception as e:
        low = str(e).lower()
        if "response_format" in kwargs and ("validate json" in low or "generate json" in low):
            kwargs.pop("response_format", None)
            raw = cli.chat.completions.create(**kwargs).choices[0].message.content or ""
        else:
            raise
    _record_usage(provider, is_vision=is_vision)
    print(f"[llm] {provider}/{model} json ok {time.monotonic() - t0:.1f}s", file=sys.stderr)
    return _parse_json_dict(raw)


def _try_cloud_json(messages: list[dict], is_vision: bool = False) -> dict | None:
    cl_cli = cloud_client()
    if cl_cli is None:
        return None
    try:
        return _call_json(cl_cli, Config.LLM_CLOUD_PROVIDER, Config.LLM_CLOUD_MODEL, messages, is_vision=is_vision)
    except Exception as e:
        _usage["cloud_failed"] += 1
        _note_cloud_error(e)
        print(f"[llm] Cloud JSON '{Config.LLM_CLOUD_PROVIDER}' failed ({e}).", file=sys.stderr)
        return None


def chat_json(messages: list[dict], model: str | None = None, prefer_cloud: bool = False) -> dict | None:
    """Call active LLM with JSON output constrained, escalating selectively to cloud if needed."""
    if prefer_cloud:
        res = _try_cloud_json(messages)
        if res is not None:
            return res

    if primary_ready():
        pri_cli = client()
        pri_model = model or Config.LLM_MODEL
        sec_groq = Config.GROQ_SECONDARY_MODEL if Config.LLM_PROVIDER == "groq" else ""
        chosen_model = pri_model if _is_model_healthy(pri_model) else (sec_groq if sec_groq and _is_model_healthy(sec_groq) else pri_model)
        try:
            res = _call_json(pri_cli, Config.LLM_PROVIDER, chosen_model, messages)
            if res is not None:
                return res
            print(f"[llm] JSON '{Config.LLM_PROVIDER}' returned empty/invalid JSON; escalating.", file=sys.stderr)
        except Exception as e:
            if _is_rate_limit(e):
                _mark_unhealthy(chosen_model, 45.0)
            if (
                Config.LLM_PROVIDER == "groq"
                and _is_quota_or_size_err(e)
                and sec_groq
                and chosen_model != sec_groq
                and _is_model_healthy(sec_groq)
            ):
                try:
                    print(
                        f"[llm] Groq JSON '{chosen_model}' hit quota/size ({e}); trying '{sec_groq}'.",
                        file=sys.stderr,
                    )
                    res2 = _call_json(pri_cli, Config.LLM_PROVIDER, sec_groq, messages)
                    if res2 is not None:
                        return res2
                except Exception as e2:
                    if _is_rate_limit(e2):
                        _mark_unhealthy(sec_groq, 45.0)
                    e = e2
            _note_primary_error(e)
            print(f"[llm] JSON '{Config.LLM_PROVIDER}' failed ({e}); escalating.", file=sys.stderr)

    if not prefer_cloud and Config.LLM_CLOUD_PROVIDER != Config.LLM_PROVIDER:
        res = _try_cloud_json(messages)
        if res is not None:
            return res

    fb_cli = fallback_client()
    if fb_cli is not None and Config.LLM_FALLBACK_PROVIDER != Config.LLM_CLOUD_PROVIDER:
        try:
            return _call_json(fb_cli, Config.LLM_FALLBACK_PROVIDER, Config.LLM_FALLBACK_MODEL, messages)
        except Exception:
            return None
    return None


def chat_vision_json(
    image_bytes: bytes,
    system_prompt: str,
    user_prompt: str,
    mime: str = "image/jpeg",
    prefer_cloud: bool = False,
) -> dict | None:
    """Call active vision LLM with a screenshot + prompt and constrained JSON output."""
    b64 = base64.b64encode(image_bytes).decode()
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        },
    ]
    if prefer_cloud:
        res = _try_cloud_json(messages, is_vision=True)
        if res is not None:
            return res

    vis_model = Config.OLLAMA_VISION_MODEL if Config.LLM_PROVIDER == "ollama" else Config.VISION_MODEL
    if primary_ready():
        try:
            res = _call_json(client(), Config.LLM_PROVIDER, vis_model, messages, is_vision=True)
            if res is not None:
                return res
            print(f"[llm] Vision JSON '{Config.LLM_PROVIDER}' returned empty/invalid JSON; escalating.", file=sys.stderr)
        except Exception as e:
            _note_primary_error(e)
            print(f"[llm] Vision JSON '{Config.LLM_PROVIDER}' failed ({e}); escalating.", file=sys.stderr)

    if not prefer_cloud and Config.LLM_CLOUD_PROVIDER != Config.LLM_PROVIDER:
        res = _try_cloud_json(messages, is_vision=True)
        if res is not None:
            return res

    fb_cli = fallback_client()
    if fb_cli is not None and Config.LLM_FALLBACK_PROVIDER != Config.LLM_CLOUD_PROVIDER:
        fb_vision = Config.OLLAMA_VISION_MODEL if Config.LLM_FALLBACK_PROVIDER == "ollama" else Config.LLM_FALLBACK_MODEL
        try:
            return _call_json(fb_cli, Config.LLM_FALLBACK_PROVIDER, fb_vision, messages, is_vision=True)
        except Exception:
            return None
    return None
