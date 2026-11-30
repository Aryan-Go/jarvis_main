"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, Gemini, Claude, Groq, Ollama...)."""
from __future__ import annotations

import base64
import json
import re
import sys
import time

from openai import OpenAI

from .config import PROVIDERS, Config

_client: OpenAI | None = None
_fallback_client: OpenAI | None = None
_cloud_client: OpenAI | None = None
_qa_client: OpenAI | None = None
_extra_clients: dict[str, OpenAI] = {}
_primary_cooldown_until: float = 0.0
_cloud_cooldown_until: float = 0.0
_qa_cooldown_until: float = 0.0
_unhealthy_until: dict[str, float] = {}
_usage: dict[str, int] = {"local": 0, "local_vision": 0, "cloud": 0, "cloud_failed": 0}
_last_call: dict = {"provider": "", "model": "", "latency_ms": 0}


def get_last_call() -> dict:
    """Return provider, model, and latency_ms of the most recent LLM call."""
    return dict(_last_call)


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
    return Config.LLM_PROVIDER not in ("ollama", "mlx") and time.monotonic() < _primary_cooldown_until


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
    """Return True if the primary LLM provider has credentials (or is local Ollama/MLX)."""
    if Config.LLM_PROVIDER in ("ollama", "mlx"):
        return True
    if _primary_on_cooldown():
        return False
    return bool(Config.LLM_API_KEY and Config.LLM_API_KEY != "ollama")


def will_use_ollama() -> bool:
    """Return True if calls will currently route to local Ollama/MLX (primary or active fallback)."""
    if Config.LLM_PROVIDER in ("ollama", "mlx"):
        return True
    return not primary_ready() and Config.LLM_FALLBACK_PROVIDER in ("ollama", "mlx")


def client() -> OpenAI:
    global _client
    if _client is None:
        if not primary_ready():
            raise ValueError(
                f"Missing API key for provider '{Config.LLM_PROVIDER}'. "
                f"Please set your key in .env (e.g. GEMINI_API_KEY=... or OPENAI_API_KEY=...) "
                f"or set LLM_PROVIDER=ollama for local offline use."
            )
        timeout = 30 if Config.LLM_PROVIDER in ("ollama", "mlx") else 15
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
    if fb not in ("ollama", "mlx") and (not Config.LLM_FALLBACK_API_KEY or Config.LLM_FALLBACK_API_KEY == "ollama"):
        return None
    if _fallback_client is None:
        timeout = 30 if fb in ("ollama", "mlx") else 15
        _fallback_client = OpenAI(
            api_key=Config.LLM_FALLBACK_API_KEY,
            base_url=Config.LLM_FALLBACK_BASE_URL,
            timeout=timeout,
            max_retries=0,
        )
    return _fallback_client


def _flatten_tool_history(messages: list[dict]) -> list[dict]:
    """Convert tool_calls/tool messages into plain-text turns for strict OpenAI-compat Gemini endpoints."""
    flat: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "assistant" and m.get("tool_calls"):
            parts: list[str] = []
            if m.get("content"):
                parts.append(str(m["content"]))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                parts.append(f"[Executed tool: {fn.get('name', 'tool')}({fn.get('arguments', '{}')})]")
            text = "\n".join(parts).strip() or "[Executed tools]"
            if flat and flat[-1]["role"] == "assistant" and isinstance(flat[-1].get("content"), str):
                flat[-1] = {"role": "assistant", "content": flat[-1]["content"] + "\n" + text}
            else:
                flat.append({"role": "assistant", "content": text})
        elif role == "tool":
            res_txt = f"[Tool result]: {str(m.get('content') or '')}"
            if flat and flat[-1]["role"] == "user" and isinstance(flat[-1].get("content"), str):
                flat[-1] = {"role": "user", "content": flat[-1]["content"] + "\n" + res_txt}
            else:
                flat.append({"role": "user", "content": res_txt})
        else:
            item = dict(m)
            item.pop("tool_calls", None)
            item.pop("tool_call_id", None)
            flat.append(item)
    return flat


def _call_chat(cli: OpenAI, provider: str, model: str, messages: list[dict], tools: list[dict] | None):
    kwargs = dict(model=model, messages=messages, temperature=Config.LLM_TEMPERATURE)
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if provider == "ollama":
        kwargs["extra_body"] = {"options": {"num_ctx": Config.OLLAMA_NUM_CTX}}
    elif provider == "groq":
        kwargs["max_tokens"] = 700
    t0 = time.monotonic()
    try:
        msg = cli.chat.completions.create(**kwargs).choices[0].message
    except Exception as e:
        has_tool_hist = any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
        if provider == "gemini" and "400" in str(e) and has_tool_hist:
            kwargs["messages"] = _flatten_tool_history(messages)
            msg = cli.chat.completions.create(**kwargs).choices[0].message
        else:
            raise
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    _last_call["provider"] = provider
    _last_call["model"] = model
    _last_call["latency_ms"] = elapsed_ms
    _record_usage(provider)
    print(f"[llm] {provider}/{model} ok {elapsed_ms / 1000:.1f}s", file=sys.stderr)
    return msg


def _provider_model_pool(provider: str, first_model: str = "") -> list[str]:
    """Return deduplicated ordered model candidates for a provider."""
    p = (provider or "").lower()
    raw: list[str] = []
    if first_model:
        raw.append(first_model)
    if p == "groq":
        raw.extend([Config.LLM_MODEL, *Config.GROQ_MODEL_POOL, Config.GROQ_SECONDARY_MODEL])
    elif p == "gemini":
        raw.extend([*Config.GEMINI_MODEL_POOL, Config.QA_LLM_MODEL, Config.QA_LLM_FALLBACK_MODEL])
    seen: set[str] = set()
    out: list[str] = []
    for m in raw:
        ms = (m or "").strip()
        if ms and ms not in seen:
            seen.add(ms)
            out.append(ms)
    return out


def _extra_free_clients() -> list[tuple[str, str, OpenAI]]:
    """Return clients for any optional extra free providers (Cerebras, SambaNova, OpenRouter)."""
    specs = (
        ("cerebras", "llama3.1-8b", Config.CEREBRAS_API_KEY),
        ("sambanova", "Meta-Llama-3.3-70B-Instruct", Config.SAMBANOVA_API_KEY),
        ("openrouter", "openrouter/free", Config.OPENROUTER_API_KEY),
    )
    active_provs = {Config.LLM_PROVIDER, Config.LLM_CLOUD_PROVIDER}
    out: list[tuple[str, str, OpenAI]] = []
    for prov, default_m, key in specs:
        if prov in active_provs or not key or key == "ollama":
            continue
        if prov not in _extra_clients:
            base = PROVIDERS.get(prov, ("", "", ""))[0]
            if not base:
                continue
            _extra_clients[prov] = OpenAI(api_key=key, base_url=base, timeout=15, max_retries=0)
        out.append((prov, default_m, _extra_clients[prov]))
    return out


def _run_chat_pool(
    cli: OpenAI,
    provider: str,
    models: list[str],
    messages: list[dict],
    tools: list[dict] | None,
    *,
    is_cloud_overflow: bool = False,
):
    healthy = [m for m in models if _is_model_healthy(m)]
    last_err: Exception | None = None
    for m in healthy:
        try:
            return _call_chat(cli, provider, m, messages, tools), None
        except Exception as e:
            last_err = e
            if is_cloud_overflow:
                _usage["cloud_failed"] += 1
            if _is_quota_or_size_err(e):
                _mark_unhealthy(m, 45.0)
            else:
                _mark_unhealthy(m, 120.0)
            print(f"[llm] {provider}/{m} failed ({e}); rotating pool.", file=sys.stderr)
    return None, last_err


def _try_cloud_chat(messages: list[dict], tools: list[dict] | None):
    if Config.LLM_CLOUD_PROVIDER == Config.LLM_PROVIDER:
        return None
    cl_cli = cloud_client()
    if cl_cli is None:
        return None
    models = _provider_model_pool(Config.LLM_CLOUD_PROVIDER, Config.LLM_CLOUD_MODEL)
    msg, last_err = _run_chat_pool(
        cl_cli,
        Config.LLM_CLOUD_PROVIDER,
        models,
        messages,
        tools,
        is_cloud_overflow=True,
    )
    if msg is not None:
        return msg
    if last_err is not None:
        _note_cloud_error(last_err)
    return None


def _try_extra_free_chat(messages: list[dict], tools: list[dict] | None):
    for prov, default_m, cli in _extra_free_clients():
        if not _is_model_healthy(default_m):
            continue
        try:
            return _call_chat(cli, prov, default_m, messages, tools)
        except Exception as e:
            _usage["cloud_failed"] += 1
            _mark_unhealthy(default_m, 45.0 if _is_rate_limit(e) else 120.0)
            print(f"[llm] Extra free provider '{prov}/{default_m}' failed ({e}).", file=sys.stderr)
    return None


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
            qa_models = _provider_model_pool(Config.QA_LLM_PROVIDER, model or Config.QA_LLM_MODEL)
            msg, last_err = _run_chat_pool(q_cli, Config.QA_LLM_PROVIDER, qa_models, messages, tools)
            if msg is not None:
                return msg
            if last_err is not None:
                _note_qa_error(last_err)
                print(
                    f"[llm] Q&A '{Config.QA_LLM_PROVIDER}' pool exhausted ({last_err}); falling back to '{Config.LLM_PROVIDER}'.",
                    file=sys.stderr,
                )

    if prefer_cloud:
        cloud_msg = _try_cloud_chat(messages, tools)
        if cloud_msg is not None:
            return cloud_msg

    if primary_ready():
        pri_cli = client()
        pri_models = _provider_model_pool(Config.LLM_PROVIDER, model or Config.LLM_MODEL)
        msg, last_err = _run_chat_pool(pri_cli, Config.LLM_PROVIDER, pri_models, messages, tools)
        if msg is not None:
            return msg
        if last_err is not None:
            _note_primary_error(last_err)

    if not prefer_cloud:
        cloud_msg = _try_cloud_chat(messages, tools)
        if cloud_msg is not None:
            return cloud_msg

    extra_msg = _try_extra_free_chat(messages, tools)
    if extra_msg is not None:
        return extra_msg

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


def _run_json_pool(
    cli: OpenAI,
    provider: str,
    models: list[str],
    messages: list[dict],
    *,
    is_vision: bool = False,
    is_cloud_overflow: bool = False,
) -> tuple[dict | None, Exception | None]:
    healthy = [m for m in models if _is_model_healthy(m)]
    last_err: Exception | None = None
    for m in healthy:
        try:
            res = _call_json(cli, provider, m, messages, is_vision=is_vision)
            if res is not None:
                return res, None
            print(f"[llm] JSON '{provider}/{m}' returned empty/invalid JSON; rotating pool.", file=sys.stderr)
        except Exception as e:
            last_err = e
            if is_cloud_overflow:
                _usage["cloud_failed"] += 1
            _mark_unhealthy(m, 45.0 if _is_quota_or_size_err(e) else 120.0)
            print(f"[llm] JSON '{provider}/{m}' failed ({e}); rotating pool.", file=sys.stderr)
    return None, last_err


def _try_cloud_json(messages: list[dict], is_vision: bool = False) -> dict | None:
    cl_cli = cloud_client()
    if cl_cli is None:
        return None
    models = _provider_model_pool(Config.LLM_CLOUD_PROVIDER, Config.LLM_CLOUD_MODEL)
    res, last_err = _run_json_pool(
        cl_cli,
        Config.LLM_CLOUD_PROVIDER,
        models,
        messages,
        is_vision=is_vision,
        is_cloud_overflow=True,
    )
    if res is not None:
        return res
    if last_err is not None:
        _note_cloud_error(last_err)
    return None


def _try_extra_free_json(messages: list[dict], is_vision: bool = False) -> dict | None:
    for prov, default_m, cli in _extra_free_clients():
        if not _is_model_healthy(default_m):
            continue
        try:
            res = _call_json(cli, prov, default_m, messages, is_vision=is_vision)
            if res is not None:
                return res
        except Exception as e:
            _usage["cloud_failed"] += 1
            _mark_unhealthy(default_m, 45.0 if _is_rate_limit(e) else 120.0)
            print(f"[llm] Extra free JSON '{prov}/{default_m}' failed ({e}).", file=sys.stderr)
    return None


def chat_json(messages: list[dict], model: str | None = None, prefer_cloud: bool = False) -> dict | None:
    """Call active LLM with JSON output constrained, rotating across free pools before local fallback."""
    if prefer_cloud:
        res = _try_cloud_json(messages)
        if res is not None:
            return res

    deferred_pri: list[str] = []
    pri_last_err: Exception | None = None
    if primary_ready():
        pri_cli = client()
        all_pri = _provider_model_pool(Config.LLM_PROVIDER, model or Config.LLM_MODEL)
        if Config.LLM_PROVIDER == "groq":
            pri_models = [m for m in all_pri if "gpt-oss-20b" not in m.lower()]
            deferred_pri = [m for m in all_pri if "gpt-oss-20b" in m.lower()]
        else:
            pri_models = all_pri
        res, pri_last_err = _run_json_pool(pri_cli, Config.LLM_PROVIDER, pri_models, messages)
        if res is not None:
            return res
        if pri_last_err is not None and not deferred_pri:
            _note_primary_error(pri_last_err)

    if not prefer_cloud and Config.LLM_CLOUD_PROVIDER != Config.LLM_PROVIDER:
        res = _try_cloud_json(messages)
        if res is not None:
            return res

    if deferred_pri and primary_ready():
        res, def_err = _run_json_pool(client(), Config.LLM_PROVIDER, deferred_pri, messages)
        if res is not None:
            return res
        if def_err is not None or pri_last_err is not None:
            _note_primary_error(def_err or pri_last_err)

    res = _try_extra_free_json(messages)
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
