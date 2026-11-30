"""The agent loop: LLM <-> tools, with confirmation for dangerous actions and persistent memory."""
from __future__ import annotations

import ast
import json
import re
import sys
import threading
import time
from types import SimpleNamespace
from typing import Callable
import uuid

from . import learning, llm, memory, policy
from .config import Config
from .prompts import system_prompt
from .tools import TOOLS, run_tool

# confirm(tool_name, args) -> bool
ConfirmFn = Callable[[str, dict], bool]
# on_event(kind, data) for UI updates: kind in {"tool_call", "tool_result", "thinking"}
EventFn = Callable[[str, dict], None]


def _summarize_args(args: dict) -> str:
    return ", ".join(f"{k}={str(v)[:80]!r}" for k, v in args.items())


def _make_call(name: str, args: dict | str) -> SimpleNamespace:
    if isinstance(args, str):
        try:
            args_str = json.dumps(json.loads(args))
        except Exception:
            args_str = "{}"
    elif isinstance(args, dict):
        args_str = json.dumps(args)
    else:
        args_str = "{}"
    return SimpleNamespace(
        id=f"call_{uuid.uuid4().hex[:8]}",
        type="function",
        function=SimpleNamespace(name=name, arguments=args_str),
    )


def _extract_fallback_calls(content: str) -> list[SimpleNamespace]:
    content = (content or "").strip()
    if not content:
        return []

    # Patterns for markdown code fence or XML-style tags
    patterns = [
        r"<tool_call>\s*(.*?)\s*</tool_call>",
        r"```(?:json)?\s*(\{.*?\})\s*```",
        r"```(?:json)?\s*(\[.*?\])\s*```",
    ]
    candidates = []
    for p in patterns:
        for m in re.finditer(p, content, re.DOTALL):
            candidates.append(m.group(1).strip())

    if not candidates and (content.startswith("{") or content.startswith("[")):
        candidates.append(content)

    results = []
    for cand in candidates:
        try:
            data = json.loads(cand)
            items = data if isinstance(data, list) else [data]
            for it in items:
                if not isinstance(it, dict):
                    continue
                name = it.get("name")
                if not name and isinstance(it.get("function"), dict):
                    name = it.get("function", {}).get("name")
                if name and name in TOOLS:
                    raw_args = it.get("arguments") or it.get("parameters") or it.get("properties") or {}
                    if isinstance(raw_args, dict) and "properties" in raw_args and isinstance(raw_args["properties"], dict):
                        raw_args = raw_args["properties"]
                    results.append(_make_call(name, raw_args))
        except Exception:
            pass

    if results:
        return results

    # Fallback: look for python-style function call syntax e.g. func(arg1="val")
    tool_names = set(TOOLS.keys())
    py_pattern = r"\b(" + "|".join(re.escape(k) for k in tool_names) + r")\s*\((.*?)\)"
    for m in re.finditer(py_pattern, content, re.DOTALL):
        call_str = m.group(0)
        try:
            parsed = ast.parse(call_str).body[0]
            if isinstance(parsed, ast.Expr) and isinstance(parsed.value, ast.Call):
                name = parsed.value.func.id
                args = {}
                for kw in parsed.value.keywords:
                    args[kw.arg] = ast.literal_eval(kw.value)
                results.append(_make_call(name, args))
        except Exception:
            pass

    return results


_CORE_TOOLS = {
    "open_app", "focus_app", "app_search", "quit_app", "list_running_apps",
    "system_status", "volume", "music_control",
    "web_search", "open_in_browser", "get_weather", "set_timer", "create_reminder",
    "remember_fact", "recall", "run_shell", "run_applescript", "run_python", "show_notification", "check_local_capability",
    "ui_automate", "inspect_screen", "run_ui_actions", "verify_screen_state",
}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "mail", "inbox", "unread", "gmail", "outlook", "reply", "subject"),
    "messaging": ("whatsapp", "imessage", "message", "text", "chat", "contact", "phone", "send to", "dm"),
    "files": ("file", "folder", "directory", "desktop", "download", "document", "pdf", "create pdf", "export pdf", "save as pdf", "docx", "read", "write", "copy", "move", "delete", "trash", "search file", "generate image", "create image", "image", "diagram", "draw", "picture", "video", "animation", "clip", "reel", "storyboard", "mp4", "gif", "spreadsheet", "xlsx", "csv", "chart", "plot", "python", "script"),
    "computer": ("screen", "screenshot", "click", "type", "press", "key", "shortcut", "scroll", "mouse", "drag", "menu", "look", "see", "window", "button", "ocr", "permission"),
    "productivity": ("reminder", "calendar", "event", "schedule", "meeting", "note", "notes", "timer", "alarm", "briefing", "todo"),
    "media": ("music", "song", "track", "spotify", "play", "pause", "next", "previous", "resume", "album", "playlist", "artist", "youtube"),
    "web": ("weather", "news", "headline", "google", "web", "website", "url", "http", "link", "article", "youtube", "browser", "brave", "chrome", "safari"),
    "system": ("app", "close", "quit", "battery", "cpu", "ram", "disk", "wifi", "wi-fi", "bluetooth", "dark mode", "brightness", "volume", "mute", "clipboard", "paste", "lock", "sleep", "restart", "shutdown", "trash", "installed", "running", "shell", "terminal", "command", "script", "vpn", "dns", "network", "settings", "setup", "set up", "install", "configure", "download"),
    "memory": ("remember", "forget", "recall", "know about me", "my name", "my favorite", "preference", "fact", "learning", "stats", "trace"),
    "skills": ("skill", "playbook", "workflow", "routine", "repeat"),
}


_MINIMAL_OLLAMA_TOOLS = {
    "open_app", "focus_app", "ui_automate", "open_in_browser", "open_urls_in_browser", "web_search", "remember_fact",
}

_FAILURE_SIGNALS = (
    "not found",
    "not installed",
    "could not find",
    "command not found",
    "no such file",
    '"success": false',
    '"verified": false',
)


def _tool_result_failed(result: str) -> bool:
    low = (result or "").strip().lower()
    if low.startswith("error"):
        return True
    return any(sig in low for sig in _FAILURE_SIGNALS)

_ACTION_REQUEST_VERBS = (
    "open", "launch", "start", "close", "quit", "switch", "go to", "click",
    "type", "write", "send", "play", "pause", "search", "google", "scroll",
    "volume", "mute", "screenshot", "remind", "timer", "email", "message",
    "whatsapp", "create", "delete", "move", "verify", "check", "turn on", "turn off",
    "set up", "setup", "install", "configure", "download", "connect", "run", "execute", "ping",
)


def _looks_like_action_request(user_text: str) -> bool:
    low = (user_text or "").strip().lower()
    return any(re.search(r"\b" + re.escape(v) + r"\b", low) for v in _ACTION_REQUEST_VERBS)


_MULTI_STEP_VERBS = (
    "search", "play", "type", "write", "click", "send", "create",
    "find", "download", "fill", "submit", "scroll", "go to", "open",
)


def _is_multi_step_command(user_text: str) -> bool:
    low = " " + (user_text or "").strip().lower() + " "
    if not any(sep in low for sep in (" and ", " then ", ", then ")):
        return False
    return any(re.search(r"\b" + re.escape(v) + r"\b", low) for v in _MULTI_STEP_VERBS)


_CLAIMS_ACTION_PHRASES = (
    "opening ", "searching ", "playing ", "clicking ", "typing ", "sending ",
    "navigating ", "switching to ", "launching ", "please wait", "i'll open",
    "i will open", "i have opened", "is now open", "has been opened",
    "started playing",
)

_ASKS_PERMISSION_PHRASES = (
    "shall we proceed", "shall i ", "would you like me to ", "do you want me to ",
)

_INCOMPLETE_PROMISE_PHRASES = (
    "next, i will", "i will now", "let me perform", "let me try",
    "please allow a moment", "please wait", "i'll now", "now i will",
    "once the search results appear", "i am now searching", "i'm opening",
    "i'm automating", "automating the ",
)


def _claims_unexecuted_action(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(p in low for p in _CLAIMS_ACTION_PHRASES)


def _asks_permission(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(p in low for p in _ASKS_PERMISSION_PHRASES)


def _promises_more_work(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(p in low for p in _INCOMPLETE_PROMISE_PHRASES)


_UI_ACTION_TOOLS = {
    "app_search", "ui_automate", "run_ui_actions",
    "click_text", "type_text", "press_keys", "mouse_click",
}

_VERIFY_TOOLS = {
    "verify_screen_state", "inspect_screen", "read_screen_text", "look_at_screen",
}

_FILE_GEN_TOOLS = {
    "create_pdf", "generate_image", "search_images", "generate_video", "run_python", "write_file",
}

_MEDIA_FILE_PATH_RE = re.compile(
    r"(?:/Users/|~/)[^\s\"'`<>|]+?\.(?:pdf|png|jpe?g|gif|webp|mp4|mov|webm|docx|xlsx|csv)",
    re.I,
)


def _plan_calls_via_json(
    recent_messages: list[dict],
    active_tools: list[dict],
    failure_context: str = "",
    prefer_cloud: bool = False,
) -> list[SimpleNamespace]:
    """Use JSON-constrained chat to extract executable tool calls when native tool_calls aren't emitted."""
    tool_lines = []
    for spec in active_tools:
        fn = spec.get("function", {})
        name = fn.get("name", "")
        props = list((fn.get("parameters") or {}).get("properties", {}).keys())
        tool_lines.append(f"- {name}({', '.join(props)})")

    convo_lines = []
    for m in recent_messages[-4:]:
        role = m.get("role", "")
        if role in ("user", "assistant") and m.get("content"):
            convo_lines.append(f"{role}: {str(m['content'])[:400]}")

    sys_msg = (
        "You convert a macOS assistant task into executable tool calls.\n"
        "Available tools:\n" + "\n".join(tool_lines) + "\n\n"
        "Return ONLY valid JSON: {\"calls\": [{\"name\": \"<tool_name>\", \"arguments\": {...}}]}\n"
        "Pick the most direct tool(s): use ui_automate(goal, target_app_or_url) for any multi-step task inside an app or website "
        "(it inspects the live UI and clicks/types automatically), open_app for simply launching an app/site, "
        "open_in_browser for URLs/web searches, or run_ui_actions for direct desktop actions. "
        "Do NOT return empty calls if an action is needed."
    )
    user_msg = "Recent conversation:\n" + "\n".join(convo_lines)
    if failure_context:
        user_msg += f"\n\nPrevious attempt failed with: {failure_context}\nChoose the best alternative tool(s) now."

    data = llm.chat_json(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        prefer_cloud=prefer_cloud,
    )
    if not data:
        return []
    raw_calls = data.get("calls")
    if not isinstance(raw_calls, list):
        return []
    out: list[SimpleNamespace] = []
    for item in raw_calls[:4]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if name in TOOLS:
            args = item.get("arguments") or {}
            out.append(_make_call(name, args))
    return out

_SIMPLE_QA_PREFIXES = (
    "what is ", "what are ", "who is ", "who was ", "why is ", "why do ",
    "how does ", "how do ", "explain ", "define ", "tell me about ",
    "tell me a joke", "translate ",
)

_ACTION_HINTS = (
    "weather", "time", "date", "news", "price", "today", "now", "current", "latest",
    "open", "close", "quit", "click", "type", "send", "play", "search", "google",
    "youtube", "spotify", "email", "mail", "whatsapp", "message", "file", "folder",
    "remind", "timer", "alarm", "calendar", "note", "volume", "brightness", "battery",
    "screen", "screenshot", "remember", "my ",
)


def _kw_matches(kw: str, low: str) -> bool:
    pat = r"\b" + re.escape(kw) + (r"\b" if len(kw) <= 4 else "")
    return bool(re.search(pat, low))


def _match_categories(low: str) -> list[str]:
    return [
        cat for cat, kws in _CATEGORY_KEYWORDS.items()
        if any(_kw_matches(kw, low) for kw in kws)
    ]


def _select_tool_specs(user_text: str, extra_categories: set[str] | None = None) -> list[dict]:
    """Select an optimal tool subset: none for pure Q&A, compact for Ollama/Groq (prevents TPM limits), full for other cloud."""
    low = (user_text or "").strip().lower()
    matched_cats = _match_categories(low)
    if extra_categories:
        for cat in extra_categories:
            if cat in _CATEGORY_KEYWORDS and cat not in matched_cats:
                matched_cats.append(cat)
    if not matched_cats and not any(h in low for h in _ACTION_HINTS):
        if any(low.startswith(p) for p in _SIMPLE_QA_PREFIXES) or not _looks_like_action_request(user_text):
            return []

    if not (llm.will_use_ollama() or Config.LLM_PROVIDER == "groq"):
        return [t.openai_spec() for t in TOOLS.values()]

    chosen: set[str] = set(_MINIMAL_OLLAMA_TOOLS)
    for cat in matched_cats:
        for name, t in TOOLS.items():
            if t.category == cat:
                chosen.add(name)
    if "web" in matched_cats or "computer" in matched_cats:
        chosen.add("inspect_browser_dom")
    if not re.search(r"\b(shell|terminal|bash|zsh|script|applescript|command line|brew|pip|python|git)\b", low):
        chosen.discard("run_shell")
        chosen.discard("run_applescript")
    return [TOOLS[n].openai_spec() for n in sorted(chosen) if n in TOOLS]


_CONDITIONAL_RE = re.compile(r"\b(?:if|unless|when|whenever|otherwise)\b", re.I)


def _needs_pre_plan(user_text: str, active_tools: list[dict], use_qa_model: bool) -> bool:
    """Return True only when a task spans 2+ tool categories or has conditional laptop+app logic."""
    if not active_tools or use_qa_model:
        return False
    low = (user_text or "").strip().lower()
    if _CONDITIONAL_RE.search(low):
        return True
    matched_cats = set(_match_categories(low))
    return len(matched_cats) >= 2


def _plan_task_with_ai(user_text: str) -> dict | None:
    """Discuss the task with the AI first to pick the fastest, lowest-token strategy across laptop + app steps."""
    from .tools import ui_controller

    cats_list = ", ".join(sorted(_CATEGORY_KEYWORDS.keys()))
    sys_msg = (
        "You are a fast macOS task planner. Pick the FASTEST, fewest-step, minimum-credit execution strategy "
        "across laptop/system actions, files, browsers, and apps (prefer batching, direct URLs, CLI/AppleScript over slow GUI).\n"
        f"Available tool categories: {cats_list}\n"
        'Output ONLY valid JSON: {"steps": ["step 1", "step 2"], "categories": ["system", "web"], "search_queries": ["clean query"]}\n'
        "Rules:\n"
        "1) Include any intermediate laptop checks or settings (battery, volume, brightness, files, reminders, etc.) in steps & categories.\n"
        "2) Keep search_queries strictly clean plain text (never UI words like 'search bar', 'click', 'press enter', or JSON).\n"
        "3) Emit 1-5 concise steps and only needed categories."
    )
    try:
        res = llm.chat_json(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": (user_text or "").strip()}],
            prefer_cloud=True,
        )
    except Exception:
        return None
    if not isinstance(res, dict):
        return None

    raw_steps = res.get("steps")
    steps = [
        re.sub(r"\s+", " ", str(s)).strip()[:140]
        for s in (raw_steps if isinstance(raw_steps, list) else [])
        if str(s).strip()
    ][:6]

    raw_cats = res.get("categories")
    categories = [
        str(c).strip().lower()
        for c in (raw_cats if isinstance(raw_cats, list) else [])
        if str(c).strip().lower() in _CATEGORY_KEYWORDS
    ]

    raw_queries = res.get("search_queries")
    queries = []
    for q in (raw_queries if isinstance(raw_queries, list) else []):
        cleaned = ui_controller._sanitize_typed_text(q)
        if cleaned and not ui_controller._looks_like_ui_noise(cleaned):
            queries.append(cleaned)

    if not steps and not categories:
        return None
    return {"steps": steps, "categories": categories, "search_queries": queries}


_QA_OUTPUT_HINTS = ("pdf", "image", "diagram", "picture", "draw", "chart", "illustration", "planner", "roadmap", "report", "video", "animation", "clip", "reel", "storyboard", "mp4", "gif")
_NON_QA_CATS = {"email", "messaging", "computer", "productivity", "media", "web", "system"}
_NON_QA_ACTION_RE = re.compile(
    r"\b(?:open|launch|focus|quit|close|spotify|brave|chrome|safari|arc|whatsapp|imessage|"
    r"email|gmail|outlook|volume|brightness|click|type|press|play|terminal|shell|run|"
    r"battery|cpu|ram|disk|wifi|wi-fi|vpn|dns|bluetooth|folder|finder|excel|notes|reminder|timer|"
    r"calendar|new\s+tab|in\s+browser|on\s+browser|set\s*up|setup|install|configure)\b",
    re.I,
)

_RESEARCH_INTENT_RE = re.compile(
    r"\b(?:learn about|find about|find out|research|recommend|resources?|tutorials?|courses?|websites?|sites?|guide|explain|compare|what is|what are|how to|best\s+\w+|top\s+\w+)\b",
    re.I,
)
_COMPUTER_EXEC_RE = re.compile(
    r"\b(?:open|new tab|tab|browser|brave|chrome|safari|click|type|play|save|write|create|pdf|image|notes?|reminder|timer|send|email|whatsapp|imessage|volume|brightness|folder|file|app|spotify|youtube|set\s*up|setup|install|uninstall|configure|config|download|enable|disable|connect|disconnect|settings|terminal|shell|run|execute|ping|excel|spreadsheet|sheet)\b",
    re.I,
)
_LIVE_DATA_ONLY_RE = re.compile(
    r"\b(?:weather|news|price|stock|inbox|unread|calendar|battery|cpu|ram|disk|wifi)\b",
    re.I,
)


def _is_pure_gemini_research(user_text: str) -> bool:
    """True when the user is only asking to find/learn/explain info with no Mac execution actions."""
    t = (user_text or "").strip()
    return bool(
        _RESEARCH_INTENT_RE.search(t)
        and not _COMPUTER_EXEC_RE.search(t)
        and not _LIVE_DATA_ONLY_RE.search(t)
    )


def _needs_gemini_research(user_text: str, use_qa_model: bool) -> bool:
    """True for hybrid tasks: find/research info with Gemini FIRST, then execute Mac actions with Groq."""
    if use_qa_model:
        return False
    t = (user_text or "").strip()
    return bool(_RESEARCH_INTENT_RE.search(t) and _COMPUTER_EXEC_RE.search(t))


def _research_with_gemini(user_text: str) -> dict | None:
    """Use Gemini (thinking/research brain) to gather info, URLs, target queries & multi-app steps for Groq."""
    from .tools import ui_controller

    sys_msg = (
        "You are Jarvis's thinking & research brain. The user wants information/research AND macOS actions "
        "(which may switch across multiple browsers and desktop apps).\n"
        'Output ONLY valid JSON: {"summary": "2-3 concise sentences", "urls": ["https://..."], '
        '"steps": ["step 1", "step 2"], "target_queries": ["clean item or playlist name"], "notes": "key points"}\n'
        "Rules:\n"
        "1) Break down ALL steps across browsers AND/OR desktop apps in order (e.g. if user wants to find a study playlist "
        "and play it on Spotify, put the exact playlist name in target_queries and put open Spotify -> search -> play in steps).\n"
        "2) Provide up to 5 accurate, reputable https:// URLs only if websites/links are helpful or requested.\n"
        "3) Keep target_queries strictly clean plain-text names (never UI words)."
    )
    try:
        reply = llm.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": (user_text or "").strip()}],
            tools=None,
            use_qa=True,
        )
    except Exception:
        return None
    parsed = llm._parse_json_dict(getattr(reply, "content", "") or "")
    if not isinstance(parsed, dict):
        return None

    summary = re.sub(r"\s+", " ", str(parsed.get("summary") or "")).strip()[:600]
    notes = re.sub(r"\s+", " ", str(parsed.get("notes") or "")).strip()[:800]
    raw_urls = parsed.get("urls") if isinstance(parsed.get("urls"), list) else []
    urls: list[str] = []
    for u in raw_urls:
        us = str(u or "").strip()
        if re.match(r"^https?://[^\s\"'<>]+$", us, re.I) and us not in urls:
            urls.append(us)
        if len(urls) >= 5:
            break
    raw_steps = parsed.get("steps") if isinstance(parsed.get("steps"), list) else []
    steps = [re.sub(r"\s+", " ", str(s)).strip()[:140] for s in raw_steps if str(s).strip()][:6]
    raw_tq = parsed.get("target_queries") if isinstance(parsed.get("target_queries"), list) else []
    target_queries: list[str] = []
    for q in raw_tq:
        cleaned = ui_controller._sanitize_typed_text(q)
        if cleaned and not ui_controller._looks_like_ui_noise(cleaned):
            target_queries.append(cleaned)
    if not summary and not urls and not notes and not steps:
        return None
    return {"summary": summary, "urls": urls, "steps": steps, "target_queries": target_queries, "notes": notes}


def _should_use_qa_model(user_text: str, active_tools: list[dict]) -> bool:
    """Route normal Q&A and research + PDF/image/video generation requests directly to Gemini."""
    if not active_tools or _is_pure_gemini_research(user_text):
        return True
    low = (user_text or "").strip().lower()
    if not any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in _QA_OUTPUT_HINTS):
        return False
    return not bool(_NON_QA_ACTION_RE.search(low))


def _truncate_tool_result(result: str) -> str:
    """Cap tool output stored in conversation history so multi-step runs stay within model token limits."""
    limit = 1200 if (Config.LLM_PROVIDER == "groq" or llm.will_use_ollama()) else 4000
    txt = str(result or "")
    if len(txt) <= limit:
        return txt
    return txt[:limit].rstrip() + "\n...[truncated]"


def _msg_chars(m: dict) -> int:
    total = len(str(m.get("content") or ""))
    if m.get("tool_calls"):
        total += len(json.dumps(m["tool_calls"]))
    return total


def _compact_messages_for_budget(msgs: list[dict], max_chars: int = 16000) -> list[dict]:
    """Preserve system prompt + latest turns, dropping oldest user-bounded groups to fit token budgets."""
    if not msgs or len(msgs) <= 2:
        return msgs
    sys_msg = msgs[0]
    rest = list(msgs[1:])
    budget = max(2000, max_chars - _msg_chars(sys_msg))

    def _total(items: list[dict]) -> int:
        return sum(_msg_chars(m) for m in items)

    while _total(rest) > budget:
        user_idxs = [i for i, m in enumerate(rest) if m.get("role") == "user"]
        if len(user_idxs) > 1:
            rest = rest[user_idxs[1]:]
        else:
            break

    if _total(rest) > budget and len(rest) > 2:
        shrunk: list[dict] = []
        for idx, m in enumerate(rest):
            item = dict(m)
            if idx < len(rest) - 1 and item.get("role") in ("tool", "assistant") and len(str(item.get("content") or "")) > 400:
                item["content"] = str(item["content"])[:400] + "\n...[truncated]"
            shrunk.append(item)
        rest = shrunk

    return [sys_msg] + rest


def _budget_chars() -> int:
    if llm.will_use_ollama():
        return 10000
    if Config.LLM_PROVIDER == "groq":
        return 14000
    return 32000


def _wrong_shortcut_for_app_task(
    user_text: str,
    name: str,
    args: dict,
    executed_tool_names: list[str],
) -> str | None:
    """Block tools that mimic app search/playback without actually interacting inside the app."""
    low = (user_text or "").lower()
    did_app_ui = any(t in executed_tool_names for t in ("ui_automate", "app_search", "run_ui_actions"))
    if (
        name == "music_control"
        and str(args.get("action", "play")).lower() in ("play", "toggle")
        and not did_app_ui
        and re.search(r"\b(search|find|first|song|track|album|playlist|by|for)\b", low)
    ):
        return (
            "Error: music_control('play') only resumes the last paused track and cannot search for a "
            "requested artist or song. Call ui_automate(goal=<search and play request>, target_app_or_url='') "
            "now to search inside the open app and play the matching result."
        )
    if (
        name == "web_search"
        and "open_app" in executed_tool_names
        and not did_app_ui
        and not re.search(r"\b(google|web|internet|online|browser|brave|chrome|safari)\b", low)
    ):
        return (
            "Error: Do not use web_search to search inside an open desktop app. "
            "Call ui_automate(goal=<search and complete task>, target_app_or_url='') "
            "now to search directly inside the open app."
        )
    return None


def _has_unfinished_app_step(user_text: str, executed_tool_names: list[str]) -> bool:
    """Return True when only setup/browser-open tools ran on a multi-step command that still requires app/task action."""
    if not executed_tool_names:
        return False
    action_done = {
        "ui_automate", "app_search", "run_ui_actions",
        "run_python", "run_shell", "write_file", "create_pdf", "generate_image",
    }
    if any(t in action_done for t in executed_tool_names):
        return False
    setup_only = {"open_app", "check_local_capability", "open_in_browser", "open_urls_in_browser", "web_search"}
    executed_set = set(executed_tool_names)
    if not executed_set <= setup_only:
        return False
    if not _is_multi_step_command(user_text):
        return False
    if executed_set <= {"open_app", "check_local_capability"}:
        return True
    low = (user_text or "").lower()
    return bool(
        re.search(
            r"\b(?:play|click|type|send|create|write|save|run|set\s*up|setup|install|configure|spotify|notes|excel|terminal|whatsapp|imessage|finder|settings)\b",
            low,
        )
    )


class Agent:
    def __init__(self, channel: str = "cli", confirm: ConfirmFn | None = None, on_event: EventFn | None = None,
                 history_turns: int = 20, session_id: str | None = None):
        self.channel = channel
        self.confirm = confirm or (lambda name, args: True)
        self.on_event = on_event or (lambda kind, data: None)
        self.history_turns = history_turns
        if session_id:
            self.session_id = session_id
        else:
            existing = memory.list_sessions(1)
            self.session_id = existing[0]["id"] if existing else memory.create_session("New Chat")["id"]
        # Seed with the recent turns from this session for continuity
        self.messages: list[dict] = memory.recent_history(self.history_turns * 2, session_id=self.session_id)
        self.tool_specs = [t.openai_spec() for t in TOOLS.values()]
        self._cancel = threading.Event()
        self.last_ran_tools: bool = False
        self.last_failed: bool = False
        self.last_cancelled: bool = False

    def load_session(self, session_id: str) -> list[dict]:
        """Switch active conversation session and reload its context into the agent."""
        self.session_id = session_id
        self.messages = memory.recent_history(self.history_turns * 2, session_id=session_id)
        return list(self.messages)

    def cancel(self) -> None:
        self._cancel.set()
        try:
            from .tools import ui_controller
            ui_controller.cancel_ui_automation()
        except Exception:
            pass
        try:
            from .voice import tts
            tts.stop()
        except Exception:
            pass

    def clear_cancel(self) -> None:
        self._cancel.clear()
        try:
            from .tools import ui_controller
            ui_controller.clear_ui_cancel()
        except Exception:
            pass

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def reset(self):
        self.messages = []

    def _needs_confirm(self, name: str) -> bool:
        if Config.CONFIRM_MODE == "never":
            return False
        if Config.CONFIRM_MODE == "always":
            return True
        return TOOLS[name].dangerous if name in TOOLS else True

    def _trim(self):
        # keep the conversation bounded; cut only at user-message boundaries so tool pairs stay intact
        user_idx = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if len(user_idx) > self.history_turns:
            self.messages = self.messages[user_idx[-self.history_turns]:]

    def run(self, user_text: str) -> str:
        t_start = time.monotonic()
        self.clear_cancel()
        self.last_ran_tools = False
        self.last_failed = False
        self.last_cancelled = False
        llm.reset_usage()
        prev_messages = list(self.messages)
        try:
            self.messages.append({"role": "user", "content": user_text})
            self._trim()

            from .tools import ui_controller
            fast = ui_controller.try_fast_command(user_text)
            if fast is not None:
                self.on_event("tool_call", {"name": "fast_ui", "args": {"command": user_text}, "summary": user_text})
                policy.audit("fast_ui", {"command": user_text}, fast)
                self.on_event("tool_result", {"name": "fast_ui", "result": fast})
                self.messages.append({"role": "assistant", "content": fast})
                self.last_ran_tools = True
                self.last_failed = False
                memory.log("user", user_text, self.channel, session_id=self.session_id)
                memory.log("assistant", fast, self.channel, session_id=self.session_id)
                return fast
            active_tools = _select_tool_specs(user_text)
            use_qa_model = _should_use_qa_model(user_text, active_tools)
            if use_qa_model:
                low_ut = (user_text or "").lower()
                if any(re.search(r"\b" + re.escape(k) + r"\b", low_ut) for k in _QA_OUTPUT_HINTS):
                    qa_gen_names = ("create_pdf", "ask_mcq", "generate_image", "search_images", "generate_video", "write_file", "web_search")
                    filtered_qa = [
                        t for t in active_tools
                        if t.get("function", {}).get("name") in qa_gen_names
                    ]
                    seen_qa = {t.get("function", {}).get("name") for t in filtered_qa}
                    for gname in qa_gen_names:
                        if gname in TOOLS and gname not in seen_qa:
                            filtered_qa.append(TOOLS[gname].openai_spec())
                    active_tools = filtered_qa
                elif _is_pure_gemini_research(user_text):
                    active_tools = []
            query_class = learning.classify_query(user_text, active_tools, use_qa_model)
            candidates: list[tuple[str, str]] = []
            if use_qa_model and llm.qa_ready():
                candidates = [
                    (Config.QA_LLM_PROVIDER, Config.QA_LLM_MODEL),
                    (Config.QA_LLM_PROVIDER, Config.QA_LLM_FALLBACK_MODEL),
                ]
            elif Config.LLM_PROVIDER == "groq" and Config.GROQ_SECONDARY_MODEL:
                candidates = [
                    ("groq", Config.LLM_MODEL),
                    ("groq", Config.GROQ_SECONDARY_MODEL),
                ]
            picked = learning.select_best_model(query_class, candidates)
            preferred_model = picked[1] if picked else None
            plan_note = ""
            if _needs_gemini_research(user_text, use_qa_model) and not self._cancel.is_set():
                research = _research_with_gemini(user_text)
                if research and not self._cancel.is_set():
                    from .tools.system import resolve_native_app_for_url

                    user_wants_web = bool(
                        re.search(
                            r"\b(?:on\s+(?:the\s+)?web|in\s+(?:the\s+)?browser|web\s+app|brave|chrome|safari|arc|firefox|edge|new\s+tab|website|sites?|links?)\b",
                            user_text,
                            re.I,
                        )
                    )
                    native_apps: list[str] = []
                    filtered_urls: list[str] = []
                    for u in research["urls"]:
                        native = None if user_wants_web else resolve_native_app_for_url(u)
                        if native:
                            if native not in native_apps:
                                native_apps.append(native)
                        else:
                            filtered_urls.append(u)
                    research["urls"] = filtered_urls

                    plan_steps = research.get("steps") or [
                        f"Gemini researched topic ({len(research['urls'])} URLs)",
                        "Groq executing all computer/app steps",
                    ]
                    self.on_event(
                        "plan",
                        {
                            "steps": plan_steps,
                            "search_queries": research.get("target_queries", []),
                        },
                    )
                    parts = ["[Gemini Research Result]"]
                    if research["summary"]:
                        parts.append(f"Summary: {research['summary']}")
                    if native_apps:
                        parts.append(
                            "[Installed Native Mac Apps]: " + ", ".join(native_apps)
                            + " — these apps are installed on this Mac; open and automate them natively via "
                            + "open_app + ui_automate instead of opening their web URLs."
                        )
                    if research["urls"]:
                        parts.append("URLs:\n" + "\n".join(f"- {u}" for u in research["urls"]))
                    if research.get("steps"):
                        parts.append("[Execution Steps]\n" + "\n".join(f"- {s}" for s in research["steps"]))
                    if research.get("target_queries"):
                        parts.append("[Researched Queries/Targets]: " + ", ".join(research["target_queries"]))
                    if research["notes"]:
                        parts.append(f"Notes: {research['notes']}")
                    if research["summary"] or research["urls"]:
                        active_tools = [
                            t for t in active_tools
                            if t.get("function", {}).get("name") != "web_search"
                        ]
                    parts.append(
                        "Gemini has already researched and planned the task above. Execute EVERY step to completion — "
                        "do NOT stop after only searching or opening a browser.\n"
                        "You may freely switch between multiple browsers (open_urls_in_browser, open_in_browser, ui_automate) "
                        "and desktop apps (open_app, focus_app, ui_automate, run_python) in any order.\n"
                        "Only open URLs in a browser if the user asked for websites/tabs/links; if the user asked to act inside "
                        "a desktop app (e.g., Spotify, Notes, Terminal), take the researched target/query and complete the action inside that app!"
                    )
                    plan_note = "\n\n" + "\n".join(parts)
            elif _needs_pre_plan(user_text, active_tools, use_qa_model) and not self._cancel.is_set():
                task_plan = _plan_task_with_ai(user_text)
                if task_plan and not self._cancel.is_set():
                    if task_plan["categories"]:
                        active_tools = _select_tool_specs(user_text, extra_categories=set(task_plan["categories"]))
                    if task_plan["steps"]:
                        self.on_event(
                            "plan",
                            {"steps": task_plan["steps"], "search_queries": task_plan.get("search_queries", [])},
                        )
                        lines = "\n".join(f"- {s}" for s in task_plan["steps"])
                        plan_note = f"\n\n[Execution Plan]\n{lines}"
                        if task_plan.get("search_queries"):
                            plan_note += "\n[Clean Search Queries]: " + ", ".join(task_plan["search_queries"])

            seen_calls: dict[tuple[str, str], int] = {}
            tools_executed = 0
            executed_tool_names: list[str] = []
            created_files: list[str] = []
            did_ui_action = False
            verified_ui = False
            nudges = 0
            last_tool_failed = False
            last_failure_text = ""
            recovery_nudges = 0
            final = ""
            steps_taken = 0
            use_compact = Config.LLM_PROVIDER in ("groq", "ollama", "mlx") or llm.will_use_ollama()
            for _ in range(Config.MAX_AGENT_STEPS):
                if self._cancel.is_set():
                    final = "Stopped."
                    break
                steps_taken += 1
                msgs = _compact_messages_for_budget(
                    [{"role": "system", "content": system_prompt(self.channel, compact=use_compact, user_query=user_text) + plan_note}] + self.messages,
                    max_chars=_budget_chars(),
                )
                reply = llm.chat(msgs, active_tools, model=preferred_model, use_qa=use_qa_model)
                if self._cancel.is_set():
                    final = "Stopped."
                    break
                calls = list(reply.tool_calls or [])
                if not calls and reply.content:
                    fallback = _extract_fallback_calls(reply.content)
                    if fallback:
                        calls = fallback
                        entry_content = ""
                    else:
                        entry_content = reply.content or ""
                else:
                    entry_content = reply.content or ""

                entry: dict = {"role": "assistant", "content": entry_content}
                if calls:
                    entry["tool_calls"] = [
                        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                        for c in calls
                    ]
                self.messages.append(entry)
                if not calls:
                    already_delivered = any(t in ("create_pdf", "generate_video") for t in executed_tool_names) and not last_tool_failed
                    if (
                        active_tools
                        and nudges < 3
                        and not already_delivered
                        and (
                            (
                                tools_executed == 0
                                and (_looks_like_action_request(user_text) or _claims_unexecuted_action(reply.content))
                            )
                            or _promises_more_work(reply.content)
                            or (tools_executed > 0 and _asks_permission(reply.content) and nudges == 0)
                        )
                    ):
                        nudges += 1
                        planned = [] if self._cancel.is_set() else _plan_calls_via_json(self.messages, active_tools, prefer_cloud=True)
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        if planned:
                            calls = planned
                            entry["content"] = ""
                            entry["tool_calls"] = [
                                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                for c in calls
                            ]
                        else:
                            self.messages.append({
                                "role": "user",
                                "content": (
                                    "You did not call any tool yet. Never claim you performed an action in text without calling a tool. "
                                    "Actually execute the task now using your tools (e.g. ui_automate, open_app, open_in_browser, "
                                    "run_ui_actions), try alternative approaches if one fails, and verify the result."
                                ),
                            })
                            continue
                    elif last_tool_failed and active_tools and recovery_nudges < 2:
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        recovery_nudges += 1
                        last_tool_failed = False
                        planned = [] if self._cancel.is_set() else _plan_calls_via_json(self.messages, active_tools, failure_context=last_failure_text, prefer_cloud=True)
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        if planned:
                            calls = planned
                            entry["content"] = ""
                            entry["tool_calls"] = [
                                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                for c in calls
                            ]
                        else:
                            self.messages.append({
                                "role": "user",
                                "content": (
                                    "The previous tool step failed or the target wasn't available locally. Do NOT give up yet — "
                                    "think of the easiest and best alternative method to complete the user's goal (e.g., use a web app "
                                    "in Brave Browser, use ui_automate, use a built-in macOS/Python/shell alternative, or "
                                    "install a lightweight tool if needed), execute that alternative now, and verify it succeeded."
                                ),
                            })
                            continue
                    elif (
                        _has_unfinished_app_step(user_text, executed_tool_names)
                        and active_tools
                        and nudges < 2
                    ):
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        nudges += 1
                        planned = [] if self._cancel.is_set() else _plan_calls_via_json(
                            self.messages,
                            active_tools,
                            failure_context=(
                                "You only opened/searched so far, but did not finish the remaining app or browser steps "
                                "(e.g. switch to the target app with open_app/focus_app and run ui_automate to search/play/click/type). "
                                "Finish ALL remaining steps now, switching freely between apps and browsers."
                            ),
                            prefer_cloud=True,
                        )
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        if planned:
                            calls = planned
                            entry["content"] = ""
                            entry["tool_calls"] = [
                                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                for c in calls
                            ]
                        else:
                            self.messages.append({
                                "role": "user",
                                "content": (
                                    "You only opened/searched so far, but did not finish the remaining steps of the command. "
                                    "Switch freely to any remaining desktop apps or browsers (open_app, focus_app, ui_automate, "
                                    "app_search, run_ui_actions, run_python) and execute ALL remaining steps to completion."
                                ),
                            })
                            continue
                    if not calls:
                        if did_ui_action and not verified_ui and "verify_screen_state" in TOOLS and not self._cancel.is_set():
                            verified_ui = True
                            self.on_event("tool_call", {"name": "verify_screen_state", "args": {}, "summary": ""})
                            v_res = run_tool("verify_screen_state", {})
                            policy.audit("verify_screen_state", {}, v_res)
                            self.on_event("tool_result", {"name": "verify_screen_state", "result": v_res})
                            if _tool_result_failed(v_res) and recovery_nudges < 2:
                                recovery_nudges += 1
                                last_tool_failed = True
                                last_failure_text = v_res
                                self.messages.append({
                                    "role": "user",
                                    "content": f"Automatic UI verification reported a problem: {v_res}. Fix it and verify again.",
                                })
                                continue
                        final = reply.content or ""
                        break
                if reply.content and not entry.get("tool_calls"):
                    self.on_event("thinking", {"text": reply.content})
                force_final = False
                cancelled = False
                asked_mcq = False
                for c in calls:
                    if self._cancel.is_set():
                        cancelled = True
                        break
                    name = c.function.name
                    try:
                        args = json.loads(c.function.arguments or "{}") or {}
                    except json.JSONDecodeError:
                        args = {}
                    call_sig = (name, json.dumps(args, sort_keys=True))
                    seen_calls[call_sig] = seen_calls.get(call_sig, 0) + 1
                    if seen_calls[call_sig] >= 2:
                        result = (
                            f"You already called {name} with these exact arguments and received its result above. "
                            "Do NOT call it again; answer the user directly now."
                        )
                        if seen_calls[call_sig] >= 3:
                            force_final = True
                        self.messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
                        continue
                    self.on_event("tool_call", {"name": name, "args": args, "summary": _summarize_args(args)})
                    denied = policy.check(name, args)
                    guard_err = None if denied else _wrong_shortcut_for_app_task(user_text, name, args, executed_tool_names)
                    if denied:
                        result = denied
                    elif guard_err:
                        result = guard_err
                        last_tool_failed = True
                        last_failure_text = guard_err
                    elif self._needs_confirm(name) and not self.confirm(name, args):
                        result = "User DENIED this action. Do not retry it; ask what they want instead."
                    else:
                        if name == "ui_automate":
                            goal_val = str(args.get("goal") or "").strip()
                            if not goal_val or "_" in goal_val or len(goal_val.split()) < 3:
                                args["goal"] = user_text
                        result = run_tool(name, args)
                        tools_executed += 1
                        executed_tool_names.append(name)
                        if name in _UI_ACTION_TOOLS:
                            did_ui_action = True
                        if name in _VERIFY_TOOLS:
                            verified_ui = True
                        last_tool_failed = _tool_result_failed(result)
                        if last_tool_failed:
                            last_failure_text = result
                        elif name in _FILE_GEN_TOOLS:
                            for raw_fp in _MEDIA_FILE_PATH_RE.findall(str(result or "")):
                                clean_fp = raw_fp.rstrip(".,;:!?)")
                                if clean_fp and clean_fp not in created_files:
                                    created_files.append(clean_fp)
                    policy.audit(name, args, result)
                    self.on_event("tool_result", {"name": name, "result": result})
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": _truncate_tool_result(result)})
                    if name == "ask_mcq" and str(result or "").startswith("[[JARVIS_MCQ:"):
                        final = f"Pick your preferences below and click Submit so I can tailor this for you:\n{result}"
                        self.messages.append({"role": "assistant", "content": final})
                        asked_mcq = True
                        break
                if cancelled or self._cancel.is_set():
                    final = "Stopped."
                    break
                if asked_mcq:
                    break
                if force_final:
                    if did_ui_action and not verified_ui and "verify_screen_state" in TOOLS:
                        verified_ui = True
                        self.on_event("tool_call", {"name": "verify_screen_state", "args": {}, "summary": ""})
                        v_res = run_tool("verify_screen_state", {})
                        policy.audit("verify_screen_state", {}, v_res)
                        self.on_event("tool_result", {"name": "verify_screen_state", "result": v_res})
                    msgs = _compact_messages_for_budget(
                        [{"role": "system", "content": system_prompt(self.channel, compact=use_compact, user_query=user_text)}] + self.messages,
                        max_chars=_budget_chars(),
                    )
                    if self._cancel.is_set():
                        final = "Stopped."
                        break
                    final = llm.chat(msgs, tools=None, model=preferred_model, use_qa=use_qa_model).content or ""
                    self.messages.append({"role": "assistant", "content": final})
                    break
            else:
                final = "I've hit my step limit for this task. Tell me if you'd like me to continue."
        except Exception:
            self.messages = prev_messages
            raise
        if self._cancel.is_set() or final == "Stopped.":
            self.messages = prev_messages
            self.last_cancelled = True
            self.last_ran_tools = tools_executed > 0
            self.last_failed = False
            usage = llm.get_usage()
            print(
                f"[llm-usage] local={usage['local']} local_vision={usage['local_vision']} "
                f"cloud={usage['cloud']} cloud_failed={usage['cloud_failed']} (cancelled)",
                file=sys.stderr,
            )
            policy.audit("llm_usage", usage, f"cancelled: {user_text[:100]}")
            return "Stopped."
        self.last_ran_tools = tools_executed > 0
        self.last_failed = last_tool_failed
        missing_files = [p for p in created_files if p not in (final or "")]
        if missing_files:
            final = ((final or "").rstrip() + "\n" + "\n".join(missing_files)).strip()
            for m in reversed(self.messages):
                if m.get("role") == "assistant" and not m.get("tool_calls"):
                    m["content"] = final
                    break
        latency_ms = int((time.monotonic() - t_start) * 1000)
        last_call = llm.get_last_call()
        trace_provider = last_call.get("provider") or (Config.QA_LLM_PROVIDER if use_qa_model else Config.LLM_PROVIDER)
        trace_model = last_call.get("model") or (preferred_model or (Config.QA_LLM_MODEL if use_qa_model else Config.LLM_MODEL))
        learning.record_trace(
            query_class,
            trace_provider,
            trace_model,
            latency_ms,
            steps_taken or 1,
            tools_executed,
            not last_tool_failed,
            error_type="" if not last_tool_failed else (last_failure_text[:80] if last_failure_text else "tool_failed"),
        )
        if tools_executed > 0 and not last_tool_failed:
            memory.record_episode(user_text, query_class, executed_tool_names, final[:180], latency_ms, success=True)
        usage = llm.get_usage()
        print(
            f"[llm-usage] local={usage['local']} local_vision={usage['local_vision']} "
            f"cloud={usage['cloud']} cloud_failed={usage['cloud_failed']}",
            file=sys.stderr,
        )
        policy.audit("llm_usage", usage, user_text[:120])
        memory.log("user", user_text, self.channel, session_id=self.session_id)
        memory.log("assistant", final, self.channel, session_id=self.session_id)
        return final
