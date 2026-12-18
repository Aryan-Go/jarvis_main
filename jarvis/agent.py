"""The agent loop: LLM <-> tools, with confirmation for dangerous actions and persistent memory."""
from __future__ import annotations

import ast
import json
import re
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable
import uuid

from . import learning, llm, memory, policy
from .config import Config
from .prompts import system_prompt
from .tools import TOOLS, run_tool

@dataclass
class PlanStep:
    text: str
    done: bool = False


def _render_plan(plan: list[PlanStep], step_idx: int, queries: list[str]) -> str:
    """Render the plan with live progress markers for injection into the system prompt."""
    if not plan:
        return ""
    lines = []
    for i, s in enumerate(plan):
        if s.done or i < step_idx:
            mark = "[done]"
        elif i == step_idx:
            mark = "[now] "
        else:
            mark = "[todo]"
        lines.append(f"{i + 1}. {mark} {s.text}")
    text = "\n\n[Execution Plan]\n" + "\n".join(lines)
    if queries:
        text += "\n[Clean Search Queries]: " + ", ".join(queries)
    text += (
        "\nFollow the plan step by step. Run `[now]` now, then continue until every step is [done]. "
        "Never claim a step succeeded unless a tool returned output proving it."
    )
    return text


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


def _calls_payload(calls: list) -> list[dict]:
    return [
        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
        for c in calls
    ]


def _scan_balanced_call(content: str, open_idx: int) -> int | None:
    """Return index of matching ')' for '(' at `open_idx`, respecting quoted strings and escapes."""
    depth = 0
    i = open_idx
    n = len(content)
    quote: str | None = None
    while i < n:
        ch = content[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if len(quote) == 3:
                if content[i:i + 3] == quote:
                    quote = None
                    i += 3
                    continue
            elif ch == quote:
                quote = None
            i += 1
            continue
        if content[i:i + 3] in ('"""', "'''"):
            quote = content[i:i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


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

    # Fallback: string-aware balanced scan for python-style function calls e.g. func(arg1="val") or func({...})
    tool_names = set(TOOLS.keys())
    head_re = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(tool_names, key=len, reverse=True)) + r")\s*\(")
    pos = 0
    while pos < len(content):
        m = head_re.search(content, pos)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = _scan_balanced_call(content, open_idx)
        if close_idx is None:
            pos = m.end()
            continue
        call_str = content[m.start():close_idx + 1]
        pos = close_idx + 1
        try:
            parsed = ast.parse(call_str).body[0]
            if isinstance(parsed, ast.Expr) and isinstance(parsed.value, ast.Call):
                name = parsed.value.func.id
                args: dict = {}
                if parsed.value.args and len(parsed.value.args) == 1 and not parsed.value.keywords:
                    try:
                        val = ast.literal_eval(parsed.value.args[0])
                        if isinstance(val, dict):
                            args = val
                    except Exception:
                        pass
                for kw in parsed.value.keywords:
                    if kw.arg:
                        args[kw.arg] = ast.literal_eval(kw.value)
                results.append(_make_call(name, args))
        except Exception:
            pass

    return results


_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "mail", "inbox", "unread", "gmail", "outlook", "reply", "subject"),
    "messaging": ("whatsapp", "imessage", "message", "text", "chat", "contact", "phone", "send to", "dm"),
    "files": ("file", "folder", "directory", "desktop", "download", "document", "pdf", "create pdf", "export pdf", "save as pdf", "docx", "read", "write", "copy", "move", "delete", "trash", "search file", "generate image", "create image", "image", "diagram", "draw", "picture", "video", "animation", "clip", "reel", "storyboard", "mp4", "gif", "spreadsheet", "xlsx", "csv", "chart", "plot", "python", "script", "vscode", "vs code", "ghostty", "command code", "cmd", "code", "coding", "refactor", "debug", "implement", "function", "class", "program"),
    "computer": ("screen", "screenshot", "click", "type", "press", "key", "shortcut", "scroll", "mouse", "drag", "menu", "look", "see", "window", "button", "ocr", "permission"),
    "productivity": ("reminder", "calendar", "event", "schedule", "meeting", "note", "notes", "timer", "alarm", "briefing", "todo"),
    "media": ("music", "song", "track", "spotify", "play", "pause", "next", "previous", "resume", "album", "playlist", "artist", "youtube"),
    "web": ("weather", "news", "headline", "google", "web", "website", "url", "http", "link", "article", "youtube", "browser", "brave", "chrome", "safari"),
    "system": ("app", "close", "quit", "battery", "cpu", "ram", "disk", "wifi", "wi-fi", "bluetooth", "dark mode", "brightness", "volume", "mute", "clipboard", "paste", "lock", "sleep", "restart", "shutdown", "trash", "installed", "running", "shell", "terminal", "command", "script", "vpn", "dns", "network", "settings", "setup", "set up", "install", "configure", "download"),
    "memory": ("remember", "forget", "recall", "know about me", "my name", "my favorite", "preference", "fact", "learning", "stats", "trace"),
    "skills": ("skill", "playbook", "workflow", "routine", "repeat"),
}


_MINIMAL_OLLAMA_TOOLS = {
    "open_app", "focus_app", "ui_automate", "open_in_browser", "web_search", "remember_fact",
}
_CLOUD_CORE_TOOLS = {
    "open_app", "focus_app", "app_search", "quit_app", "list_running_apps", "list_installed_apps",
    "check_local_capability", "system_status", "volume", "music_control", "set_directory",
    "run_shell", "run_applescript", "run_python", "read_file", "write_file", "list_folder",
    "search_files", "move_file", "copy_file", "trash_file", "open_path", "make_folder",
    "web_search", "open_in_browser", "open_urls_in_browser", "inspect_browser_dom",
    "get_weather", "set_timer", "create_reminder", "remember_fact", "recall",
    "ui_automate", "inspect_screen", "run_ui_actions", "verify_screen_state",
    "look_at_screen", "click_text", "type_text", "press_keys", "read_screen_text",
    "ask_mcq", "show_notification", "open_project_in_vscode", "write_code_in_vscode",
}
_CODING_EXTRA_TOOLS = {
    "run_shell", "set_directory", "read_file", "list_folder", "write_file",
    "ask_mcq", "open_project_in_vscode", "write_code_in_vscode", "run_command_code", "run_in_visible_terminal",
}

_CODING_TASK_RE = re.compile(
    r"\b(?:implement|new\s+feature|add\s+(?:a\s+)?feature|write\s+(?:the\s+)?code|coding|"
    r"vs\s*code|vscode|swift|xcode|refactor|fix\s+(?:the\s+)?bug|debug|compile|"
    r"build\s+(?:the\s+)?app|reinstall\s+(?:the\s+)?app|command\s+code)\b",
    re.I,
)


def _is_coding_task(user_text: str) -> bool:
    return bool(_CODING_TASK_RE.search(user_text or ""))

# Text that implies a shell/CLI/path task and must always see run_shell + set_directory.
_SHELL_TASK_RE = re.compile(
    r"\b(shell|terminal|bash|zsh|script|applescript|command line|brew|pip|python|git|npm|node|swift|"
    r"xcodebuild|make|cd|ls|pwd|cat|mkdir|grep|build|compile|run)\b"
    r"|(?:^|\s)(?:~/|/Users/|/opt/|/usr/|\./|\.\./)",
    re.I,
)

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
    "cd", "pwd", "ls", "git", "make", "swift", "npm", "build", "compile", "navigate",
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
    "started playing", "[executed tool:",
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


_PROMISES_WORK_RE = re.compile(
    r"\b(?:i will|i'll|i am going to|i'm going to|let me)\s+(?:now\s+)?"
    r"(?:add|implement|create|write|edit|update|fix|build|run|install|uninstall|reinstall|integrate|check|inspect|open|search|find|restore|continue|proceed|move|start)\b"
    r"|\b(?:i am|i'm|and am)\s+ready\s+to\s+(?:implement|add|integrate|restore|build|run|continue|proceed|write|fix)\b",
    re.I,
)


def _promises_more_work(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(p in low for p in _INCOMPLETE_PROMISE_PHRASES) or bool(_PROMISES_WORK_RE.search(low))


_UI_ACTION_TOOLS = {
    "app_search", "ui_automate", "run_ui_actions",
    "click_text", "type_text", "press_keys", "mouse_click",
}

_VERIFY_TOOLS = {
    "verify_screen_state", "inspect_screen", "read_screen_text", "look_at_screen",
}

_FILE_GEN_TOOLS = {
    "create_pdf", "generate_image", "search_images", "generate_video", "run_python", "write_file",
    "open_project_in_vscode", "write_code_in_vscode", "run_command_code", "run_in_visible_terminal",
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

    compact_provider = llm.will_use_ollama() or Config.LLM_PROVIDER in ("groq", "cerebras")
    if not compact_provider and not matched_cats:
        return [t.openai_spec() for t in TOOLS.values()]

    chosen: set[str] = set(_MINIMAL_OLLAMA_TOOLS if compact_provider else _CLOUD_CORE_TOOLS)
    if _is_coding_task(user_text):
        chosen.update(_CODING_EXTRA_TOOLS)
    for cat in matched_cats:
        for name, t in TOOLS.items():
            if t.category == cat:
                chosen.add(name)
    if "web" in matched_cats or "computer" in matched_cats:
        chosen.add("inspect_browser_dom")
    if compact_provider and not _SHELL_TASK_RE.search(low) and not _is_coding_task(user_text):
        chosen.discard("run_shell")
        chosen.discard("run_applescript")
        chosen.discard("set_directory")
    elif _SHELL_TASK_RE.search(low) or _is_coding_task(user_text):
        chosen.add("run_shell")
        chosen.add("set_directory")
    return [TOOLS[n].openai_spec() for n in sorted(chosen) if n in TOOLS]


_CONDITIONAL_RE = re.compile(r"\b(?:if|unless|when|whenever|otherwise)\b", re.I)


def _needs_pre_plan(user_text: str, active_tools: list[dict], use_qa_model: bool) -> bool:
    """Return True only for genuinely complex multi-domain, conditional, or shell/coding workflows."""
    if Config.AGENT_FAST_MODE:
        return False
    if not active_tools or use_qa_model:
        return False
    low = (user_text or "").strip().lower()
    if _CONDITIONAL_RE.search(low):
        return True
    if _SHELL_TASK_RE.search(low):
        return True
    matched_cats = set(_match_categories(low))
    return len(matched_cats) >= 3


def _plan_task_with_ai(user_text: str) -> dict | None:
    """Discuss the task with the AI first to pick the fastest, lowest-token strategy across laptop + app steps."""
    from .tools import ui_controller

    cats_list = ", ".join(sorted(_CATEGORY_KEYWORDS.keys()))
    sys_msg = (
        "You are a fast macOS task planner. Pick the FASTEST, fewest-step, minimum-credit execution strategy "
        "across laptop/system actions, files, browsers, and apps (prefer batching, direct URLs, CLI/AppleScript over slow GUI).\n"
        f"Available tool categories: {cats_list}\n"
        'Output ONLY valid JSON: {"steps": ["step 1", "step 2"], "categories": ["system", "web"], "search_queries": ["clean query"], '
        '"clarifying_questions": []}\n'
        "Rules:\n"
        "1) Include any intermediate laptop checks or settings (battery, volume, brightness, files, reminders, etc.) in steps & categories.\n"
        "2) Keep search_queries strictly clean plain text (never UI words like 'search bar', 'click', 'press enter', or JSON).\n"
        "3) Emit 1-5 concise steps and only needed categories.\n"
        "4) Populate clarifying_questions (up to 4 items of {\"question\": \"...\", \"options\": [\"A\", \"B\"], \"multi\": false}) "
        "ONLY when the request is genuinely ambiguous/underspecified (e.g., building a project/app/script or creating a custom PDF/report/video "
        "without specifying style, stack, audience, or scope). Leave clarifying_questions as [] for clear direct commands (playing music, "
        "opening apps, checking status, running a known command) or when 'My preferences:' is already present."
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

    raw_cqs = res.get("clarifying_questions")
    clarifying_questions: list[dict] = []
    for cq in (raw_cqs if isinstance(raw_cqs, list) else [])[:4]:
        if not isinstance(cq, dict):
            continue
        q_txt = str(cq.get("question") or "").strip()
        opts = [str(o).strip() for o in (cq.get("options") or []) if str(o).strip()][:5]
        if q_txt and len(opts) >= 2:
            clarifying_questions.append({"question": q_txt, "options": opts, "multi": bool(cq.get("multi"))})

    if not steps and not categories and not clarifying_questions:
        return None
    return {
        "steps": steps,
        "categories": categories,
        "search_queries": queries,
        "clarifying_questions": clarifying_questions,
    }


_QA_OUTPUT_HINTS = ("pdf", "image", "diagram", "picture", "draw", "chart", "illustration", "planner", "roadmap", "report", "video", "animation", "clip", "reel", "storyboard", "mp4", "gif")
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
    """True for hybrid tasks: find/research info with Gemini FIRST, then execute Mac actions."""
    if Config.AGENT_FAST_MODE or use_qa_model:
        return False
    t = (user_text or "").strip()
    return bool(_RESEARCH_INTENT_RE.search(t) and _COMPUTER_EXEC_RE.search(t))


def _gather_live_research(query: str) -> tuple[str, list[str]]:
    """Run live web/news search and Gemini Google Search grounding in parallel, then merge results."""
    import concurrent.futures
    from .tools import web

    q_txt = (query or "").strip()
    if not q_txt:
        return "", []

    recency = web._detect_recency(q_txt)
    recency_hint = (
        "focus on developments from the past 24 hours"
        if recency == "day"
        else "focus on developments from the past 7 days and latest updates"
        if recency == "week"
        else ""
    )

    web_ctx = ""
    grounded_ctx = ""
    urls: list[str] = []
    seen_urls: set[str] = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_web = pool.submit(web.live_search_bundle, q_txt, 6, recency)
        f_gem = pool.submit(llm.gemini_grounded_search, q_txt, recency_hint)
        try:
            web_ctx = (f_web.result(timeout=20) or "").strip()
        except Exception:
            web_ctx = ""
        try:
            g_res = f_gem.result(timeout=22)
            if isinstance(g_res, dict):
                grounded_ctx = str(g_res.get("text") or "").strip()
                for u_obj in g_res.get("urls") or []:
                    u = str((u_obj or {}).get("url") or "").strip()
                    if u.startswith(("http://", "https://")) and u not in seen_urls:
                        seen_urls.add(u)
                        urls.append(u)
        except Exception:
            pass

    for u_match in re.findall(r"https?://[^\s\"'<>]+", web_ctx):
        u_clean = u_match.rstrip(".,;:!?)")
        if u_clean not in seen_urls:
            seen_urls.add(u_clean)
            urls.append(u_clean)
        if len(urls) >= 8:
            break

    blocks: list[str] = []
    if web_ctx:
        blocks.append(f"[Live Web & News Search]\n{web_ctx[:3000]}")
    if grounded_ctx:
        blocks.append(f"[Gemini Live Google Search Grounding]\n{grounded_ctx[:3000]}")
    if not blocks:
        return "", urls
    return "[Merged Live Web + Gemini Grounded Context]\n" + "\n\n".join(blocks), urls[:8]


def _research_with_gemini(user_text: str) -> dict | None:
    """Gather live web + Gemini grounded results, then ask Gemini to synthesize URLs, notes & Mac steps."""
    import datetime as dt
    from .tools import ui_controller

    merged_ctx, live_urls = _gather_live_research(user_text)
    today = dt.datetime.now().strftime("%Y-%m-%d")
    sys_msg = (
        f"Today's date is {today}. You are Jarvis's thinking & research brain. The user wants up-to-date research AND macOS actions "
        "(which may switch across multiple browsers and desktop apps).\n"
        'Output ONLY valid JSON: {"summary": "2-3 concise sentences", "urls": ["https://..."], '
        '"steps": ["step 1", "step 2"], "target_queries": ["clean item or playlist name"], "notes": "key points"}\n'
        "Rules:\n"
        "1) Synthesize BOTH the live web/news search results and Gemini grounded findings provided below — include recent facts & dates.\n"
        "2) Break down ALL steps across browsers AND/OR desktop apps in order (e.g. if user wants to find a study playlist "
        "and play it on Spotify, put the exact playlist name in target_queries and put open Spotify -> search -> play in steps).\n"
        "3) Provide up to 5 accurate, reputable https:// URLs (prefer verified URLs from the live search context) only if websites/links are helpful or requested.\n"
        "4) Keep target_queries strictly clean plain-text names (never UI words)."
    )
    user_payload = (user_text or "").strip()
    if merged_ctx:
        user_payload += f"\n\n{merged_ctx}"
    try:
        reply = llm.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_payload}],
            tools=None,
            use_qa=True,
        )
    except Exception:
        return None
    parsed = llm._parse_json_dict(getattr(reply, "content", "") or "")
    if not isinstance(parsed, dict):
        return None

    summary = re.sub(r"\s+", " ", str(parsed.get("summary") or "")).strip()[:600]
    notes = re.sub(r"\s+", " ", str(parsed.get("notes") or "")).strip()[:1000]
    raw_urls = parsed.get("urls") if isinstance(parsed.get("urls"), list) else []
    urls: list[str] = []
    for u in list(raw_urls) + live_urls:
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
    limit = max(500, int(Config.TOOL_RESULT_CHARS or 4000))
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
            if idx < len(rest) - 1 and item.get("role") in ("tool", "assistant") and len(str(item.get("content") or "")) > 1200:
                item["content"] = str(item["content"])[:1200] + "\n...[truncated]"
            shrunk.append(item)
        rest = shrunk

    return [sys_msg] + rest


def _budget_chars() -> int:
    if Config.CONTEXT_CHARS and Config.CONTEXT_CHARS > 0:
        return Config.CONTEXT_CHARS
    if llm.will_use_ollama():
        return 10000
    if Config.LLM_PROVIDER in ("groq", "cerebras"):
        return 5000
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

    def reset(self):
        self.messages = []

    def _needs_confirm(self, name: str, args: dict | None = None) -> bool:
        if Config.CONFIRM_MODE == "never":
            return False
        if Config.CONFIRM_MODE == "always":
            return True
        return policy.is_destructive_delete(name, args)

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

            # 1-Layer Direct Vision + AX Brain (Freefall/Skydive-style) for universal desktop/UI tasks:
            # Handles Split View, hover-only buttons, dragging, Spotify, browser UI, and any Mac app
            # in ONE direct Vision+AX streaming loop without 4-layer tool-router overhead!
            _DIRECT_UI_RE = re.compile(
                r"\b(?:split\s+view|tile|side\s+by\s+side|hover|drag|click|double\s+click|"
                r"play\s+(?:the\s+)?(?:first|second|next|song|music|track)|"
                r"open\s+.+\s+and\s+(?:play|click|type|tile|split))\b",
                re.I,
            )
            _MULTI_TAB_RESEARCH_RE = re.compile(
                r"\b(?:research|intensive|multiple\s+tabs|all\s+(?:the\s+)?tabs|articles?|resources?|google|websites?|links?)\b",
                re.I,
            )
            if (
                Config.DIRECT_VISION_BRAIN
                and _DIRECT_UI_RE.search(user_text or "")
                and not _MULTI_TAB_RESEARCH_RE.search(user_text or "")
                and not _is_coding_task(user_text)
                and not _SHELL_TASK_RE.search(user_text or "")
            ):
                from . import direct_brain

                self.on_event("tool_call", {"name": "direct_brain", "args": {"goal": user_text}, "summary": user_text[:60]})
                direct_ans = direct_brain.run_direct(user_text, max_turns=6, cancel_event=self._cancel)
                policy.audit("direct_brain", {"goal": user_text}, direct_ans)
                self.on_event("tool_result", {"name": "direct_brain", "result": direct_ans})
                self.messages.append({"role": "assistant", "content": direct_ans})
                self.last_ran_tools = True
                self.last_cancelled = self._cancel.is_set() or direct_ans == "Stopped."
                self.last_failed = False
                memory.log("user", user_text, self.channel, session_id=self.session_id)
                memory.log("assistant", direct_ans, self.channel, session_id=self.session_id)
                return direct_ans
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
            plan: list[PlanStep] = []
            plan_queries: list[str] = []
            step_idx = 0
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
                    from .tools import web as web_tools
                    has_recency = bool(web_tools._detect_recency(user_text))
                    if (research["summary"] or research["urls"]) and not has_recency:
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
                    cqs = task_plan.get("clarifying_questions") or []
                    if cqs and "my preferences:" not in (user_text or "").lower() and "ask_mcq" in TOOLS:
                        mcq_res = run_tool("ask_mcq", {"title": "Quick Questions Before I Start", "questions": cqs})
                        if str(mcq_res or "").startswith("[[JARVIS_MCQ:"):
                            final = f"Pick your preferences below and click Submit so I can execute this accurately:\n{mcq_res}"
                            self.messages.append({"role": "assistant", "content": final})
                            policy.audit("ask_mcq", {"questions": cqs}, mcq_res)
                            memory.log("user", user_text, self.channel, session_id=self.session_id)
                            memory.log("assistant", final, self.channel, session_id=self.session_id)
                            return final
                    if task_plan["categories"]:
                        active_tools = _select_tool_specs(user_text, extra_categories=set(task_plan["categories"]))
                    if task_plan["steps"]:
                        plan = [PlanStep(text=s) for s in task_plan["steps"]]
                        plan_queries = task_plan.get("search_queries", []) or []
                        self.on_event(
                            "plan",
                            {"steps": task_plan["steps"], "current": 0, "search_queries": plan_queries},
                        )

            from .tools import web as web_tools
            if use_qa_model and not self._cancel.is_set() and (
                _is_pure_gemini_research(user_text) or bool(web_tools._detect_recency(user_text))
            ):
                live_merged, _ = _gather_live_research(user_text)
                if live_merged:
                    plan_note += (
                        "\n\n" + live_merged
                        + "\nSynthesize BOTH the live web/news results and Gemini grounded findings above into an accurate, up-to-date answer."
                    )

            is_coding = _is_coding_task(user_text)
            if not is_coding and (user_text or "").strip().lower().startswith("my preferences:"):
                prev_users = [str(m.get("content") or "") for m in self.messages[:-1] if m.get("role") == "user"]
                if prev_users and _is_coding_task(prev_users[-1]):
                    is_coding = True
            if is_coding:
                # Ensure all file/coding/terminal tools are available even after an MCQ turn
                active_tools = _select_tool_specs(
                    user_text + " vscode code run_shell read_file list_folder search_files",
                    extra_categories={"files", "system"},
                )
                plan_note += (
                    "\n\n[Coding Workflow — Execute ALL 5 Stages Without Stopping]\n"
                    "1) Find the project fast via `search_files` or `list_folder` (NEVER slow `find ~`), then call `open_project_in_vscode(project_dir)` so VS Code opens on screen.\n"
                    "2) Read existing relevant source files (`read_file`) to check real types, properties, and root/parent views before editing.\n"
                    "3) Write/update EVERY required file via `write_code_in_vscode(path, content, workspace)` so the user sees the code written live in VS Code, and wire any new view/component into the existing root/parent UI so it is actually visible.\n"
                    "4) Build & test visibly using `run_in_visible_terminal(command, project_dir)` (never silently guess if it compiles). If the build fails, read the compiler error, fix the file in VS Code, and rebuild until Exit code: 0.\n"
                    "5) If building/reinstalling an app, install & launch it visibly via `run_in_visible_terminal` (e.g. `open ...`) and verify with `list_running_apps` before replying."
                )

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
            use_cloud_for_coding = bool(is_coding and llm.cloud_ready())
            use_compact = False if use_cloud_for_coding else (Config.LLM_PROVIDER in ("groq", "ollama", "mlx") or llm.will_use_ollama())
            step_budget = max(Config.MAX_AGENT_STEPS, 30) if is_coding else Config.MAX_AGENT_STEPS
            msg_budget = 16000 if use_cloud_for_coding else _budget_chars()
            for _ in range(step_budget):
                if self._cancel.is_set():
                    final = "Stopped."
                    break
                steps_taken += 1
                live_plan = _render_plan(plan, step_idx, plan_queries)
                msgs = _compact_messages_for_budget(
                    [{"role": "system", "content": system_prompt(self.channel, compact=use_compact, user_query=user_text) + plan_note + live_plan}] + self.messages,
                    max_chars=msg_budget,
                )
                reply = llm.chat(
                    msgs,
                    active_tools,
                    model=None if use_cloud_for_coding else preferred_model,
                    prefer_cloud=use_cloud_for_coding,
                    use_qa=use_qa_model,
                )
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
                    entry["tool_calls"] = _calls_payload(calls)
                self.messages.append(entry)
                if not calls:
                    already_delivered = any(t in ("create_pdf", "generate_video") for t in executed_tool_names) and not last_tool_failed
                    has_pending_plan = bool(plan and step_idx < len(plan))
                    promises_more = _promises_more_work(reply.content)
                    if (
                        active_tools
                        and nudges < 5
                        and not already_delivered
                        and (
                            (
                                tools_executed == 0
                                and (_looks_like_action_request(user_text) or _claims_unexecuted_action(reply.content))
                            )
                            or promises_more
                            or has_pending_plan
                            or (tools_executed > 0 and _asks_permission(reply.content) and nudges == 0)
                        )
                    ):
                        nudges += 1
                        planned = [] if self._cancel.is_set() else _plan_calls_via_json(self.messages, active_tools, prefer_cloud=False)
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        if planned:
                            calls = planned
                            entry["content"] = ""
                            entry["tool_calls"] = _calls_payload(calls)
                        else:
                            nudge_msg = (
                                "Do NOT stop to narrate intermediate progress or say you are ready. "
                                "Immediately call the next tool(s) to finish the remaining work now."
                                if (promises_more or has_pending_plan)
                                else (
                                    "You did not call any tool yet. Never claim you performed an action in text without calling a tool. "
                                    "Actually execute the task now using your tools (e.g. ui_automate, open_app, open_in_browser, "
                                    "run_ui_actions), try alternative approaches if one fails, and verify the result."
                                )
                            )
                            self.messages.append({"role": "user", "content": nudge_msg})
                            continue
                    elif last_tool_failed and active_tools and recovery_nudges < 2:
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        recovery_nudges += 1
                        last_tool_failed = False
                        # On repeated failure, re-plan the remaining steps with the failure in mind.
                        if plan and recovery_nudges <= 1:
                            replanned = _plan_task_with_ai(
                                f"{user_text}\n\n[Failed step] {plan[step_idx].text if step_idx < len(plan) else ''}\n"
                                f"[Failure] {last_failure_text[:300]}"
                            )
                            if replanned and replanned.get("steps"):
                                plan = [PlanStep(text=s) for s in replanned["steps"]]
                                plan_queries = replanned.get("search_queries", []) or []
                                step_idx = 0
                                self.on_event(
                                    "plan",
                                    {"steps": [s.text for s in plan], "current": 0, "search_queries": plan_queries},
                                )
                        planned = [] if self._cancel.is_set() else _plan_calls_via_json(self.messages, active_tools, failure_context=last_failure_text, prefer_cloud=False)
                        if self._cancel.is_set():
                            final = "Stopped."
                            break
                        if planned:
                            calls = planned
                            entry["content"] = ""
                            entry["tool_calls"] = _calls_payload(calls)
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
                            entry["tool_calls"] = _calls_payload(calls)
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
                turn_tool_runs = 0
                turn_any_failed = False
                for c in calls:
                    if self._cancel.is_set():
                        cancelled = True
                        break
                    name = c.function.name
                    try:
                        args = json.loads(c.function.arguments or "{}") or {}
                    except json.JSONDecodeError:
                        # Don't silently run a tool with empty args — tell the model its JSON was malformed.
                        self.messages.append({
                            "role": "tool", "tool_call_id": c.id,
                            "content": f"ERROR: invalid JSON arguments for {name}: {c.function.arguments!r}. "
                                       "Re-issue the call with valid JSON arguments.",
                        })
                        last_tool_failed = True
                        last_failure_text = "invalid JSON arguments"
                        continue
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
                    elif self._needs_confirm(name, args) and not self.confirm(name, args):
                        result = "User DENIED this action. Do not retry it; ask what they want instead."
                    else:
                        if name == "ui_automate":
                            goal_val = str(args.get("goal") or "").strip()
                            if not goal_val or "_" in goal_val or len(goal_val.split()) < 3:
                                args["goal"] = user_text
                        result = run_tool(name, args)
                        tools_executed += 1
                        turn_tool_runs += 1
                        executed_tool_names.append(name)
                        if name in _UI_ACTION_TOOLS:
                            did_ui_action = True
                        if name == "ui_automate" and str(result or "").startswith("Completed in "):
                            verified_ui = True
                        if name in _VERIFY_TOOLS:
                            verified_ui = True
                        last_tool_failed = _tool_result_failed(result)
                        if last_tool_failed:
                            turn_any_failed = True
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
                # Advance the plan only when this turn actually ran a tool and none failed.
                if plan and step_idx < len(plan) and turn_tool_runs > 0 and not turn_any_failed:
                    plan[step_idx].done = True
                    step_idx += 1
                    self.on_event(
                        "plan",
                        {
                            "steps": [s.text for s in plan],
                            "current": min(step_idx, len(plan)),
                            "search_queries": plan_queries,
                        },
                    )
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
            # Keep the messages gathered so far (incl. tool history) so a retry
            # doesn't have to re-discover everything from scratch.
            if not any(m.get("role") == "user" and m.get("content") == user_text for m in self.messages):
                self.messages.append({"role": "user", "content": user_text})
            raise
        if self._cancel.is_set() or final == "Stopped.":
            # Preserve partial progress instead of rolling back to pre-run state.
            self.messages.append({"role": "user", "content": "[Stopped by user]"})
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
