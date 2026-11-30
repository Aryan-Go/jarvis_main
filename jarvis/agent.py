"""The agent loop: LLM <-> tools, with confirmation for dangerous actions and persistent memory."""
from __future__ import annotations

import ast
import json
import re
import sys
import threading
from types import SimpleNamespace
from typing import Callable
import uuid

from . import llm, memory, policy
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
    "remember_fact", "recall", "run_shell", "run_applescript", "show_notification", "check_local_capability",
    "ui_automate", "inspect_screen", "run_ui_actions", "verify_screen_state",
}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "mail", "inbox", "unread", "gmail", "outlook", "reply", "subject"),
    "messaging": ("whatsapp", "imessage", "message", "text", "chat", "contact", "phone", "send to", "dm"),
    "files": ("file", "folder", "directory", "desktop", "download", "document", "pdf", "docx", "read", "write", "copy", "move", "delete", "trash", "search file"),
    "computer": ("screen", "screenshot", "click", "type", "press", "key", "shortcut", "scroll", "mouse", "drag", "menu", "look", "see", "window", "button", "ocr", "permission"),
    "productivity": ("reminder", "calendar", "event", "schedule", "meeting", "note", "notes", "timer", "alarm", "briefing", "todo"),
    "media": ("music", "song", "track", "spotify", "play", "pause", "next", "previous", "resume", "album", "playlist", "artist", "youtube"),
    "web": ("weather", "news", "headline", "google", "web", "website", "url", "http", "link", "article", "youtube", "browser", "brave", "chrome", "safari"),
    "system": ("app", "close", "quit", "battery", "cpu", "ram", "disk", "wifi", "wi-fi", "bluetooth", "dark mode", "brightness", "volume", "mute", "clipboard", "paste", "lock", "sleep", "restart", "shutdown", "trash", "installed", "running", "shell", "terminal", "command", "script"),
    "memory": ("remember", "forget", "recall", "know about me", "my name", "my favorite", "preference", "fact"),
    "skills": ("skill", "playbook", "workflow", "routine", "repeat"),
}


_MINIMAL_OLLAMA_TOOLS = {
    "open_app", "ui_automate", "open_in_browser", "web_search", "remember_fact",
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
    "open_app", "open_in_browser", "app_search", "ui_automate",
    "run_ui_actions", "click_text", "type_text", "press_keys", "mouse_click",
}

_VERIFY_TOOLS = {
    "verify_screen_state", "inspect_screen", "read_screen_text", "look_at_screen",
}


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


def _select_tool_specs(user_text: str) -> list[dict]:
    """Select an optimal tool subset: none for pure Q&A, compact for Ollama, full for cloud."""
    low = (user_text or "").strip().lower()
    matched_cats = [
        cat for cat, kws in _CATEGORY_KEYWORDS.items()
        if any(re.search(r"\b" + re.escape(kw), low) for kw in kws)
    ]
    if (
        not matched_cats
        and any(low.startswith(p) for p in _SIMPLE_QA_PREFIXES)
        and not any(h in low for h in _ACTION_HINTS)
    ):
        return []

    if not llm.will_use_ollama():
        return [t.openai_spec() for t in TOOLS.values()]

    chosen: set[str] = set(_MINIMAL_OLLAMA_TOOLS)
    for cat in matched_cats:
        for name, t in TOOLS.items():
            if t.category == cat:
                chosen.add(name)
    if not re.search(r"\b(shell|terminal|bash|zsh|script|applescript|command line|brew|pip|python|git)\b", low):
        chosen.discard("run_shell")
        chosen.discard("run_applescript")
    return [TOOLS[n].openai_spec() for n in sorted(chosen) if n in TOOLS]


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


class Agent:
    def __init__(self, channel: str = "cli", confirm: ConfirmFn | None = None, on_event: EventFn | None = None,
                 history_turns: int = 20):
        self.channel = channel
        self.confirm = confirm or (lambda name, args: True)
        self.on_event = on_event or (lambda kind, data: None)
        self.history_turns = history_turns
        # Seed with the last few turns from previous sessions for continuity
        self.messages: list[dict] = memory.recent_history(6)
        self.tool_specs = [t.openai_spec() for t in TOOLS.values()]
        self._cancel = threading.Event()
        self.last_ran_tools: bool = False
        self.last_failed: bool = False

    def cancel(self) -> None:
        self._cancel.set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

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
        self._cancel.clear()
        self.last_ran_tools = False
        self.last_failed = False
        llm.reset_usage()
        memory.log("user", user_text, self.channel)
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
            memory.log("assistant", fast, self.channel)
            return fast
        active_tools = _select_tool_specs(user_text)
        seen_calls: dict[tuple[str, str], int] = {}
        tools_executed = 0
        executed_tool_names: list[str] = []
        did_ui_action = False
        verified_ui = False
        nudges = 0
        last_tool_failed = False
        last_failure_text = ""
        recovery_nudges = 0
        final = ""
        for _ in range(Config.MAX_AGENT_STEPS):
            if self._cancel.is_set():
                final = "Stopped."
                break
            msgs = [{"role": "system", "content": system_prompt(self.channel)}] + self.messages
            reply = llm.chat(msgs, active_tools)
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
                if (
                    active_tools
                    and nudges < 3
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
                    recovery_nudges += 1
                    last_tool_failed = False
                    planned = _plan_calls_via_json(self.messages, active_tools, failure_context=last_failure_text, prefer_cloud=True)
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
                    executed_tool_names
                    and set(executed_tool_names) <= {"open_app", "check_local_capability"}
                    and _is_multi_step_command(user_text)
                    and active_tools
                    and nudges < 2
                ):
                    nudges += 1
                    planned = _plan_calls_via_json(
                        self.messages,
                        active_tools,
                        failure_context=(
                            "You only opened or checked the app so far, but the user asked for additional steps "
                            "(e.g. search, play, type, click, send). Call ui_automate(goal=<remaining goal>, "
                            "target_app_or_url='') now to inspect the open app and finish the task."
                        ),
                        prefer_cloud=True,
                    )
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
                                "You only opened/checked the app so far, but did not finish the remaining steps of the command. "
                                "Do NOT stop at opening the app — execute the remaining steps now (e.g. ui_automate, app_search, "
                                "run_ui_actions, type_text, click_text) and verify completion."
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
                policy.audit(name, args, result)
                self.on_event("tool_result", {"name": name, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
            if cancelled or self._cancel.is_set():
                final = "Stopped."
                break
            if force_final:
                if did_ui_action and not verified_ui and "verify_screen_state" in TOOLS:
                    verified_ui = True
                    self.on_event("tool_call", {"name": "verify_screen_state", "args": {}, "summary": ""})
                    v_res = run_tool("verify_screen_state", {})
                    policy.audit("verify_screen_state", {}, v_res)
                    self.on_event("tool_result", {"name": "verify_screen_state", "result": v_res})
                msgs = [{"role": "system", "content": system_prompt(self.channel)}] + self.messages
                final = llm.chat(msgs, tools=None).content or ""
                self.messages.append({"role": "assistant", "content": final})
                break
        else:
            final = "I've hit my step limit for this task. Tell me if you'd like me to continue."
        self.last_ran_tools = tools_executed > 0
        self.last_failed = last_tool_failed
        usage = llm.get_usage()
        print(
            f"[llm-usage] local={usage['local']} local_vision={usage['local_vision']} "
            f"cloud={usage['cloud']} cloud_failed={usage['cloud_failed']}",
            file=sys.stderr,
        )
        policy.audit("llm_usage", usage, user_text[:120])
        memory.log("assistant", final, self.channel)
        return final
