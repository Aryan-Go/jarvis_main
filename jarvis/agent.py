"""The agent loop: LLM <-> tools, with confirmation for dangerous actions and persistent memory."""
from __future__ import annotations

import ast
import json
import re
from types import SimpleNamespace
from typing import Callable
import uuid

from . import llm, memory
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
        memory.log("user", user_text, self.channel)
        self.messages.append({"role": "user", "content": user_text})
        self._trim()
        final = ""
        for _ in range(Config.MAX_AGENT_STEPS):
            msgs = [{"role": "system", "content": system_prompt(self.channel)}] + self.messages
            reply = llm.chat(msgs, self.tool_specs)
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
                final = reply.content or ""
                break
            if reply.content:
                self.on_event("thinking", {"text": reply.content})
            for c in calls:
                name = c.function.name
                try:
                    args = json.loads(c.function.arguments or "{}") or {}
                except json.JSONDecodeError:
                    args = {}
                self.on_event("tool_call", {"name": name, "args": args, "summary": _summarize_args(args)})
                if self._needs_confirm(name) and not self.confirm(name, args):
                    result = "User DENIED this action. Do not retry it; ask what they want instead."
                else:
                    result = run_tool(name, args)
                self.on_event("tool_result", {"name": name, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        else:
            final = "I've hit my step limit for this task. Tell me if you'd like me to continue."
        memory.log("assistant", final, self.channel)
        return final
