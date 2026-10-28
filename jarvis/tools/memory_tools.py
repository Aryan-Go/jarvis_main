"""Tools that let the assistant manage its own long-term memory."""
from __future__ import annotations

from .. import memory
from .registry import tool


@tool("Save a fact about the user to long-term memory (preferences, people, birthdays, projects, routines...). "
      "Use proactively whenever the user shares something worth remembering.",
      {"key": "Short label, e.g. 'mom phone', 'favourite music', 'project deadline'", "value": "The fact"},
      category="memory")
def remember_fact(key: str, value: str) -> str:
    memory.remember(key, value)
    return f"Remembered: {key} = {value}"


@tool("Search long-term memory facts and past conversations.", {"query": "What to look for"}, category="memory")
def recall(query: str) -> str:
    facts = memory.search(query)
    hist = memory.search_history(query, 8)
    out = ["Facts:"] + [f"- {k}: {v} ({u})" for k, v, u in facts]
    out += ["Past conversation mentions:"] + [f"- [{ts}] {r}: {c[:200]}" for ts, r, c in hist]
    return "\n".join(out)


@tool("Delete facts from long-term memory.", {"key": "Label (partial match) to forget"}, category="memory")
def forget_fact(key: str) -> str:
    return f"Forgot {memory.forget(key)} fact(s)."
