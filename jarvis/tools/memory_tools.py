"""Tools that let the assistant manage its own long-term memory."""
from __future__ import annotations

from .. import learning, memory
from ..config import recommend_models_for_hardware
from .registry import tool


@tool("Save a fact about the user to long-term memory (preferences, people, birthdays, projects, routines...). "
      "Use proactively whenever the user shares something worth remembering.",
      {"key": "Short label, e.g. 'mom phone', 'favourite music', 'project deadline'", "value": "The fact"},
      category="memory")
def remember_fact(key: str, value: str) -> str:
    memory.remember(key, value)
    return f"Remembered: {key} = {value}"


@tool("Search long-term memory facts, learned workflows, and past conversations.", {"query": "What to look for"}, category="memory")
def recall(query: str) -> str:
    facts = memory.search(query)
    fts_facts = memory.retrieve_relevant_facts(query, limit=8, core_recent=0)
    episodes = memory.retrieve_similar_episodes(query, limit=3)
    hist = memory.search_history(query, 8)
    seen_keys = {k for k, _, _ in facts}
    out = ["Facts:"] + [f"- {k}: {v} ({u})" for k, v, u in facts]
    for k, v in fts_facts:
        if k not in seen_keys:
            seen_keys.add(k)
            out.append(f"- {k}: {v}")
    if episodes:
        out += ["Learned past runs:"] + [
            f"- \"{e['query']}\" -> [{e['tools_used']}] ({e['latency_ms']}ms): {e['outcome']}"
            for e in episodes
        ]
    out += ["Past conversation mentions:"] + [f"- [{ts}] {r}: {c[:200]}" for ts, r, c in hist]
    return "\n".join(out)


@tool("Show what Jarvis has learned from execution traces (model success/latency routing) and recommended models for this Mac's hardware.",
      {},
      category="memory")
def learning_stats() -> str:
    hw = recommend_models_for_hardware()
    rec_lines = [
        f"- {m['provider']}/{m['id']} ({m['role']}, >= {m['min_ram_gb']}GB): {m['notes']}"
        for m in hw["recommended"]
    ]
    return learning.learning_summary() + f"\n\nHardware-Compatible Models ({hw['ram_gb']} GB RAM detected):\n" + "\n".join(rec_lines)


@tool("Delete facts from long-term memory.", {"key": "Label (partial match) to forget"}, category="memory")
def forget_fact(key: str) -> str:
    return f"Forgot {memory.forget(key)} fact(s)."
