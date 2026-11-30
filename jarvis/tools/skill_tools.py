"""Tools that let the assistant create and reuse its own skills (self-improving workflows)."""
from __future__ import annotations

from .. import skills
from .registry import tool


@tool("Save a reusable skill: a named playbook for a repeatable workflow (e.g. 'morning-brief', 'send-standup'). "
      "Use after completing a multi-step task the user is likely to ask for again, or when the user says 'remember how to do this'.",
      {"name": "Short skill name", "description": "One-line summary of when to use it", "steps": "Numbered steps incl. which tools to call"},
      category="skills")
def save_skill(name: str, description: str, steps: str) -> str:
    return f"Saved skill {skills.save(name, description, steps)}"


@tool("List all saved skills.", category="skills")
def list_skills() -> str:
    items = skills.index()
    return "\n".join(f"- {n}: {d}" for n, d in items) or "No skills saved yet."


@tool("Load a saved skill's steps so you can follow them.", {"name": "Skill name"}, category="skills")
def use_skill(name: str) -> str:
    return skills.load(name) or f"No skill named '{name}'."


@tool("Delete a saved skill.", {"name": "Skill name"}, category="skills")
def delete_skill(name: str) -> str:
    return "Deleted." if skills.delete(name) else "Not found."
