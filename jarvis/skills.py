"""Reusable skills (Hermes-style): named, step-by-step playbooks the agent writes and re-uses.

Stored as plain markdown in data/skills/<name>.md, so they stay on your Mac and are human-editable.
"""
from __future__ import annotations

import re

from .config import ROOT_DIR

SKILLS_DIR = ROOT_DIR / "data" / "skills"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-") or "skill"


def save(name: str, description: str, steps: str) -> str:
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    path = SKILLS_DIR / f"{_slug(name)}.md"
    path.write_text(f"# {name}\n> {description}\n\n{steps}\n")
    return path.name


def index() -> list[tuple[str, str]]:
    out = []
    if SKILLS_DIR.exists():
        for p in sorted(SKILLS_DIR.glob("*.md")):
            lines = p.read_text().splitlines()
            desc = lines[1].lstrip("> ").strip() if len(lines) > 1 else ""
            out.append((p.stem, desc))
    return out


def load(name: str) -> str | None:
    p = SKILLS_DIR / f"{_slug(name)}.md"
    return p.read_text() if p.exists() else None


def delete(name: str) -> bool:
    p = SKILLS_DIR / f"{_slug(name)}.md"
    if p.exists():
        p.unlink()
        return True
    return False
