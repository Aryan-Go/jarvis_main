"""Importing this package registers every tool."""
from . import (  # noqa: F401
    browser_dom,
    coding,
    computer,
    email_tools,
    files,
    media,
    memory_tools,
    messaging,
    productivity,
    skill_tools,
    system,
    ui_controller,
    web,
)
from .registry import TOOLS, run_tool  # noqa: F401
