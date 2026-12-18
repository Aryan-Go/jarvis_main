"""Security guardrails (destructive command blocking, domain allowlist) + local audit log."""
from __future__ import annotations

import json
import re
import time
from urllib.parse import urlparse

from .config import ROOT_DIR

POLICY_FILE = ROOT_DIR / "data" / "policy.json"
AUDIT_FILE = ROOT_DIR / "data" / "audit.log"

DEFAULT_POLICY = {
    "allowed_domains": ["*"],
    "blocked_shell_patterns": [
        r"\brm\s+-[a-z]*r[a-z]*f?\s+(/|~|\$HOME)(\s|$)",
        r"\bmkfs\b", r"\bdd\s+if=", r":\(\)\s*\{", r"\bdiskutil\s+erase",
        r"curl[^|]*\|\s*(sudo\s+)?(ba|z)?sh", r"\bsudo\s+rm\b", r"chmod\s+-R\s+777\s+/",
    ],
}


_DELETE_SHELL_RE = re.compile(
    r"(?:\b(?:rm|rmdir|unlink|srm|shred)\b"
    r"|\bgit\s+(?:clean|reset\s+--hard)\b"
    r"|\b(?:brew|pip3?|npm|yarn|pnpm)\s+uninstall\b"
    r"|\bdelete\b.*(?:file|folder|dir|app|/Applications|~/|/Users/)"
    r"|\bmove\b.*\bto\s+trash\b)",
    re.I,
)

_DELETE_PYTHON_RE = re.compile(
    r"(?:\b(?:os\.remove|os\.unlink|os\.rmdir|shutil\.rmtree|send2trash)\b|\.unlink\s*\()",
)


def is_destructive_delete(name: str, args: dict | None = None) -> bool:
    """Return True only when a tool call deletes/removes files, folders, or apps from the Mac."""
    tool_low = str(name or "").strip().lower()
    if tool_low == "trash_file" or any(w in tool_low for w in ("delete", "remove", "trash")):
        return True
    a = args or {}
    if tool_low in ("run_shell", "run_in_visible_terminal", "run_applescript"):
        txt = f"{a.get('command', '')} {a.get('script', '')}".strip()
        return bool(_DELETE_SHELL_RE.search(txt))
    if tool_low == "run_python":
        code = str(a.get("code") or "")
        return bool(_DELETE_PYTHON_RE.search(code))
    return False


_SENSITIVE_SEND_RE = re.compile(
    r"\b(?:send|post|publish|tweet|submit\s+order|send\s+message|send\s+email)\b",
    re.I,
)
_SENSITIVE_DELETE_RE = re.compile(
    r"\b(?:delete|remove|empty\s+trash|erase|permanently\s+delete|move\s+to\s+trash)\b",
    re.I,
)
_SENSITIVE_FINANCIAL_RE = re.compile(
    r"\b(?:buy\s+now|purchase|pay\s+now|checkout|place\s+order|confirm\s+payment|transfer\s+money|wire\s+transfer)\b",
    re.I,
)


def is_sensitive_ui_action(op: str, element_label: str = "", text: str = "") -> str | None:
    """Hardcoded safety gate for high-risk UI clicks/submissions (Freefall/Skydive-style).

    Returns a short reason string if the UI action is sensitive, or None if safe.
    """
    op_low = (op or "").strip().lower()
    if op_low not in ("click", "dblclick", "click_xy", "click_text", "press", "type_enter"):
        return None
    label = (element_label or "").strip()
    if not label:
        return None
    if _SENSITIVE_FINANCIAL_RE.search(label):
        return f"Blocked financial/purchase UI action on '{label[:50]}'"
    if _SENSITIVE_DELETE_RE.search(label):
        return f"Blocked destructive delete UI action on '{label[:50]}'"
    if _SENSITIVE_SEND_RE.search(label):
        return f"Blocked outbound send/post UI action on '{label[:50]}'"
    return None


def _policy() -> dict:
    try:
        return {**DEFAULT_POLICY, **json.loads(POLICY_FILE.read_text())}
    except Exception:
        POLICY_FILE.parent.mkdir(parents=True, exist_ok=True)
        POLICY_FILE.write_text(json.dumps(DEFAULT_POLICY, indent=2))
        return DEFAULT_POLICY


def check(name: str, args: dict) -> str | None:
    """Return a denial reason, or None if allowed."""
    p = _policy()
    cmd = str(args.get("command", "")) + " " + str(args.get("script", ""))
    if name in ("run_shell", "run_applescript"):
        for pat in p["blocked_shell_patterns"]:
            if re.search(pat, cmd, re.I):
                return f"Blocked by security policy (pattern {pat})."
    url = args.get("url")
    if url and "*" not in p["allowed_domains"]:
        host = urlparse(str(url)).hostname or ""
        if not any(host == d or host.endswith("." + d) for d in p["allowed_domains"]):
            return f"Blocked by security policy: domain '{host}' is not in allowed_domains."
    return None


def audit(name: str, args: dict, outcome: str) -> None:
    try:
        AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_FILE.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} {json.dumps(args, default=str)[:300]} -> {outcome[:120]!r}\n")
    except Exception:
        pass
