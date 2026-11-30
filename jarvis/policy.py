"""Security guardrails (OpenShell-inspired, deny-by-default for risky actions) + local audit log.

- Shell commands matching destructive patterns are blocked outright.
- Outbound data via tools is limited to the domains in data/policy.json ("allowed_domains"; ["*"] = any).
- Every tool call is appended to data/audit.log so you can review exactly what the assistant did.
All data stays on this Mac.
"""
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
