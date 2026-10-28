"""Helpers for talking to macOS (AppleScript, shell)."""
from __future__ import annotations

import subprocess


def osascript(script: str, timeout: int = 60) -> str:
    """Run AppleScript and return stdout (raises on error)."""
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "AppleScript failed")
    return r.stdout.strip()


def jxa(script: str, timeout: int = 60) -> str:
    """Run JavaScript-for-Automation."""
    r = subprocess.run(["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "JXA failed")
    return r.stdout.strip()


def sh(cmd: str | list[str], timeout: int = 120) -> str:
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
    return f"(exit {r.returncode})\n{out.strip()}" if r.returncode else out.strip() or "(no output)"


def q(s: str) -> str:
    """Escape a Python string for embedding inside an AppleScript string literal."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def applescript_date(var: str, dt) -> str:
    """AppleScript snippet that builds a date object locale-independently."""
    return (
        f"set {var} to current date\n"
        f"set day of {var} to 1\n"
        f"set year of {var} to {dt.year}\n"
        f"set month of {var} to {dt.month}\n"
        f"set day of {var} to {dt.day}\n"
        f"set hours of {var} to {dt.hour}\n"
        f"set minutes of {var} to {dt.minute}\n"
        f"set seconds of {var} to 0\n"
    )


def notify(title: str, message: str) -> None:
    try:
        osascript(f"display notification {q(message)} with title {q(title)} sound name \"Glass\"")
    except Exception:
        pass
