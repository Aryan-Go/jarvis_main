"""Helpers for talking to macOS (AppleScript, shell)."""
from __future__ import annotations

import os
import subprocess

# Persisted working directory for run_shell-style calls. Each command still runs
# in a fresh subprocess, but the final `pwd -P` is captured and reused as the next
# call's cwd (matches the common shell-tool contract: cwd persists, shell state does not).
_ORIGINAL_CWD = os.getcwd()
_cwd = _ORIGINAL_CWD
_CWD_SENTINEL = "__JARVIS_CWD_7f3a9c__"


def get_cwd() -> str:
    return _cwd


def set_cwd(path: str) -> str:
    """Set the persisted shell cwd (expands ~, resolves symlinks). Returns the resolved cwd."""
    global _cwd
    try:
        resolved = os.path.realpath(os.path.expanduser(str(path).strip()))
    except Exception:
        return _cwd
    if os.path.isdir(resolved):
        _cwd = resolved
    return _cwd


def shell(cmd: str, timeout: int = 120) -> str:
    """Run a zsh command in the persisted cwd; capture the resulting cwd for the next call."""
    global _cwd
    base = _cwd if os.path.isdir(_cwd) else _ORIGINAL_CWD
    wrapped = (
        f'{cmd}\n'
        f'__jarvis_ec=$?; printf "\\n%s%s\\n" "{_CWD_SENTINEL}" "$(pwd -P)"; exit $__jarvis_ec'
    )
    try:
        r = subprocess.run(
            ["/bin/zsh", "-c", wrapped],
            capture_output=True, text=True, timeout=timeout, cwd=base,
        )
    except subprocess.TimeoutExpired:
        return f"(exit 124)\n[timed out after {timeout}s]\n[cwd: {base}]"
    except Exception as e:  # noqa: BLE001 - surface to the model
        return f"(exit 1)\n[shell error: {e}]\n[cwd: {base}]"

    stdout = r.stdout or ""
    new_cwd = base
    marker = "\n" + _CWD_SENTINEL
    if marker in stdout:
        body, tail = stdout.rsplit(marker, 1)
        candidate = tail.strip()
        if candidate and os.path.isdir(candidate):
            _cwd = candidate
            new_cwd = candidate
        stdout = body

    out = stdout
    if r.stderr.strip():
        out += ("\n[stderr]\n" + r.stderr)
    out = out.strip()
    header = f"[cwd: {new_cwd}]"
    if r.returncode:
        return f"(exit {r.returncode}) {header}\n{out}" if out else f"(exit {r.returncode}) {header}"
    return f"{out}\n{header}" if out else header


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
