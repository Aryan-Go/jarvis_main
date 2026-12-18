"""Visible coding workflows: live code writing in VS Code and Command Code (`cmd`) sessions in Ghostty."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .mac import get_cwd, osascript, q
from .registry import tool

CODE_EXTENSIONS: set[str] = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".scss",
    ".c", ".cpp", ".cc", ".h", ".hpp", ".java", ".go", ".rs", ".swift",
    ".kt", ".rb", ".php", ".sh", ".zsh", ".bash", ".sql", ".json",
    ".yaml", ".yml", ".toml", ".tex", ".typ", ".r", ".m", ".vue", ".svelte",
}


def _p(path: str) -> Path:
    return Path(os.path.expandvars(path)).expanduser()


def _find_code_cli() -> str | None:
    """Locate the VS Code `code` CLI binary even when launched from Jarvis.app."""
    for cand in (
        shutil.which("code"),
        "/usr/local/bin/code",
        "/opt/homebrew/bin/code",
        "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def is_code_file(path: Path | str) -> bool:
    return Path(path).suffix.lower() in CODE_EXTENSIONS


def open_in_vscode(
    path: Path | str,
    workspace: str = "",
    line: int | None = None,
    activate: bool = True,
) -> bool:
    """Open a file (and optional workspace folder) in VS Code and shift screen focus to it."""
    p = _p(str(path))
    code_bin = _find_code_cli()
    opened = False
    try:
        if code_bin:
            if workspace and str(workspace).strip():
                ws_path = str(_p(workspace))
                if os.path.isdir(ws_path):
                    subprocess.run([code_bin, "-r", ws_path], capture_output=True, timeout=5)
            target = f"{p}:{int(line)}" if line and line > 0 else str(p)
            cmd = [code_bin, "-r", "--goto", target] if line else [code_bin, "-r", str(p)]
            res = subprocess.run(cmd, capture_output=True, timeout=5)
            opened = res.returncode == 0
        if not opened:
            res = subprocess.run(["open", "-a", "Visual Studio Code", str(p)], capture_output=True, timeout=5)
            opened = res.returncode == 0
    except Exception:
        pass

    if activate:
        try:
            osascript('tell application "Visual Studio Code" to activate')
        except Exception:
            try:
                subprocess.run(["open", "-a", "Visual Studio Code"], capture_output=True, timeout=4)
            except Exception:
                pass
    return opened


def _paste_raw(text: str) -> None:
    """Paste exact text via clipboard + Cmd+V without mutating shell commands or prompts."""
    import pyautogui

    old = ""
    try:
        old = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        pass
    subprocess.run(["pbcopy"], input=text, text=True, timeout=2)
    time.sleep(0.06)
    pyautogui.hotkey("command", "v")
    time.sleep(0.2)
    try:
        subprocess.run(["pbcopy"], input=old, text=True, timeout=2)
    except Exception:
        pass


def _is_app_running(name: str) -> bool:
    try:
        res = subprocess.run(["pgrep", "-ix", name], capture_output=True, timeout=2)
        return res.returncode == 0
    except Exception:
        return False


@tool(
    "Write or update code visibly inside Visual Studio Code: switches the screen to VS Code, opens the file/workspace, "
    "streams the code chunks visibly onto disk so the user can watch and suggest changes live, and keeps VS Code focused for review.",
    {
        "path": "Target code file path (e.g. ~/Desktop/project/app.py)",
        "content": "Full source code (or content to append)",
        "workspace": "Optional project/workspace folder to open in VS Code alongside the file",
        "append": "true = append to end of file instead of overwriting (default false)",
        "stream_visible": "true = write progressively in visible chunks so changes stream live in VS Code (default true)",
    },
    dangerous=True,
    category="files",
)
def write_code_in_vscode(
    path: str,
    content: str,
    workspace: str = "",
    append: bool = False,
    stream_visible: bool = True,
) -> str:
    p = _p(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ws = workspace.strip() or (str(p.parent) if p.parent.is_dir() else "")

    if not p.exists():
        p.write_text("", encoding="utf-8")

    # Shift screen focus to VS Code with the file open BEFORE writing so the user sees it live
    open_in_vscode(p, workspace=ws, line=1, activate=True)
    time.sleep(0.65)

    text = str(content or "")
    lines = text.splitlines(keepends=True)
    if stream_visible and len(lines) > 10:
        n_chunks = min(14, max(3, len(lines) // 8))
        chunk_size = max(1, (len(lines) + n_chunks - 1) // n_chunks)
        delay = min(0.16, 2.2 / max(1, n_chunks))
        mode = "a" if append else "w"
        with open(p, mode, encoding="utf-8") as f:
            for i in range(0, len(lines), chunk_size):
                f.write("".join(lines[i : i + chunk_size]))
                f.flush()
                time.sleep(delay)
    else:
        with open(p, "a" if append else "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()

    total_lines = max(1, len(p.read_text(encoding="utf-8", errors="replace").splitlines()))
    open_in_vscode(p, workspace=ws, line=total_lines, activate=True)
    return (
        f"Wrote {len(text)} chars ({total_lines} lines) to {p} and opened it in Visual Studio Code "
        "on screen so you can review and suggest changes."
    )


@tool(
    "Open Ghostty terminal in the project directory, start a Command Code (`cmd`) session, and send the coding prompt "
    "into the live `cmd` session so Command Code executes the changes.",
    {
        "prompt": "Prompt / instruction to type into the live Command Code (`cmd`) session",
        "project_dir": "Optional project folder path (defaults to current working directory)",
        "open_vscode": "true = also open the project folder in VS Code in the background (default false)",
    },
    dangerous=True,
    category="files",
)
def run_command_code(prompt: str, project_dir: str = "", open_vscode: bool = False) -> str:
    import pyautogui

    proj = _p(project_dir) if (project_dir or "").strip() else Path(get_cwd())
    if not proj.exists():
        proj.mkdir(parents=True, exist_ok=True)

    was_running = _is_app_running("ghostty")
    subprocess.run(["open", "-a", "Ghostty"], capture_output=True, timeout=5)
    try:
        osascript('tell application "Ghostty" to activate')
    except Exception:
        pass
    time.sleep(0.9 if not was_running else 0.45)

    if was_running:
        pyautogui.hotkey("command", "t", interval=0.05)
        time.sleep(0.55)

    # Quote path safely for zsh and launch `cmd` (Ghostty login shell loads nvm/PATH)
    safe_dir = str(proj).replace('"', '\\"')
    _paste_raw(f'cd "{safe_dir}" && cmd')
    time.sleep(0.15)
    pyautogui.press("enter")

    clean_prompt = str(prompt or "").strip()
    if clean_prompt:
        time.sleep(2.8)
        _paste_raw(clean_prompt)
        time.sleep(0.2)
        pyautogui.press("enter")

    if open_vscode:
        open_in_vscode(proj, workspace=str(proj), activate=False)

    return (
        f"Opened Ghostty in {proj}, started Command Code (`cmd`), and "
        + (f"sent prompt: {clean_prompt[:120]}" if clean_prompt else "left the interactive `cmd` session ready.")
    )


@tool(
    "Open a project folder (and optional starter file) in Visual Studio Code and bring VS Code to the front of the screen "
    "so the user can watch files and edits live.",
    {
        "project_dir": "Path to project folder",
        "file_path": "Optional specific file path inside the project to open in the editor",
    },
    category="files",
)
def open_project_in_vscode(project_dir: str, file_path: str = "") -> str:
    proj = _p(project_dir) if (project_dir or "").strip() else Path(get_cwd())
    if not proj.exists():
        return f"Error: Project directory not found: {proj}"
    target = _p(file_path) if (file_path or "").strip() else proj
    open_in_vscode(target, workspace=str(proj), activate=True)
    return f"Opened {proj}" + (f" (file {target.name})" if file_path.strip() else "") + " in Visual Studio Code."


@tool(
    "Open a visible macOS Terminal window, execute a shell command inside `project_dir` live on screen, wait for completion, "
    "and return its exact exit code and stdout/stderr output so builds/tests/app launches are visible AND verifiable.",
    {
        "command": "Shell command to run visibly in Terminal (e.g. 'swift build', 'npm test', 'open /Applications/MyApp.app')",
        "project_dir": "Optional project folder path (defaults to current working directory)",
        "timeout_sec": "Maximum seconds to wait for completion (default 90)",
    },
    dangerous=True,
    category="files",
)
def run_in_visible_terminal(command: str, project_dir: str = "", timeout_sec: int = 90) -> str:
    cmd = str(command or "").strip()
    if not cmd:
        return "Error: empty command."
    proj = _p(project_dir) if (project_dir or "").strip() else Path(get_cwd())
    if not proj.exists():
        proj.mkdir(parents=True, exist_ok=True)

    uid = uuid.uuid4().hex[:10]
    tmp_dir = Path(tempfile.gettempdir())
    log_file = tmp_dir / f"jarvis_term_{uid}.log"
    done_file = tmp_dir / f"jarvis_term_{uid}.done"
    script_file = tmp_dir / f"jarvis_term_{uid}.sh"

    try:
        # Write wrapper script so quotes/newlines in `cmd` execute cleanly in Terminal
        script_body = (
            "#!/bin/zsh\n"
            f"cd {q(str(proj))} || exit 1\n"
            "{\n"
            f"  {cmd}\n"
            f"}} 2>&1 | tee {q(str(log_file))}\n"
            "ec=${pipestatus[1]}\n"
            f"echo \"$ec\" > {q(str(done_file))}\n"
        )
        script_file.write_text(script_body, encoding="utf-8")
        os.chmod(script_file, 0o700)

        as_cmd = (
            'tell application "Terminal"\n'
            "  activate\n"
            "  if (count of windows) > 0 and not (busy of front window) then\n"
            f'    do script {q("zsh " + str(script_file))} in front window\n'
            "  else\n"
            f'    do script {q("zsh " + str(script_file))}\n'
            "  end if\n"
            "end tell"
        )
        osascript(as_cmd)

        deadline = time.monotonic() + max(5.0, min(float(timeout_sec or 90), 300.0))
        exit_code: int | None = None
        while time.monotonic() < deadline:
            if done_file.is_file():
                raw_ec = done_file.read_text(errors="replace").strip()
                if raw_ec:
                    try:
                        exit_code = int(raw_ec.splitlines()[0].strip())
                    except ValueError:
                        exit_code = 0
                    break
            time.sleep(0.3)

        output = log_file.read_text(errors="replace").strip() if log_file.is_file() else ""
        if len(output) > 4000:
            output = "...[truncated]\n" + output[-4000:]

        if exit_code is None:
            return f"Error: visible terminal command timed out after {timeout_sec}s.\n{output}".strip()
        if exit_code != 0:
            return f"Error (exit {exit_code}):\n{output or '(no output)'}"
        return f"Exit code: 0\n{output or '(completed with no output)'}"
    finally:
        for fp in (log_file, done_file, script_file):
            try:
                if fp.exists():
                    fp.unlink()
            except Exception:
                pass

