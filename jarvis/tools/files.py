"""File-system tools: Spotlight search, read (txt/pdf/docx), write, move, trash, open."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ..config import Config
from .registry import tool


def _p(path: str) -> Path:
    return Path(os.path.expandvars(path)).expanduser()


@tool("Search files/folders on the Mac using Spotlight (by name and content). Fast, searches the whole disk.",
      {"query": "Words to search for (name or contents)", "name_only": "true = match only filenames",
       "folder": "Optional folder to restrict to, e.g. ~/Desktop", "limit": "Max results"}, category="files")
def search_files(query: str, name_only: bool = False, folder: str = "", limit: int = 25) -> str:
    cmd = ["mdfind"]
    if folder:
        cmd += ["-onlyin", str(_p(folder))]
    cmd += (["-name", query] if name_only else [query])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip().split("\n")
    out = [o for o in out if o and "/Library/" not in o and "/." not in o]
    if not out:
        # fallback: slow filename walk
        roots = [str(_p(folder))] if folder else Config.SEARCH_ROOTS
        r = subprocess.run(["find", *roots, "-iname", f"*{query}*", "-not", "-path", "*/.*", "-maxdepth", "6"],
                           capture_output=True, text=True, timeout=60).stdout.strip().split("\n")
        out = [o for o in r if o]
    return "\n".join(out[:limit]) or "No files found."


@tool("List the contents of a folder with sizes and modification dates.",
      {"folder": "Folder path e.g. ~/Downloads", "sort_by": "name | date | size"}, category="files")
def list_folder(folder: str = "~/Desktop", sort_by: str = "date") -> str:
    d = _p(folder)
    items = [i for i in d.iterdir() if not i.name.startswith(".")]
    key = {"name": lambda i: i.name.lower(), "size": lambda i: -i.stat().st_size,
           "date": lambda i: -i.stat().st_mtime}.get(sort_by, lambda i: i.name)
    import datetime as dt
    lines = []
    for i in sorted(items, key=key)[:200]:
        s = i.stat()
        lines.append(f"{'📁' if i.is_dir() else '📄'} {i.name}  {s.st_size // 1024} KB  "
                     f"{dt.datetime.fromtimestamp(s.st_mtime):%Y-%m-%d %H:%M}")
    return f"{d}:\n" + "\n".join(lines)


@tool("Read a file's text content. Supports txt/md/code/csv/json, PDF, DOCX.",
      {"path": "File path", "max_chars": "Truncate after this many characters"}, category="files")
def read_file(path: str, max_chars: int = 15000) -> str:
    p = _p(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    elif suffix == ".docx":
        import docx
        text = "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
    else:
        text = p.read_text(errors="replace")
    return text[:max_chars] + (f"\n...[truncated, {len(text)} chars total]" if len(text) > max_chars else "")


@tool("Create or overwrite (or append to) a text file.",
      {"path": "File path", "content": "Text to write", "append": "Append instead of overwrite"},
      dangerous=True, category="files")
def write_file(path: str, content: str, append: bool = False) -> str:
    p = _p(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a" if append else "w") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {p}"


@tool("Move or rename a file/folder.", {"src": "Source path", "dst": "Destination path"}, dangerous=True, category="files")
def move_file(src: str, dst: str) -> str:
    return f"Moved to {shutil.move(str(_p(src)), str(_p(dst)))}"


@tool("Copy a file/folder.", {"src": "Source path", "dst": "Destination path"}, category="files")
def copy_file(src: str, dst: str) -> str:
    s, d = _p(src), _p(dst)
    (shutil.copytree if s.is_dir() else shutil.copy2)(s, d)
    return f"Copied to {d}"


@tool("Move a file/folder to the Trash (recoverable).", {"path": "Path to trash"}, dangerous=True, category="files")
def trash_file(path: str) -> str:
    from send2trash import send2trash
    send2trash(str(_p(path)))
    return f"Moved {path} to Trash."


@tool("Create a folder.", {"path": "Folder path"}, category="files")
def make_folder(path: str) -> str:
    _p(path).mkdir(parents=True, exist_ok=True)
    return f"Created {_p(path)}"


@tool("Open a file, folder or URL with its default app (or reveal it in Finder).",
      {"path": "File/folder path or URL", "reveal": "true = reveal in Finder instead of opening",
       "app": "Optional app to open it with"}, category="files")
def open_path(path: str, reveal: bool = False, app: str = "") -> str:
    target = path if "://" in path else str(_p(path))
    cmd = ["open"] + (["-R"] if reveal else []) + (["-a", app] if app else []) + [target]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stderr.strip() or f"Opened {target}"
