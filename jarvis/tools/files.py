"""File-system tools: Spotlight search, read (txt/pdf/docx), write, move, trash, open."""
from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
from pathlib import Path

import requests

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


def _slug(text: str, default: str = "output") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip()).strip("_").lower()
    return (cleaned[:36] or default)


def _load_font(size: int):
    from PIL import ImageFont
    for fp in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


@tool(
    "Create a formatted multi-page PDF document from a title and text content (saves to ~/Desktop/Jarvis_<title>.pdf by default).",
    {"title": "Document title", "content": "Full body text / markdown-free sections to render into the PDF", "path": "Optional output PDF path"},
    category="files",
)
def create_pdf(title: str, content: str, path: str = "") -> str:
    from PIL import Image, ImageDraw

    out_path = _p(path) if path.strip() else Path.home() / "Desktop" / f"Jarvis_{_slug(title, 'document')}.pdf"
    if out_path.suffix.lower() != ".pdf":
        out_path = out_path.with_suffix(".pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    W, H = 1240, 1754  # A4 at 150 DPI
    margin = 96
    max_w = W - margin * 2
    title_font = _load_font(36)
    body_font = _load_font(22)
    meta_font = _load_font(16)

    def _new_page(page_num: int):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((W - margin - 70, H - 56), f"Page {page_num}", font=meta_font, fill=(130, 136, 150))
        return img, draw

    def _wrap(draw, text: str, font) -> list[str]:
        lines: list[str] = []
        for para in (text or "").replace("\r\n", "\n").split("\n"):
            if not para.strip():
                lines.append("")
                continue
            words = para.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if draw.textlength(cand, font=font) <= max_w:
                    cur = cand
                else:
                    if cur:
                        lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)
        return lines

    pages: list[Image.Image] = []
    page, draw = _new_page(1)
    y = margin
    for t_line in _wrap(draw, title.strip() or "Jarvis Document", title_font):
        draw.text((margin, y), t_line, font=title_font, fill=(18, 24, 38))
        y += 46
    y += 8
    draw.line((margin, y, W - margin, y), fill=(210, 216, 226), width=2)
    y += 28

    for line in _wrap(draw, content, body_font):
        if y > H - margin - 40:
            pages.append(page)
            page, draw = _new_page(len(pages) + 1)
            y = margin
        if line:
            draw.text((margin, y), line, font=body_font, fill=(34, 40, 54))
            y += 33
        else:
            y += 18
    pages.append(page)

    pages[0].save(str(out_path), "PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    return f"Saved PDF to {out_path}"


@tool(
    "Generate an image or diagram using Gemini image generation and save it to disk (defaults to ~/Desktop/Jarvis_<prompt>.png).",
    {"prompt": "Detailed visual description of the image or diagram to generate", "path": "Optional output image path"},
    category="files",
)
def generate_image(prompt: str, path: str = "") -> str:
    api_key = Config.GEMINI_API_KEY or Config.QA_LLM_API_KEY
    if not api_key:
        return "Error: Missing GEMINI_API_KEY in .env for image generation."

    out_path = _p(path) if path.strip() else Path.home() / "Desktop" / f"Jarvis_{_slug(prompt, 'image')}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_bytes: bytes | None = None
    mime_out = "image/png"
    last_err = ""

    # 1. Gemini multimodal image generation endpoint
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp-image-generation:generateContent?key={api_key}"
        resp = requests.post(
            url,
            timeout=60,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
            },
        )
        if resp.ok:
            data = resp.json()
            for cand in data.get("candidates", []):
                for part in (cand.get("content") or {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        img_bytes = base64.b64decode(inline["data"])
                        mime_out = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                        break
                if img_bytes:
                    break
        else:
            last_err = f"{resp.status_code}: {resp.text[:240]}"
    except Exception as e:
        last_err = str(e)

    # 2. Imagen 3 fallback
    if not img_bytes:
        try:
            url2 = f"https://generativelanguage.googleapis.com/v1beta/models/imagen-3.0-generate-002:predict?key={api_key}"
            resp2 = requests.post(
                url2,
                timeout=60,
                json={"instances": [{"prompt": prompt}], "parameters": {"sampleCount": 1}},
            )
            if resp2.ok:
                preds = resp2.json().get("predictions", [])
                if preds and preds[0].get("bytesBase64Encoded"):
                    img_bytes = base64.b64decode(preds[0]["bytesBase64Encoded"])
                    mime_out = preds[0].get("mimeType") or "image/png"
            else:
                last_err = f"{resp2.status_code}: {resp2.text[:240]}"
        except Exception as e:
            last_err = str(e)

    if not img_bytes:
        return f"Error generating image: {last_err or 'No image returned by Gemini API.'}"

    if "jpeg" in mime_out or "jpg" in mime_out:
        if out_path.suffix.lower() not in (".jpg", ".jpeg"):
            out_path = out_path.with_suffix(".jpg")
    elif out_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        out_path = out_path.with_suffix(".png")

    out_path.write_bytes(img_bytes)
    return f"Saved image to {out_path}"
