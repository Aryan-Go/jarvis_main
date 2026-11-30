"""File-system tools: Spotlight search, read (txt/pdf/docx), write, move, trash, open."""
from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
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


def _safe_hex(val: str, default: str) -> str:
    s = (val or "").strip()
    if re.match(r"^#[0-9a-fA-F]{6}$", s):
        return s.upper()
    return default


def _structure_pdf_with_gemini(title: str, content: str, design_style: str = "") -> dict | None:
    """Use Gemini to turn a topic/draft into a rich structured JSON document schema + custom theme for Typst."""
    raw = (content or "").strip()
    try:
        from .. import llm
        if not llm.qa_ready():
            return None
        style_hint = (
            f"Use layout style '{design_style.strip().lower()}'."
            if (design_style or "").strip()
            else "Choose the layout ('magazine' | 'blueprint' | 'academic' | 'minimal' | 'vibrant') and color palette that BEST matches the topic's vibe!"
        )
        sys_msg = (
            "You are an expert researcher and editorial document designer. Transform the title and notes into a "
            "comprehensive, well-researched, publication-grade structured JSON report with a topic-matched design theme:\n"
            '{"title": "...", "subtitle": "concise executive subtitle", '
            '"theme": {"layout": "magazine|blueprint|academic|minimal|vibrant", "primary": "#HEX", "accent": "#HEX", "soft_bg": "#HEX"}, '
            '"executive_summary": "2-3 sentence overview", '
            '"highlights": [{"label": "Short Metric", "value": "Concise Value"}], '
            '"hero_image_prompt": "optional clean 1-sentence editorial illustration/diagram prompt, or empty string", '
            '"sections": [{"heading": "Section Title", "body": "clear explanatory paragraph", '
            '"bullets": ["key point"], "checklist": ["action item"], "callout": "optional takeaway tip", '
            '"table": {"headers": ["Col 1", "Col 2"], "rows": [["a", "b"]]}}]}\n'
            "Rules:\n"
            "1) Output ONLY valid JSON. Include 3-6 rich sections with deep, accurate, up-to-date details.\n"
            f"2) {style_hint} Make sure primary/accent are rich dark-to-medium hex colors readable against white/light backgrounds, and soft_bg is a very light tint (#F... or #E...).\n"
            "3) Provide 2-3 crisp KPI/highlight cards and at least 1 comparison or roadmap table.\n"
            "4) Omit empty fields inside sections if not needed."
        )
        user_msg = f"Title: {title}\nPreferred style: {design_style or 'auto-match topic'}\n\nNotes / Draft:\n{raw}"
        rep = llm.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            tools=None,
            use_qa=True,
        )
        parsed = llm._parse_json_dict(getattr(rep, "content", "") or "")
        if isinstance(parsed, dict) and isinstance(parsed.get("sections"), list) and parsed["sections"]:
            return parsed
    except Exception:
        pass
    return None


def _typst_escape(text: str) -> str:
    """Escape Typst markup special characters safely."""
    s = str(text or "")
    for ch in ("\\", "#", "$", "@", "<", ">", "*", "_", "`", "[", "]"):
        s = s.replace(ch, "\\" + ch)
    return s


def _typst_rich_text(text: str) -> str:
    """Escape Typst special characters while preserving **bold** as #strong[...]."""
    parts = re.split(r"(\*\*[^*]+?\*\*)", str(text or ""))
    out: list[str] = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append(f"#strong[{_typst_escape(p[2:-2])}]")
        else:
            out.append(_typst_escape(p))
    return "".join(out)


def _render_typst_pdf(
    out_path: Path,
    doc_data: dict,
    hero_img_path: Path | None = None,
    gallery_img_paths: list[Path] | None = None,
    work_dir: Path | None = None,
) -> None:
    """Compile a structured document dict into 1 of 5 topic-tailored vector PDF designs using Typst."""
    import datetime as dt
    import tempfile
    import typst

    title_str = str(doc_data.get("title") or "Jarvis Document").strip()
    subtitle_str = str(doc_data.get("subtitle") or "").strip()
    exec_sum = str(doc_data.get("executive_summary") or "").strip()
    date_str = dt.datetime.now().strftime("%Y-%m-%d")

    theme = doc_data.get("theme") if isinstance(doc_data.get("theme"), dict) else {}
    layout = str(theme.get("layout") or "vibrant").strip().lower()
    if layout not in ("magazine", "blueprint", "academic", "minimal", "vibrant"):
        layout = "vibrant"

    defaults = {
        "magazine": ("#1F2937", "#DC2626", "#FEF2F2"),
        "blueprint": ("#0F172A", "#0284C7", "#F0F9FF"),
        "academic": ("#1E293B", "#7C2D12", "#FFFBEB"),
        "minimal": ("#111827", "#4F46E5", "#EEF2FF"),
        "vibrant": ("#141E30", "#1D4ED8", "#EFF6FF"),
    }[layout]
    c_pri = _safe_hex(str(theme.get("primary") or ""), defaults[0])
    c_acc = _safe_hex(str(theme.get("accent") or ""), defaults[1])
    c_soft = _safe_hex(str(theme.get("soft_bg") or ""), defaults[2])

    margin_x = "21mm" if layout == "minimal" else "18mm"
    font_spec = (
        '("Georgia", "Times New Roman", "Times")'
        if layout == "academic"
        else '("Helvetica Neue", "Arial", "Helvetica")'
    )

    # Header block varies genuinely by layout style
    sub_esc = _typst_escape(subtitle_str)
    title_esc = _typst_escape(title_str)
    if layout == "magazine":
        header_block = f'''#line(length: 100%, stroke: 4pt + rgb("{c_acc}"))
#v(8pt)
#text(size: 8.5pt, weight: "bold", fill: rgb("{c_acc}"))[FEATURE REPORT  •  {date_str}]
#v(3pt)
#text(size: 22pt, weight: "bold", fill: rgb("{c_pri}"))[{title_esc}]
{f'#v(4pt)\\n#text(size: 11pt, style: "italic", fill: rgb("#475569"))[{sub_esc}]' if subtitle_str else ''}
#v(8pt)
#line(length: 100%, stroke: 0.8pt + rgb("#CBD5E1"))
#v(10pt)
'''
    elif layout == "blueprint":
        header_block = f'''#block(width: 100%, fill: rgb("#0F172A"), inset: 15pt, stroke: (left: 4pt + rgb("{c_acc}")))[
  #text(font: ("Menlo", "Courier New"), size: 8.5pt, fill: rgb("{c_acc}"))[SPEC // {date_str} // {Config.ASSISTANT_NAME.upper()}]
  #v(4pt)
  #text(size: 19pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 9.5pt, fill: rgb("#94A3B8"))[{sub_esc}]' if subtitle_str else ''}
]
#v(10pt)
'''
    elif layout == "academic":
        header_block = f'''#align(center)[
  #line(length: 100%, stroke: 1.5pt + rgb("{c_pri}"))
  #v(10pt)
  #text(size: 19pt, weight: "bold", fill: rgb("{c_pri}"))[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10.5pt, style: "italic", fill: rgb("#475569"))[{sub_esc}]' if subtitle_str else ''}
  #v(6pt)
  #text(size: 9pt, fill: rgb("#64748B"))[Prepared by {Config.ASSISTANT_NAME}  |  {date_str}]
  #v(10pt)
  #line(length: 100%, stroke: 0.75pt + rgb("{c_pri}"))
]
#v(10pt)
'''
    elif layout == "minimal":
        header_block = f'''#block(width: 100%, inset: (left: 12pt, top: 4pt, bottom: 4pt), stroke: (left: 4pt + rgb("{c_acc}")))[
  #text(size: 20pt, weight: "bold", fill: rgb("{c_pri}"))[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10pt, fill: rgb("#64748B"))[{sub_esc}]' if subtitle_str else ''}
  #v(4pt)
  #text(size: 8.5pt, fill: rgb("#94A3B8"))[{date_str}  •  {Config.ASSISTANT_NAME}]
]
#v(12pt)
'''
    else:  # vibrant
        header_block = f'''#block(width: 100%, fill: rgb("{c_pri}"), inset: 16pt, radius: 7pt)[
  #box(fill: rgb("{c_acc}"), inset: (x: 7pt, y: 3pt), radius: 10pt)[#text(size: 7.5pt, weight: "bold", fill: white)[{date_str}]]
  #v(6pt)
  #text(size: 19pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10pt, fill: rgb("#E2E8F0"))[{sub_esc}]' if subtitle_str else ''}
]
#v(10pt)
'''

    chunks: list[str] = [
        f'''#set document(title: "{title_str.replace(chr(34), "'")}")
#set page(
  paper: "a4",
  margin: (x: {margin_x}, y: 20mm),
  header: context {{
    if counter(page).get().first() > 1 [
      #text(size: 8.5pt, fill: rgb("#64748B"))[{title_esc} #h(1fr) {date_str}]
      #line(length: 100%, stroke: 0.4pt + rgb("#CBD5E1"))
    ]
  }},
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#CBD5E1"))
    #v(2pt)
    #text(size: 8.5pt, fill: rgb("#64748B"))[Prepared by {Config.ASSISTANT_NAME} #h(1fr) Page #counter(page).display("1 of 1", both: true)]
  ]
)
#set text(font: {font_spec}, size: 10pt, fill: rgb("#334155"))
#set par(leading: 0.65em, justify: false)

{header_block}'''
    ]

    if hero_img_path and hero_img_path.exists():
        chunks.append(
            f'#block(width: 100%, clip: true, radius: 5pt)[#image("{hero_img_path.name}", width: 100%)]\n#v(10pt)\n'
        )

    valid_gallery = [gp for gp in (gallery_img_paths or []) if gp and gp.exists()]
    if valid_gallery:
        chunks.append(
            f'#text(size: 12pt, weight: "bold", fill: rgb("{c_acc}"))[Visual Gallery]\n'
            '#v(2pt)\n#line(length: 100%, stroke: 0.75pt + rgb("#CBD5E1"))\n#v(6pt)\n'
        )
        if len(valid_gallery) == 1:
            chunks.append(
                f'#block(width: 100%, clip: true, radius: 5pt, stroke: 0.6pt + rgb("#CBD5E1"))[#image("{valid_gallery[0].name}", width: 100%)]\n#v(10pt)\n'
            )
        else:
            img_cells = [
                f'block(width: 100%, clip: true, radius: 5pt, stroke: 0.6pt + rgb("#CBD5E1"))[#image("{gp.name}", width: 100%)]'
                for gp in valid_gallery[:4]
            ]
            chunks.append("#grid(columns: (1fr, 1fr), gutter: 10pt,\n  " + ",\n  ".join(img_cells) + "\n)\n#v(10pt)\n")

    highlights = [h for h in (doc_data.get("highlights") or []) if isinstance(h, dict) and (h.get("label") or h.get("value"))][:3]
    summary_label = "Abstract" if layout == "academic" else "Executive Summary"

    if layout == "magazine" and exec_sum and highlights:
        hl_cards = "".join(
            f'#block(width: 100%, fill: rgb("{c_soft}"), inset: 8pt, radius: 4pt, stroke: (left: 2.5pt + rgb("{c_acc}")))['
            f'#text(size: 7.5pt, fill: rgb("#64748B"))[{_typst_escape(str(h.get("label", "")))}] #linebreak() '
            f'#text(size: 10.5pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(str(h.get("value", "")))}]]\n#v(4pt)\n'
            for h in highlights
        )
        chunks.append(
            f'#grid(columns: (1.5fr, 1fr), gutter: 12pt,\n'
            f'  block(width: 100%, fill: rgb("{c_soft}"), inset: 11pt, radius: 4pt)['
            f'#text(size: 9.5pt, weight: "bold", fill: rgb("{c_acc}"))[OVERVIEW] #linebreak() #v(3pt) {_typst_rich_text(exec_sum)}],\n'
            f'  block(width: 100%)[{hl_cards}]\n)\n#v(10pt)\n'
        )
    else:
        if highlights:
            cols = ", ".join(["1fr"] * len(highlights))
            cards: list[str] = []
            for h in highlights:
                lbl = _typst_escape(str(h.get("label", "")))
                val = _typst_escape(str(h.get("value", "")))
                if layout == "minimal":
                    cards.append(
                        f'block(width: 100%, fill: rgb("{c_soft}"), inset: 9pt, radius: 10pt)['
                        f'#text(size: 8pt, fill: rgb("#64748B"))[{lbl}] #linebreak() '
                        f'#text(size: 11pt, weight: "bold", fill: rgb("{c_pri}"))[{val}]]'
                    )
                elif layout == "vibrant":
                    cards.append(
                        f'block(width: 100%, fill: rgb("{c_soft}"), stroke: (top: 2.5pt + rgb("{c_acc}")), inset: 10pt, radius: 5pt)['
                        f'#text(size: 8pt, fill: rgb("#64748B"))[{lbl}] #linebreak() '
                        f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_pri}"))[{val}]]'
                    )
                else:
                    cards.append(
                        f'block(width: 100%, fill: rgb("#F8FAFC"), stroke: 0.7pt + rgb("#CBD5E1"), inset: 10pt, radius: 3pt)['
                        f'#text(size: 8pt, fill: rgb("#64748B"))[{lbl}] #linebreak() '
                        f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_acc}"))[{val}]]'
                    )
            chunks.append(f"#grid(columns: ({cols}), gutter: 8pt,\n  " + ",\n  ".join(cards) + "\n)\n#v(10pt)\n")

        if exec_sum:
            if layout == "academic":
                chunks.append(
                    f'#block(width: 100%, stroke: 0.75pt + rgb("{c_pri}"), inset: 10pt)['
                    f'#text(size: 9.5pt, weight: "bold", fill: rgb("{c_pri}"))[{summary_label}] #linebreak() #v(2pt) '
                    f'{_typst_rich_text(exec_sum)}]\n#v(10pt)\n'
                )
            else:
                chunks.append(
                    f'#block(width: 100%, fill: rgb("{c_soft}"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 10pt, radius: 3pt)['
                    f'#text(size: 9.5pt, weight: "bold", fill: rgb("{c_pri}"))[{summary_label}] #linebreak() #v(2pt) '
                    f'{_typst_rich_text(exec_sum)}]\n#v(10pt)\n'
                )

    for idx, sec in enumerate(doc_data.get("sections") or [], start=1):
        if not isinstance(sec, dict):
            continue
        heading = str(sec.get("heading") or f"Section {idx}").strip()
        if layout == "blueprint":
            chunks.append(
                f'#v(6pt)\n#block(width: 100%, fill: rgb("#F1F5F9"), inset: (x: 8pt, y: 5pt), stroke: (left: 3pt + rgb("{c_acc}")))['
                f'#text(font: ("Menlo", "Courier New"), size: 11pt, weight: "bold", fill: rgb("{c_pri}"))[{idx:02d} // {_typst_escape(heading)}]]\n#v(4pt)\n'
            )
        elif layout == "vibrant":
            chunks.append(
                f'#v(6pt)\n#box(fill: rgb("{c_acc}"), inset: (x: 7pt, y: 2.5pt), radius: 9pt)[#text(size: 8.5pt, weight: "bold", fill: white)[{idx}]] '
                f'#h(5pt) #text(size: 13pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(heading)}]\n'
                f'#v(2pt)\n#line(length: 100%, stroke: 0.8pt + rgb("{c_soft}"))\n#v(4pt)\n'
            )
        elif layout == "minimal":
            chunks.append(
                f'#v(8pt)\n#text(size: 12.5pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(heading)}]\n#v(4pt)\n'
            )
        else:
            chunks.append(
                f'#v(6pt)\n#text(size: 13pt, weight: "bold", fill: rgb("{c_acc}"))[{idx}. {_typst_escape(heading)}]\n'
                '#v(2pt)\n#line(length: 100%, stroke: 0.75pt + rgb("#CBD5E1"))\n#v(4pt)\n'
            )
        body = str(sec.get("body") or "").strip()
        if body:
            chunks.append(f"{_typst_rich_text(body)}\n#v(5pt)\n")

        for b in (sec.get("bullets") or []):
            bt = str(b or "").strip()
            if bt:
                chunks.append(f"- {_typst_rich_text(bt)}\n")
        if sec.get("bullets"):
            chunks.append("#v(4pt)\n")

        for c in (sec.get("checklist") or []):
            ct = str(c or "").strip()
            if ct:
                chunks.append(f"- ☐ {_typst_rich_text(ct)}\n")
        if sec.get("checklist"):
            chunks.append("#v(4pt)\n")

        tbl = sec.get("table")
        if isinstance(tbl, dict) and tbl.get("headers") and tbl.get("rows"):
            headers = [str(h) for h in tbl["headers"]]
            ncols = len(headers)
            col_spec = ", ".join(["1fr"] * ncols)
            if layout == "academic":
                cell_items = [f'[#text(weight: "bold", fill: rgb("{c_pri}"), size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = "none"
                t_stroke = f'(x: none, y: (paint: rgb("{c_pri}"), thickness: 0.5pt))'
            elif layout == "minimal":
                cell_items = [f'[#text(weight: "bold", fill: rgb("{c_pri}"), size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = f'(_, row) => if row == 0 {{ rgb("{c_soft}") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }}'
                t_stroke = "none"
            else:
                cell_items = [f'[#text(weight: "bold", fill: white, size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = f'(_, row) => if row == 0 {{ rgb("{c_pri}") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }}'
                t_stroke = '0.5pt + rgb("#CBD5E1")'

            for row in tbl["rows"]:
                if not isinstance(row, list):
                    continue
                padded = [str(x) for x in row[:ncols]] + [""] * max(0, ncols - len(row))
                for val in padded:
                    cell_items.append(f'[#text(size: 9pt)[{_typst_rich_text(val)}]]')
            chunks.append(
                f'#v(4pt)\n#table(\n  columns: ({col_spec}),\n  inset: 6pt,\n  stroke: {t_stroke},\n'
                f'  fill: {t_fill},\n  '
                + ",\n  ".join(cell_items)
                + "\n)\n#v(6pt)\n"
            )

        callout = str(sec.get("callout") or "").strip()
        if callout:
            chunks.append(
                f'#block(width: 100%, fill: rgb("{c_soft}"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 9pt, radius: 3pt)['
                f'#text(size: 9.5pt, fill: rgb("{c_pri}"))[{_typst_rich_text(callout)}]]\n#v(6pt)\n'
            )

    typ_src = "".join(chunks)
    if work_dir is not None:
        typ_path = work_dir / "doc.typ"
        typ_path.write_text(typ_src, encoding="utf-8")
        typst.compile(str(typ_path), output=str(out_path))
    else:
        with tempfile.TemporaryDirectory() as tmpd:
            typ_path = Path(tmpd) / "doc.typ"
            typ_path.write_text(typ_src, encoding="utf-8")
            typst.compile(str(typ_path), output=str(out_path))


def _enrich_pdf_content(title: str, content: str) -> str:
    """Use Gemini to expand short/generic outlines into structured, high-value Markdown for PDFs."""
    raw = (content or "").strip()
    if len(raw) >= 900:
        return raw
    try:
        from .. import llm
        if not llm.qa_ready():
            return raw
        sys_msg = (
            "You are an expert technical writer & researcher. Expand the provided PDF title and draft notes into a "
            "comprehensive, well-structured, practical Markdown document.\n"
            "Use clear `##` section headings, `###` subheadings, concise bullet points, `- [ ]` action checklists, "
            "**bold** key takeaways, and at least one Markdown summary/roadmap table (`| Col | Col |`) where helpful.\n"
            "Output ONLY the Markdown body (do not repeat the top H1 title)."
        )
        user_msg = f"Title: {title}\n\nDraft notes:\n{raw}"
        reply = llm.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            tools=None,
            use_qa=True,
        )
        enriched = (getattr(reply, "content", "") or "").strip()
        if len(enriched) > len(raw) + 120:
            return enriched
    except Exception:
        pass
    return raw


def _md_inline_to_xml(text: str) -> str:
    """Escape XML special chars and convert **bold**, *italic*, and `code` to reportlab Paragraph markup."""
    import html
    parts = re.split(r"(`[^`]+`)", text or "")
    out: list[str] = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            inner = html.escape(part[1:-1], quote=False)
            out.append(f'<font name="Courier" color="#1E3A8A">{inner}</font>')
        else:
            esc = html.escape(part, quote=False)
            esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
            esc = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", esc)
            out.append(esc)
    return "".join(out)


def _render_vector_pdf(out_path: Path, title: str, content: str) -> None:
    """Render a crisp, selectable-text modern vector PDF using ReportLab Platypus."""
    import datetime as dt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    navy = colors.HexColor("#141E30")
    accent = colors.HexColor("#1D4ED8")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#64748B")
    soft_bg = colors.HexColor("#EFF6FF")
    row_alt = colors.HexColor("#F8FAFC")
    border_c = colors.HexColor("#CBD5E1")

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=title or "Jarvis Document",
    )

    base = getSampleStyleSheet()
    s_banner_title = ParagraphStyle("BannerTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=colors.white, spaceAfter=4)
    s_banner_sub = ParagraphStyle("BannerSub", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, leading=12, textColor=colors.HexColor("#CBD5E1"))
    s_h1 = ParagraphStyle("H1Custom", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13.5, leading=18, textColor=accent, spaceBefore=12, spaceAfter=4)
    s_h2 = ParagraphStyle("H2Custom", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=navy, spaceBefore=8, spaceAfter=3)
    s_body = ParagraphStyle("BodyCustom", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=14.5, textColor=slate, spaceAfter=5)
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=14, firstLineIndent=-10, spaceAfter=3.5)
    s_callout = ParagraphStyle("CalloutCustom", parent=s_body, leftIndent=6, rightIndent=6, textColor=colors.HexColor("#1E3A8A"), spaceAfter=0)
    s_th = ParagraphStyle("ThCustom", parent=s_body, fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, textColor=colors.white, spaceAfter=0)
    s_td = ParagraphStyle("TdCustom", parent=s_body, fontSize=9.2, leading=12.5, textColor=slate, spaceAfter=0)

    story: list = []
    date_str = dt.datetime.now().strftime("%Y-%m-%d")
    banner_tbl = Table(
        [[[
            Paragraph(_md_inline_to_xml(title.strip() or "Jarvis Document"), s_banner_title),
            Paragraph(f"Prepared by {Config.ASSISTANT_NAME} &bull; {date_str}", s_banner_sub),
        ]]],
        colWidths=[doc.width],
    )
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), navy),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 10))

    lines = (content or "").replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped:
            story.append(Spacer(1, 4))
            i += 1
            continue

        # Markdown table block
        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_txt = lines[i].strip().strip("|")
                cells = [c.strip() for c in row_txt.split("|")]
                if not all(re.match(r"^:?-{2,}:?$", c or "-") for c in cells):
                    tbl_rows.append(cells)
                i += 1
            if tbl_rows:
                ncols = max(len(r) for r in tbl_rows)
                norm_rows = []
                for r_idx, r in enumerate(tbl_rows):
                    padded = r + [""] * (ncols - len(r))
                    style = s_th if r_idx == 0 else s_td
                    norm_rows.append([Paragraph(_md_inline_to_xml(c), style) for c in padded])
                col_w = [doc.width / ncols] * ncols
                t = Table(norm_rows, colWidths=col_w, repeatRows=1)
                t_styles = [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("GRID", (0, 0), (-1, -1), 0.5, border_c),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ]
                for r_idx in range(1, len(norm_rows)):
                    if r_idx % 2 == 0:
                        t_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), row_alt))
                t.setStyle(TableStyle(t_styles))
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 8))
            continue

        # Callout block (> ...)
        if stripped.startswith(">"):
            q_parts: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_parts.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_tbl = Table([[Paragraph(_md_inline_to_xml(" ".join(q_parts)), s_callout)]], colWidths=[doc.width])
            q_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), soft_bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]))
            story.append(Spacer(1, 4))
            story.append(q_tbl)
            story.append(Spacer(1, 6))
            continue

        # Headings
        if stripped.startswith("### "):
            story.append(Paragraph(_md_inline_to_xml(stripped[4:].strip()), s_h2))
        elif stripped.startswith("## "):
            story.append(Paragraph(_md_inline_to_xml(stripped[3:].strip()), s_h1))
            story.append(HRFlowable(width="100%", thickness=0.75, color=border_c, spaceAfter=5))
        elif stripped.startswith("# "):
            story.append(Paragraph(_md_inline_to_xml(stripped[2:].strip()), s_h1))
            story.append(HRFlowable(width="100%", thickness=0.75, color=border_c, spaceAfter=5))
        elif re.match(r"^[-*]\s+\[[ xX]\]\s+", stripped):
            checked = stripped[3].lower() == "x"
            body = re.sub(r"^[-*]\s+\[[ xX]\]\s+", "", stripped)
            mark = "&#9745;" if checked else "&#9744;"
            story.append(Paragraph(f"{mark} {_md_inline_to_xml(body)}", s_bullet))
        elif re.match(r"^[-*•]\s+", stripped):
            body = re.sub(r"^[-*•]\s+", "", stripped)
            story.append(Paragraph(f"&bull; {_md_inline_to_xml(body)}", s_bullet))
        elif re.match(r"^\d+[.)]\s+", stripped):
            m_num = re.match(r"^(\d+[.)])\s+(.*)$", stripped)
            if m_num:
                story.append(Paragraph(f"<b>{m_num.group(1)}</b> {_md_inline_to_xml(m_num.group(2))}", s_bullet))
        elif re.match(r"^[-*_]{3,}$", stripped):
            story.append(HRFlowable(width="100%", thickness=0.6, color=border_c, spaceBefore=4, spaceAfter=4))
        else:
            story.append(Paragraph(_md_inline_to_xml(stripped), s_body))
        i += 1

    def _footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(muted)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{Config.ASSISTANT_NAME}  |  Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def _download_web_images(query: str, count: int = 3, dest_dir: Path | None = None) -> list[Path]:
    """Search real web images via DuckDuckGo and save valid RGB JPEGs to dest_dir."""
    import io
    from PIL import Image
    from ddgs import DDGS

    out_dir = dest_dir or (Path.home() / "Desktop")
    out_dir.mkdir(parents=True, exist_ok=True)
    target_n = max(1, min(int(count or 3), 4))
    try:
        hits = DDGS().images(query, max_results=target_n + 6) or []
    except Exception:
        hits = []
    saved: list[Path] = []
    slug = _slug(query, "image")
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
    for idx, item in enumerate(hits, start=1):
        if len(saved) >= target_n:
            break
        img_url = str(item.get("image") or item.get("thumbnail") or "").strip()
        if not img_url.startswith(("http://", "https://")):
            continue
        try:
            r = requests.get(img_url, headers=headers, timeout=10)
            if not r.ok or len(r.content) < 1500:
                continue
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            if im.width < 120 or im.height < 90:
                continue
            if im.width > 1600:
                nh = max(1, round(im.height * (1600 / float(im.width))))
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
                im = im.resize((1600, nh), resample)
            out_file = out_dir / f"Jarvis_{slug}_{len(saved) + 1}.jpg"
            im.save(str(out_file), format="JPEG", quality=88)
            saved.append(out_file)
        except Exception:
            continue
    return saved


@tool(
    "Search real web images for any topic, download them locally, and return their saved file paths (which render inline in chat and can be passed into create_pdf).",
    {"query": "Image search query", "count": "Number of images to download (1-4, default 3)"},
    category="files",
)
def search_images(query: str, count: int = 3) -> str:
    paths = _download_web_images(query, count=count)
    if not paths:
        return f"No downloadable images found for '{query}'."
    return "Saved images:\n" + "\n".join(str(p) for p in paths)


@tool(
    "Ask the user 1-4 clickable multiple-choice (MCQ) questions in the Desktop App UI to clarify style, layout, depth, audience, or preferences before creating a customized PDF/report.",
    {
        "title": "Short card title, e.g. 'Customize Your PDF'",
        "questions": "List of objects: [{\"question\": \"...\", \"options\": [\"Opt A\", \"Opt B\"], \"multi\": false}]",
    },
    category="files",
)
def ask_mcq(title: str, questions: list[dict]) -> str:
    import json

    clean_qs: list[dict] = []
    for q in (questions or [])[:4]:
        if not isinstance(q, dict):
            continue
        q_txt = str(q.get("question") or "").strip()
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()][:5]
        if q_txt and len(opts) >= 2:
            clean_qs.append({"question": q_txt, "options": opts, "multi": bool(q.get("multi"))})
    if not clean_qs:
        return "Error: Provide 1-4 valid questions, each with 2-5 options."
    payload = {"title": (title or "Customize Request").strip()[:80], "questions": clean_qs}
    return "[[JARVIS_MCQ:" + json.dumps(payload, ensure_ascii=False) + "]]"


@tool(
    "Create a formatted multi-page publication-grade vector PDF document (Typst engine with 5 topic-matched themes + Gemini research structuring + optional embedded images/gallery; saves to ~/Desktop/Jarvis_<title>.pdf by default).",
    {
        "title": "Document title",
        "content": "Full Markdown/text sections or draft notes to research, structure, and render into the PDF",
        "design_style": "Optional layout theme: magazine | blueprint | academic | minimal | vibrant (leave blank to auto-match topic)",
        "include_visual": "true = automatically fetch/generate and embed relevant visuals in the PDF (default false)",
        "image_paths": "Optional list of local image file paths (e.g. from search_images or generate_image) to embed as a visual gallery",
        "path": "Optional output PDF path",
    },
    category="files",
)
def create_pdf(
    title: str,
    content: str,
    design_style: str = "",
    include_visual: bool = False,
    image_paths: list[str] | None = None,
    path: str = "",
) -> str:
    import tempfile
    from PIL import Image, ImageDraw

    out_path = _p(path) if path.strip() else Path.home() / "Desktop" / f"Jarvis_{_slug(title, 'document')}.pdf"
    if out_path.suffix.lower() != ".pdf":
        out_path = out_path.with_suffix(".pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc_data = _structure_pdf_with_gemini(title, content, design_style=design_style)
    if doc_data is not None:
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                tmp_dir = Path(tmpd)
                gallery_paths: list[Path] = []
                for idx, raw_p in enumerate((image_paths or [])[:4], start=1):
                    src_p = _p(str(raw_p or ""))
                    if src_p.is_file():
                        try:
                            im = Image.open(src_p).convert("RGB")
                            if im.width > 1400:
                                nh = max(1, round(im.height * (1400 / float(im.width))))
                                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
                                im = im.resize((1400, nh), resample)
                            dst = tmp_dir / f"gallery_{idx}.jpg"
                            im.save(str(dst), format="JPEG", quality=88)
                            gallery_paths.append(dst)
                        except Exception:
                            pass

                hero_path: Path | None = None
                hero_prompt = str(doc_data.get("hero_image_prompt") or "").strip()
                api_key = Config.GEMINI_API_KEY or Config.QA_LLM_API_KEY
                if include_visual and not gallery_paths:
                    if hero_prompt and api_key:
                        img_b, _, _ = _gemini_generate_image_bytes(hero_prompt, api_key, aspect_ratio="16:9")
                        if img_b:
                            hero_path = tmp_dir / "hero.png"
                            hero_path.write_bytes(img_b)
                    if hero_path is None:
                        gallery_paths = _download_web_images(title, count=2, dest_dir=tmp_dir)
                _render_typst_pdf(
                    out_path,
                    doc_data,
                    hero_img_path=hero_path,
                    gallery_img_paths=gallery_paths,
                    work_dir=tmp_dir,
                )
            return f"Saved PDF to {out_path}"
        except Exception:
            pass

    rich_content = _enrich_pdf_content(title, content)
    try:
        _render_vector_pdf(out_path, title, rich_content)
        return f"Saved PDF to {out_path}"
    except Exception:
        pass

    W, H = 1240, 1754  # A4 at 150 DPI fallback raster renderer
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

    for line in _wrap(draw, rich_content, body_font):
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


def _enhance_image_prompt(prompt: str) -> str:
    """Use Gemini 3.1 prompt engineering formula (Subject + Setting + Style + Lighting + Camera) for short prompts."""
    raw = (prompt or "").strip()
    if len(raw) >= 160:
        return raw
    try:
        from .. import llm
        if not llm.qa_ready():
            return raw
        sys_msg = (
            "Rewrite the user's image request into a vivid, crystal-clear 1-2 sentence prompt using: "
            "Subject + Setting + Visual Style + Lighting + Composition/Camera. "
            "Use positive descriptions only; if the image contains text, labels, or diagrams, put exact text in double quotes. "
            "Output ONLY the rewritten prompt."
        )
        rep = llm.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": raw}], tools=None, use_qa=True)
        better = re.sub(r"\s+", " ", (getattr(rep, "content", "") or "")).strip()
        if better and len(better) > len(raw):
            return better[:600]
    except Exception:
        pass
    return raw


def _gemini_generate_image_bytes(prompt: str, api_key: str, aspect_ratio: str = "16:9") -> tuple[bytes | None, str, str]:
    """Rotate across available Gemini image generation models and return (bytes, mime, last_err)."""
    last_err = ""
    if not api_key:
        return None, "image/png", "Missing GEMINI_API_KEY"
    models = (
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-2.5-flash-image",
        "gemini-3-pro-image",
    )
    valid_ratios = {"1:1", "16:9", "9:16", "4:3", "3:4"}
    ratio = aspect_ratio if aspect_ratio in valid_ratios else "16:9"
    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        for use_cfg in (True, False):
            gen_cfg: dict = {"responseModalities": ["IMAGE", "TEXT"]}
            if use_cfg:
                gen_cfg["imageConfig"] = {"aspectRatio": ratio}
            try:
                resp = requests.post(
                    url,
                    timeout=60,
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                )
                if resp.ok:
                    data = resp.json()
                    for cand in data.get("candidates", []):
                        for part in (cand.get("content") or {}).get("parts", []):
                            inline = part.get("inlineData") or part.get("inline_data")
                            if inline and inline.get("data"):
                                raw = base64.b64decode(inline["data"])
                                mime_out = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                                return raw, mime_out, ""
                    break
                last_err = f"{m} ({resp.status_code}): {resp.text[:200]}"
                if resp.status_code == 400 and use_cfg:
                    continue
                break
            except Exception as e:
                last_err = f"{m}: {e}"
                break

    # Free Pollinations AI image fallback when Gemini image models hit quota (e.g. 429)
    try:
        import urllib.parse
        w, h = {"1:1": (1024, 1024), "9:16": (720, 1280), "4:3": (1024, 768), "3:4": (768, 1024)}.get(ratio, (1280, 720))
        pol_url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt[:400])}?width={w}&height={h}&nologo=true"
        r = requests.get(pol_url, timeout=25)
        ctype = r.headers.get("content-type", "").lower()
        if r.ok and ctype.startswith("image/") and len(r.content) > 1000:
            return r.content, ctype.split(";")[0].strip(), ""
    except Exception as e:
        last_err = f"{last_err}; pollinations: {e}".strip("; ")
    return None, "image/png", last_err


@tool(
    "Generate a high-quality image or diagram using Gemini image generation (auto-enhanced prompt + aspect ratio) and save it to ~/Desktop/Jarvis_<prompt>.png.",
    {
        "prompt": "Visual description of the image or diagram to generate",
        "aspect_ratio": "Optional aspect ratio: 16:9 (default), 1:1, 9:16, 4:3, or 3:4",
        "path": "Optional output image path",
    },
    category="files",
)
def generate_image(prompt: str, aspect_ratio: str = "16:9", path: str = "") -> str:
    api_key = Config.GEMINI_API_KEY or Config.QA_LLM_API_KEY
    if not api_key:
        return "Error: Missing GEMINI_API_KEY in .env for image generation."

    out_path = _p(path) if path.strip() else Path.home() / "Desktop" / f"Jarvis_{_slug(prompt, 'image')}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rich_prompt = _enhance_image_prompt(prompt)
    img_bytes, mime_out, last_err = _gemini_generate_image_bytes(rich_prompt, api_key, aspect_ratio=aspect_ratio)
    if not img_bytes:
        return f"Error generating image: {last_err or 'No image returned by Gemini API.'}"

    if "jpeg" in mime_out or "jpg" in mime_out:
        if out_path.suffix.lower() not in (".jpg", ".jpeg"):
            out_path = out_path.with_suffix(".jpg")
    elif out_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        out_path = out_path.with_suffix(".png")

    out_path.write_bytes(img_bytes)
    return f"Saved image to {out_path}"


def _prepare_video_frame(raw_bytes: bytes | None, caption: str, idx: int, total: int, dest: Path) -> None:
    """Create a 1280x720 captioned keyframe PNG from Gemini image bytes or a styled fallback card."""
    import io
    from PIL import Image, ImageDraw

    W, H = 1280, 720
    img: Image.Image | None = None
    if raw_bytes:
        try:
            loaded = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            lw, lh = loaded.size
            scale = max(W / max(1, lw), H / max(1, lh))
            nw, nh = max(W, round(lw * scale)), max(H, round(lh * scale))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
            resized = loaded.resize((nw, nh), resample)
            left = max(0, (nw - W) // 2)
            top = max(0, (nh - H) // 2)
            img = resized.crop((left, top, left + W, top + H))
        except Exception:
            img = None

    if img is None:
        img = Image.new("RGB", (W, H), (16, 24, 42))
        d_bg = ImageDraw.Draw(img)
        for y in range(H):
            t = y / H
            r = int(16 + 18 * t)
            g = int(24 + 28 * t)
            b = int(42 + 46 * t)
            d_bg.line((0, y, W, y), fill=(r, g, b))
        title_font = _load_font(42)
        badge_font = _load_font(20)
        d_bg.text((80, 80), f"{Config.ASSISTANT_NAME}  •  Scene {idx}/{total}", font=badge_font, fill=(147, 197, 253))
        words = (caption or "Generated Scene").split()
        lines, cur = [], ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if d_bg.textlength(cand, font=title_font) <= W - 160:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        yy = max(210, H // 2 - len(lines) * 30)
        for ln in lines[:4]:
            d_bg.text((80, yy), ln, font=title_font, fill=(248, 250, 252))
            yy += 56

    if caption:
        overlay = img.convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((0, H - 96, W, H), fill=(10, 15, 28, 190))
        cap_font = _load_font(26)
        txt = re.sub(r"\s+", " ", caption).strip()[:92]
        tw = draw.textlength(txt, font=cap_font)
        draw.text((max(40, (W - tw) / 2), H - 64), txt, font=cap_font, fill=(248, 250, 252, 255))
        img = overlay.convert("RGB")
    img.save(str(dest), format="PNG")


@tool(
    "Generate a narrated animated MP4 video (storyboard + Gemini visuals + Ken Burns motion + macOS voiceover) "
    "and save it to ~/Desktop/Jarvis_<prompt>.mp4 by default.",
    {
        "prompt": "Topic or visual story for the video",
        "scenes": "Number of scenes (2-4, default 3)",
        "duration_sec": "Approximate total duration in seconds (default 9)",
        "voiceover": "true = add spoken narration track",
        "path": "Optional output MP4 path",
    },
    category="files",
)
def generate_video(prompt: str, scenes: int = 3, duration_sec: int = 9, voiceover: bool = True, path: str = "") -> str:
    import json
    import tempfile

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return "Error: ffmpeg is not installed on this Mac (install with `brew install ffmpeg`)."

    out_path = _p(path) if path.strip() else Path.home() / "Desktop" / f"Jarvis_{_slug(prompt, 'video')}.mp4"
    if out_path.suffix.lower() != ".mp4":
        out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_scenes = max(2, min(int(scenes or 3), 4))
    per_scene = max(2.0, min(float(duration_sec or 9) / n_scenes, 8.0))
    api_key = Config.GEMINI_API_KEY or Config.QA_LLM_API_KEY

    storyboard: list[dict] = []
    try:
        from .. import llm
        if llm.qa_ready():
            sb_sys = (
                f"Create a concise {n_scenes}-scene video storyboard as ONLY valid JSON:\n"
                '{"scenes": [{"visual": "detailed illustration prompt", "caption": "short 4-8 word subtitle", '
                '"narration": "one crisp spoken sentence"}]}\n'
                f"Return exactly {n_scenes} scenes."
            )
            rep = llm.chat(
                [{"role": "system", "content": sb_sys}, {"role": "user", "content": prompt}],
                tools=None,
                use_qa=True,
            )
            parsed = llm._parse_json_dict(getattr(rep, "content", "") or "")
            if isinstance(parsed, dict) and isinstance(parsed.get("scenes"), list):
                for sc in parsed["scenes"][:n_scenes]:
                    if isinstance(sc, dict):
                        storyboard.append({
                            "visual": str(sc.get("visual") or prompt),
                            "caption": str(sc.get("caption") or ""),
                            "narration": str(sc.get("narration") or ""),
                        })
    except Exception:
        pass

    while len(storyboard) < n_scenes:
        idx = len(storyboard) + 1
        storyboard.append({
            "visual": f"{prompt}, scene {idx}",
            "caption": f"{prompt[:55]} ({idx}/{n_scenes})",
            "narration": prompt if idx == 1 else "",
        })

    fps = 24
    frames_per_scene = max(24, int(round(per_scene * fps)))
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        clip_paths: list[Path] = []
        for idx, sc in enumerate(storyboard, start=1):
            raw_bytes = None
            if api_key:
                raw_bytes, _, _ = _gemini_generate_image_bytes(sc["visual"], api_key)
            frame_png = tmp / f"scene_{idx}.png"
            _prepare_video_frame(raw_bytes, sc["caption"], idx, n_scenes, frame_png)

            clip_mp4 = tmp / f"clip_{idx}.mp4"
            vf = (
                f"scale=1600:-1,"
                f"zoompan=z='min(zoom+0.0012,1.10)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames_per_scene}:s=1280x720:fps={fps},"
                f"format=yuv420p"
            )
            res = subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(frame_png), "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_mp4)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if res.returncode != 0:
                return f"Error rendering video scene {idx}: {(res.stderr or '')[-300:]}"
            clip_paths.append(clip_mp4)

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{c}'" for c in clip_paths))
        silent_mp4 = tmp / "silent.mp4"
        res_cat = subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(silent_mp4)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res_cat.returncode != 0:
            return f"Error concatenating video clips: {(res_cat.stderr or '')[-300:]}"

        narr_text = " ".join(sc["narration"].strip() for sc in storyboard if sc.get("narration", "").strip()).strip()
        audio_ok = False
        if voiceover and narr_text:
            aiff_path = tmp / "voice.aiff"
            try:
                say_res = subprocess.run(
                    ["say", "-v", Config.SAY_VOICE or "Daniel", "-o", str(aiff_path), narr_text[:600]],
                    capture_output=True,
                    timeout=30,
                )
                if say_res.returncode == 0 and aiff_path.exists() and aiff_path.stat().st_size > 0:
                    mux_res = subprocess.run(
                        [
                            ffmpeg_bin, "-y",
                            "-i", str(silent_mp4), "-i", str(aiff_path),
                            "-c:v", "copy", "-c:a", "aac", "-shortest",
                            str(out_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if mux_res.returncode == 0 and out_path.exists():
                        audio_ok = True
            except Exception:
                audio_ok = False

        if not audio_ok:
            shutil.copyfile(silent_mp4, out_path)

    return f"Saved video to {out_path}"


@tool(
    "Execute a Python script locally using Jarvis's environment (.venv) for generating/transforming files "
    "(spreadsheets .xlsx/.csv, documents .docx, JSON, charts, data processing, calculations) in 1 step. "
    "Print any saved output file paths cleanly.",
    {"code": "Self-contained Python code to execute", "description": "Optional short description of what it does"},
    dangerous=True,
    category="files",
)
def run_python(code: str, description: str = "") -> str:
    src = (code or "").strip()
    if not src:
        return "Error: empty Python code."
    cwd = str(Path(__file__).resolve().parent.parent.parent)
    if not os.path.isdir(cwd):
        cwd = str(Config.DATA_DIR)
    try:
        res = subprocess.run(
            [sys.executable, "-c", src],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired:
        return "Error: Python script timed out after 30s."
    except Exception as e:
        return f"Error running Python script: {e}"
    out = (res.stdout or "").strip()
    err = (res.stderr or "").strip()
    if res.returncode != 0:
        msg = f"Error (exit {res.returncode}):\n{err or out}".strip()
        return msg[:4000]
    combined = out or "(completed with no stdout)"
    if len(combined) > 4000:
        combined = combined[:4000].rstrip() + "\n...[truncated]"
    return combined
