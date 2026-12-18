"""Multi-engine publication-grade PDF renderer (LaTeX + Typst) with 8 structurally distinct designs."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..config import Config

_STYLE_ALIASES: dict[str, str] = {
    "academic_latex": "academic_latex",
    "academic": "academic_latex",
    "academic paper": "academic_latex",
    "academic paper (latex)": "academic_latex",
    "latex": "academic_latex",
    "paper": "academic_latex",
    "ieee": "academic_latex",
    "research": "academic_latex",
    "textbook_latex": "textbook_latex",
    "textbook": "textbook_latex",
    "lecture": "textbook_latex",
    "lecture notes": "textbook_latex",
    "lecture notes (latex)": "textbook_latex",
    "notes": "textbook_latex",
    "study": "textbook_latex",
    "guide": "textbook_latex",
    "magazine": "magazine",
    "editorial": "magazine",
    "editorial magazine": "magazine",
    "feature": "magazine",
    "blueprint": "blueprint",
    "technical": "blueprint",
    "technical blueprint": "blueprint",
    "spec": "blueprint",
    "architecture": "blueprint",
    "engineering": "blueprint",
    "executive": "executive",
    "executive brief": "executive",
    "consulting": "executive",
    "corporate": "executive",
    "brief": "executive",
    "business": "executive",
    "mckinsey": "executive",
    "minimal": "minimal",
    "swiss": "minimal",
    "swiss minimal": "minimal",
    "clean": "minimal",
    "scandinavian": "minimal",
    "vibrant": "vibrant",
    "vibrant modern": "vibrant",
    "creative": "vibrant",
    "modern": "vibrant",
    "startup": "vibrant",
    "colorful": "vibrant",
    "pitch": "vibrant",
    "dark": "dark",
    "dark mode": "dark",
    "dark_mode": "dark",
    "night": "dark",
    "developer": "dark",
    "cyber": "dark",
}


def normalize_design_style(raw: str, default: str = "vibrant") -> str:
    """Normalize a user/model design style string to one of the 8 canonical layouts."""
    key = re.sub(r"\s+", " ", str(raw or "").strip().lower())
    if not key:
        return default
    if key in _STYLE_ALIASES:
        return _STYLE_ALIASES[key]
    for alias, canonical in _STYLE_ALIASES.items():
        if alias in key:
            return canonical
    return default


def _safe_hex(val: str, default: str) -> str:
    s = (val or "").strip()
    if re.match(r"^#[0-9a-fA-F]{6}$", s):
        return s.upper()
    return default


def _find_tex_engine() -> tuple[str, str] | None:
    """Return (engine_name, full_binary_path) preferring xelatex, then pdflatex."""
    candidates = [
        ("xelatex", shutil.which("xelatex")),
        ("xelatex", "/Library/TeX/texbin/xelatex"),
        ("pdflatex", shutil.which("pdflatex")),
        ("pdflatex", "/Library/TeX/texbin/pdflatex"),
    ]
    for name, path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return name, path
    return None


def _latex_escape(text: str) -> str:
    """Escape LaTeX special characters safely so arbitrary user/LLM text never breaks compilation."""
    s = str(text or "")
    # Replace unicode symbols cleanly before ASCII escaping
    s = s.replace("\u2014", "---").replace("\u2013", "--").replace("\u2022", "\\textbullet{}")
    s = s.replace("☐", "$\\square$").replace("☑", "$\\boxtimes$")
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out: list[str] = []
    for ch in s:
        out.append(replacements.get(ch, ch))
    return "".join(out)


def _latex_rich_text(text: str) -> str:
    """Escape LaTeX special chars while preserving **bold**, *italic*, and `code`."""
    tokens = re.split(r"(\*\*[^*]+?\*\*|`[^`]+?`)", str(text or ""))
    out: list[str] = []
    for tok in tokens:
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            out.append(r"\textbf{" + _latex_escape(tok[2:-2]) + "}")
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            out.append(r"\texttt{" + _latex_escape(tok[1:-1]) + "}")
        else:
            out.append(_latex_escape(tok))
    return "".join(out)


def _typst_escape(text: str) -> str:
    """Escape Typst markup special characters safely."""
    s = str(text or "")
    for ch in ("\\", "#", "$", "@", "<", ">", "*", "_", "`", "[", "]"):
        s = s.replace(ch, "\\" + ch)
    # Prevent `//` or `/*` inside Typst content blocks from starting comments
    s = s.replace("//", r"\/\/").replace("/*", r"\/\*")
    return s


def _typst_rich_text(text: str) -> str:
    """Escape Typst special characters while preserving **bold** as #strong[...] and `code`."""
    parts = re.split(r"(\*\*[^*]+?\*\*|`[^`]+?`)", str(text or ""))
    out: list[str] = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append(f"#strong[{_typst_escape(p[2:-2])}]")
        elif p.startswith("`") and p.endswith("`") and len(p) > 2:
            out.append(f"#raw({json.dumps(p[1:-1])})")
        else:
            out.append(_typst_escape(p))
    return "".join(out)


def _build_latex_source(
    layout: str,
    doc_data: dict,
    hero_img_path: Path | None = None,
    gallery_img_paths: list[Path] | None = None,
) -> str:
    """Build a complete XeLaTeX/pdfLaTeX document for `academic_latex` or `textbook_latex`."""
    title_str = str(doc_data.get("title") or "Jarvis Document").strip()
    subtitle_str = str(doc_data.get("subtitle") or "").strip()
    exec_sum = str(doc_data.get("executive_summary") or "").strip()
    date_str = dt.datetime.now().strftime("%B %d, %Y")
    theme = doc_data.get("theme") if isinstance(doc_data.get("theme"), dict) else {}

    if layout == "academic_latex":
        c_pri = _safe_hex(str(theme.get("primary") or ""), "#1E293B").lstrip("#")
        c_acc = _safe_hex(str(theme.get("accent") or ""), "#7C2D12").lstrip("#")
        c_soft = _safe_hex(str(theme.get("soft_bg") or ""), "#FFFBEB").lstrip("#")
    else:
        c_pri = _safe_hex(str(theme.get("primary") or ""), "#0F172A").lstrip("#")
        c_acc = _safe_hex(str(theme.get("accent") or ""), "#0369A1").lstrip("#")
        c_soft = _safe_hex(str(theme.get("soft_bg") or ""), "#F0F9FF").lstrip("#")

    title_tex = _latex_escape(title_str)
    sub_tex = _latex_escape(subtitle_str)
    author_tex = _latex_escape(f"Prepared by {Config.ASSISTANT_NAME}")
    valid_gallery = [gp for gp in (gallery_img_paths or []) if gp and gp.exists()]

    lines: list[str] = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{microtype}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{tabularx}",
        r"\usepackage{enumitem}",
        r"\usepackage{xcolor}",
        r"\usepackage{tcolorbox}",
        r"\tcbuselibrary{skins,breakable}",
        r"\usepackage{fancyhdr}",
        r"\usepackage{titlesec}",
        r"\usepackage{multicol}",
        r"\usepackage[hidelinks]{hyperref}",
    ]

    if layout == "academic_latex":
        lines.append(r"\usepackage[top=18mm,bottom=20mm,left=15mm,right=15mm]{geometry}")
    else:
        lines.append(r"\usepackage[top=22mm,bottom=22mm,left=22mm,right=22mm]{geometry}")

    lines.extend([
        f"\\definecolor{{PriColor}}{{HTML}}{{{c_pri}}}",
        f"\\definecolor{{AccColor}}{{HTML}}{{{c_acc}}}",
        f"\\definecolor{{SoftBg}}{{HTML}}{{{c_soft}}}",
        r"\definecolor{MutedTxt}{HTML}{64748B}",
        r"\definecolor{BodyTxt}{HTML}{1E293B}",
        r"\color{BodyTxt}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{4pt}",
        r"\pagestyle{fancy}",
        r"\fancyhf{}",
        f"\\fancyhead[L]{{\\footnotesize\\color{{MutedTxt}} {title_tex}}}",
        f"\\fancyhead[R]{{\\footnotesize\\color{{MutedTxt}} {date_str}}}",
        f"\\fancyfoot[L]{{\\footnotesize\\color{{MutedTxt}} {author_tex}}}",
        r"\fancyfoot[R]{\footnotesize\color{MutedTxt} Page \thepage}",
        r"\renewcommand{\headrulewidth}{0.4pt}",
        r"\renewcommand{\footrulewidth}{0.4pt}",
    ])

    if layout == "academic_latex":
        lines.extend([
            r"\renewcommand{\thesection}{\Roman{section}}",
            r"\titleformat{\section}{\large\bfseries\color{PriColor}}{\thesection.}{0.6em}{}[\color{AccColor}\titlerule]",
            r"\titlespacing*{\section}{0pt}{10pt}{5pt}",
            r"\newtcolorbox{calloutbox}{enhanced,breakable,colback=SoftBg,colframe=AccColor,boxrule=0pt,leftrule=3pt,arc=2pt,left=8pt,right=8pt,top=6pt,bottom=6pt}",
        ])
    else:
        lines.extend([
            r"\titleformat{\section}{\Large\bfseries\color{PriColor}}{\colorbox{AccColor}{\color{white}\;\thesection\;}}{0.7em}{}[\vspace{2pt}\color{AccColor}\hrule height 1pt]",
            r"\titlespacing*{\section}{0pt}{14pt}{6pt}",
            r"\newtcolorbox{calloutbox}[1][Key Concept]{enhanced,breakable,colback=SoftBg,colframe=AccColor,colbacktitle=AccColor,coltitle=white,fonttitle=\bfseries\small,title=#1,boxrule=0.6pt,arc=3pt,left=8pt,right=8pt,top=6pt,bottom=6pt}",
        ])

    lines.append(r"\begin{document}")

    # Title Block
    if layout == "academic_latex":
        lines.extend([
            r"\begin{center}",
            r"{\color{PriColor}\rule{\linewidth}{1.6pt}}\\[8pt]",
            f"{{\\LARGE\\bfseries\\color{{PriColor}} {title_tex}}}\\\\[5pt]",
            (f"{{\\normalsize\\itshape\\color{{MutedTxt}} {sub_tex}}}\\\\[5pt]" if subtitle_str else ""),
            f"{{\\small\\color{{MutedTxt}} {author_tex} \\quad|\\quad {date_str}}}\\\\[6pt]",
            r"{\color{PriColor}\rule{\linewidth}{0.7pt}}",
            r"\end{center}",
            r"\vspace{4pt}",
        ])
    else:
        lines.extend([
            r"\begin{tcolorbox}[enhanced,colback=SoftBg,colframe=PriColor,boxrule=0pt,leftrule=4pt,arc=3pt,left=12pt,right=12pt,top=10pt,bottom=10pt]",
            f"{{\\footnotesize\\bfseries\\color{{AccColor}} STUDY GUIDE \\& LECTURE NOTES \\quad\\textbullet\\quad {date_str}}}\\\\[4pt]",
            f"{{\\huge\\bfseries\\color{{PriColor}} {title_tex}}}\\\\[4pt]",
            (f"{{\\large\\color{{MutedTxt}} {sub_tex}}}\\\\[4pt]" if subtitle_str else ""),
            f"{{\\small\\color{{MutedTxt}} {author_tex}}}",
            r"\end{tcolorbox}",
            r"\vspace{6pt}",
        ])

    # Hero / Gallery Images (full-width before two-column body in academic_latex)
    if hero_img_path and hero_img_path.exists():
        lines.extend([
            r"\begin{center}",
            f"\\includegraphics[width=\\linewidth,height=72mm,keepaspectratio]{{{hero_img_path.name}}}",
            r"\end{center}",
            r"\vspace{4pt}",
        ])
    if valid_gallery:
        if len(valid_gallery) == 1:
            lines.extend([
                r"\begin{center}",
                f"\\includegraphics[width=0.9\\linewidth,height=65mm,keepaspectratio]{{{valid_gallery[0].name}}}",
                r"\end{center}",
            ])
        else:
            lines.append(r"\begin{center}")
            for gp in valid_gallery[:2]:
                lines.append(f"\\includegraphics[width=0.47\\linewidth,height=48mm,keepaspectratio]{{{gp.name}}}\\hspace{{6pt}}")
            lines.append(r"\end{center}")
        lines.append(r"\vspace{4pt}")

    # Highlights / Key Metrics
    highlights = [h for h in (doc_data.get("highlights") or []) if isinstance(h, dict) and (h.get("label") or h.get("value"))][:3]
    if highlights:
        col_spec = " ".join(["X"] * len(highlights))
        lines.append(f"\\begin{{tabularx}}{{\\linewidth}}{{{col_spec}}}")
        cells = []
        for h in highlights:
            lbl = _latex_escape(str(h.get("label") or ""))
            val = _latex_escape(str(h.get("value") or ""))
            cells.append(
                f"\\fcolorbox{{AccColor!40}}{{SoftBg}}{{\\parbox{{0.92\\linewidth}}{{\\vspace{{4pt}}\\scriptsize\\color{{MutedTxt}} {lbl}\\\\[2pt]\\normalsize\\bfseries\\color{{PriColor}} {val}\\vspace{{4pt}}}}}}"
            )
        lines.append(" & ".join(cells) + r" \\")
        lines.extend([r"\end{tabularx}", r"\vspace{6pt}"])

    # Abstract / Executive Overview
    if exec_sum:
        abs_label = "Abstract" if layout == "academic_latex" else "Chapter Overview"
        lines.extend([
            r"\begin{tcolorbox}[enhanced,colback=white,colframe=PriColor,boxrule=0.7pt,arc=2pt,left=9pt,right=9pt,top=7pt,bottom=7pt]",
            f"\\textbf{{\\color{{PriColor}}{abs_label}.}} {_latex_rich_text(exec_sum)}",
            r"\end{tcolorbox}",
            r"\vspace{6pt}",
        ])

    if layout == "academic_latex":
        lines.extend([r"\setlength{\columnsep}{6mm}", r"\begin{multicols}{2}"])

    for idx, sec in enumerate(doc_data.get("sections") or [], start=1):
        if not isinstance(sec, dict):
            continue
        heading = _latex_escape(str(sec.get("heading") or f"Section {idx}").strip())
        lines.append(f"\\section{{{heading}}}")

        body = str(sec.get("body") or "").strip()
        if body:
            lines.append(_latex_rich_text(body) + "\n")

        bullets = [str(b or "").strip() for b in (sec.get("bullets") or []) if str(b or "").strip()]
        if bullets:
            lines.append(r"\begin{itemize}[leftmargin=1.2em,itemsep=2pt,topsep=3pt]")
            for b in bullets:
                lines.append(f"  \\item {_latex_rich_text(b)}")
            lines.append(r"\end{itemize}")

        checklist = [str(c or "").strip() for c in (sec.get("checklist") or []) if str(c or "").strip()]
        if checklist:
            lines.append(r"\begin{itemize}[leftmargin=1.3em,itemsep=2pt,topsep=3pt,label={$\square$}]")
            for c in checklist:
                lines.append(f"  \\item {_latex_rich_text(c)}")
            lines.append(r"\end{itemize}")

        tbl = sec.get("table")
        if isinstance(tbl, dict) and tbl.get("headers") and tbl.get("rows"):
            headers = [str(h) for h in tbl["headers"]]
            ncols = len(headers)
            col_spec = " ".join(["X"] * ncols)
            lines.extend([
                r"\vspace{4pt}",
                r"\begin{center}",
                r"\footnotesize",
                f"\\begin{{tabularx}}{{\\linewidth}}{{{col_spec}}}",
                r"\toprule",
                " & ".join(f"\\textbf{{\\color{{PriColor}}{_latex_escape(h)}}}" for h in headers) + r" \\",
                r"\midrule",
            ])
            for row in tbl["rows"]:
                if not isinstance(row, list):
                    continue
                padded = [str(x) for x in row[:ncols]] + [""] * max(0, ncols - len(row))
                lines.append(" & ".join(_latex_rich_text(v) for v in padded) + r" \\")
            lines.extend([
                r"\bottomrule",
                r"\end{tabularx}",
                r"\end{center}",
                r"\vspace{4pt}",
            ])

        callout = str(sec.get("callout") or "").strip()
        if callout:
            if layout == "textbook_latex":
                lines.append(f"\\begin{{calloutbox}}[Takeaway]\n{_latex_rich_text(callout)}\n\\end{{calloutbox}}")
            else:
                lines.append(f"\\begin{{calloutbox}}\n{_latex_rich_text(callout)}\n\\end{{calloutbox}}")

    if layout == "academic_latex":
        lines.append(r"\end{multicols}")

    lines.append(r"\end{document}")
    return "\n".join(lines)


def _compile_latex_pdf(
    out_path: Path,
    layout: str,
    doc_data: dict,
    hero_img_path: Path | None = None,
    gallery_img_paths: list[Path] | None = None,
    work_dir: Path | None = None,
) -> None:
    """Compile LaTeX source to PDF via xelatex/pdflatex."""
    found = _find_tex_engine()
    if not found:
        raise RuntimeError("No LaTeX engine (xelatex/pdflatex) found on system")
    _, tex_bin = found
    tex_src = _build_latex_source(layout, doc_data, hero_img_path=hero_img_path, gallery_img_paths=gallery_img_paths)

    def _run_in(d: Path) -> None:
        tex_file = d / "doc.tex"
        tex_file.write_text(tex_src, encoding="utf-8")
        for pass_num in range(2):
            res = subprocess.run(
                [tex_bin, "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
                cwd=str(d),
                capture_output=True,
                text=True,
                timeout=45,
            )
            if res.returncode != 0:
                tail = (res.stdout or res.stderr or "")[-800:]
                raise RuntimeError(f"LaTeX pass {pass_num + 1} failed: {tail}")
        built = d / "doc.pdf"
        if not built.is_file() or built.stat().st_size == 0:
            raise RuntimeError("LaTeX completed without producing doc.pdf")
        shutil.copyfile(built, out_path)

    if work_dir is not None:
        _run_in(work_dir)
    else:
        with tempfile.TemporaryDirectory() as tmpd:
            _run_in(Path(tmpd))


def _render_typst_pdf(
    out_path: Path,
    layout: str,
    doc_data: dict,
    hero_img_path: Path | None = None,
    gallery_img_paths: list[Path] | None = None,
    work_dir: Path | None = None,
) -> None:
    """Compile a structured document dict into 1 of 6+ structurally distinct Typst PDF layouts."""
    import typst

    title_str = str(doc_data.get("title") or "Jarvis Document").strip()
    subtitle_str = str(doc_data.get("subtitle") or "").strip()
    exec_sum = str(doc_data.get("executive_summary") or "").strip()
    date_str = dt.datetime.now().strftime("%Y-%m-%d")

    theme = doc_data.get("theme") if isinstance(doc_data.get("theme"), dict) else {}
    defaults = {
        "academic_latex": ("#1E293B", "#7C2D12", "#FFFBEB"),
        "textbook_latex": ("#0F172A", "#0369A1", "#F0F9FF"),
        "magazine": ("#1F2937", "#DC2626", "#FEF2F2"),
        "blueprint": ("#0F172A", "#0284C7", "#F0F9FF"),
        "executive": ("#0F2942", "#0D9488", "#F0FDFA"),
        "minimal": ("#111827", "#4F46E5", "#EEF2FF"),
        "vibrant": ("#1E1B4B", "#7C3AED", "#F5F3FF"),
        "dark": ("#E2E8F0", "#38BDF8", "#1E293B"),
    }.get(layout, ("#141E30", "#1D4ED8", "#EFF6FF"))

    c_pri = _safe_hex(str(theme.get("primary") or ""), defaults[0])
    c_acc = _safe_hex(str(theme.get("accent") or ""), defaults[1])
    c_soft = _safe_hex(str(theme.get("soft_bg") or ""), defaults[2])

    is_dark = layout == "dark"
    page_fill = 'rgb("#0F172A")' if is_dark else "white"
    body_txt = "#E2E8F0" if is_dark else "#334155"
    muted_txt = "#94A3B8" if is_dark else "#64748B"
    border_col = "#334155" if is_dark else "#CBD5E1"
    margin_x = "22mm" if layout == "minimal" else ("15mm" if layout == "magazine" else "18mm")
    font_spec = (
        '("Georgia", "Times New Roman", "Times")'
        if layout in ("magazine", "academic_latex")
        else '("Helvetica Neue", "Arial", "Helvetica")'
    )

    sub_esc = _typst_escape(subtitle_str)
    title_esc = _typst_escape(title_str)

    if layout == "magazine":
        header_block = f'''#block(width: 100%, fill: rgb("{c_pri}"), inset: (x: 18pt, y: 16pt))[
  #text(size: 8.5pt, weight: "bold", tracking: 1.5pt, fill: rgb("{c_acc}"))[FEATURE EDITION  •  {date_str}]
  #v(5pt)
  #text(size: 23pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10.5pt, style: "italic", fill: rgb("#CBD5E1"))[{sub_esc}]' if subtitle_str else ''}
]
#v(10pt)
'''
    elif layout == "blueprint":
        header_block = f'''#block(width: 100%, fill: rgb("#0F172A"), inset: 14pt, stroke: (left: 4pt + rgb("{c_acc}")))[
  #grid(columns: (1fr, auto),
    [#text(font: ("Menlo", "Courier New"), size: 8.5pt, fill: rgb("{c_acc}"))[SPEC \\/\\/ {Config.ASSISTANT_NAME.upper()}]],
    [#text(font: ("Menlo", "Courier New"), size: 8.5pt, fill: rgb("#94A3B8"))[REV 1.0  |  {date_str}]]
  )
  #v(6pt)
  #text(size: 19pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 9.5pt, fill: rgb("#94A3B8"))[{sub_esc}]' if subtitle_str else ''}
]
#v(10pt)
'''
    elif layout == "executive":
        header_block = f'''#grid(columns: (1fr, auto), align: (left + bottom, right + bottom),
  [
    #text(size: 8pt, weight: "bold", tracking: 1.2pt, fill: rgb("{c_acc}"))[EXECUTIVE BRIEFING]
    #v(2pt)
    #text(size: 20pt, weight: "bold", fill: rgb("{c_pri}"))[{title_esc}]
    {f'#v(3pt)\\n    #text(size: 10pt, fill: rgb("{muted_txt}"))[{sub_esc}]' if subtitle_str else ''}
  ],
  [#block(fill: rgb("{c_soft}"), inset: (x: 10pt, y: 6pt), radius: 3pt, stroke: 0.7pt + rgb("{c_acc}"))[
    #text(size: 8pt, weight: "bold", fill: rgb("{c_pri}"))[{date_str}] #linebreak()
    #text(size: 7.5pt, fill: rgb("{muted_txt}"))[{Config.ASSISTANT_NAME}]
  ]]
)
#v(6pt)
#line(length: 100%, stroke: 2pt + rgb("{c_pri}"))
#v(10pt)
'''
    elif layout == "minimal":
        header_block = f'''#text(size: 8pt, tracking: 1.4pt, fill: rgb("{muted_txt}"))[{date_str}  /  {Config.ASSISTANT_NAME.upper()}]
#v(4pt)
#text(size: 22pt, weight: "bold", fill: rgb("{c_pri}"))[{title_esc}]
{f'#v(4pt)\\n#text(size: 10.5pt, fill: rgb("{muted_txt}"))[{sub_esc}]' if subtitle_str else ''}
#v(10pt)
#line(length: 36%, stroke: 2pt + rgb("{c_acc}"))
#v(14pt)
'''
    elif layout == "dark":
        header_block = f'''#block(width: 100%, fill: rgb("#1E293B"), inset: 16pt, radius: 6pt, stroke: 1pt + rgb("{c_acc}"))[
  #text(font: ("Menlo", "Courier New"), size: 8pt, fill: rgb("{c_acc}"))[{date_str}  \\/\\/  {Config.ASSISTANT_NAME.upper()}]
  #v(5pt)
  #text(size: 20pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10pt, fill: rgb("#94A3B8"))[{sub_esc}]' if subtitle_str else ''}
]
#v(12pt)
'''
    elif layout in ("academic_latex", "textbook_latex"):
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
    else:  # vibrant
        header_block = f'''#block(width: 100%, fill: rgb("{c_pri}"), inset: 16pt, radius: 8pt)[
  #box(fill: rgb("{c_acc}"), inset: (x: 8pt, y: 3pt), radius: 10pt)[#text(size: 7.5pt, weight: "bold", fill: white)[{date_str}]]
  #v(6pt)
  #text(size: 20pt, weight: "bold", fill: white)[{title_esc}]
  {f'#v(4pt)\\n  #text(size: 10pt, fill: rgb("#E2E8F0"))[{sub_esc}]' if subtitle_str else ''}
]
#v(12pt)
'''

    page_bg_arg = f"\n  fill: {page_fill}," if is_dark else ""
    chunks: list[str] = [
        f'''#set document(title: "{title_str.replace(chr(34), "'")}")
#set page(
  paper: "a4",{page_bg_arg}
  margin: (x: {margin_x}, y: 20mm),
  header: context {{
    if counter(page).get().first() > 1 [
      #text(size: 8.5pt, fill: rgb("{muted_txt}"))[{title_esc} #h(1fr) {date_str}]
      #line(length: 100%, stroke: 0.4pt + rgb("{border_col}"))
    ]
  }},
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("{border_col}"))
    #v(2pt)
    #text(size: 8.5pt, fill: rgb("{muted_txt}"))[Prepared by {Config.ASSISTANT_NAME} #h(1fr) Page #counter(page).display("1 of 1", both: true)]
  ]
)
#set text(font: {font_spec}, size: 10pt, fill: rgb("{body_txt}"))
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
            f'#v(2pt)\n#line(length: 100%, stroke: 0.75pt + rgb("{border_col}"))\n#v(6pt)\n'
        )
        if len(valid_gallery) == 1:
            chunks.append(
                f'#block(width: 100%, clip: true, radius: 5pt, stroke: 0.6pt + rgb("{border_col}"))[#image("{valid_gallery[0].name}", width: 100%)]\n#v(10pt)\n'
            )
        else:
            img_cells = [
                f'block(width: 100%, clip: true, radius: 5pt, stroke: 0.6pt + rgb("{border_col}"))[#image("{gp.name}", width: 100%)]'
                for gp in valid_gallery[:4]
            ]
            chunks.append("#grid(columns: (1fr, 1fr), gutter: 10pt,\n  " + ",\n  ".join(img_cells) + "\n)\n#v(10pt)\n")

    highlights = [h for h in (doc_data.get("highlights") or []) if isinstance(h, dict) and (h.get("label") or h.get("value"))][:3]

    if layout in ("magazine", "executive") and exec_sum and highlights:
        hl_cards = "".join(
            f'#block(width: 100%, fill: rgb("{c_soft}"), inset: 8pt, radius: 4pt, stroke: (left: 2.5pt + rgb("{c_acc}")))['
            f'#text(size: 7.5pt, fill: rgb("{muted_txt}"))[{_typst_escape(str(h.get("label", "")))}] #linebreak() '
            f'#text(size: 10.5pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(str(h.get("value", "")))}]]\n#v(4pt)\n'
            for h in highlights
        )
        sum_head = "THE BRIEF" if layout == "executive" else "OVERVIEW"
        chunks.append(
            f'#grid(columns: (1.55fr, 1fr), gutter: 12pt,\n'
            f'  block(width: 100%, fill: rgb("{c_soft}"), inset: 11pt, radius: 4pt)['
            f'#text(size: 9pt, weight: "bold", fill: rgb("{c_acc}"))[{sum_head}] #linebreak() #v(3pt) {_typst_rich_text(exec_sum)}],\n'
            f'  block(width: 100%)[{hl_cards}]\n)\n#v(12pt)\n'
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
                        f'block(width: 100%, stroke: (top: 1pt + rgb("{c_acc}")), inset: (top: 6pt, bottom: 6pt))['
                        f'#text(size: 7.5pt, fill: rgb("{muted_txt}"))[{lbl}] #linebreak() '
                        f'#text(size: 11pt, weight: "bold", fill: rgb("{c_pri}"))[{val}]]'
                    )
                elif layout == "dark":
                    cards.append(
                        f'block(width: 100%, fill: rgb("#1E293B"), stroke: 0.7pt + rgb("{border_col}"), inset: 10pt, radius: 5pt)['
                        f'#text(size: 8pt, fill: rgb("{muted_txt}"))[{lbl}] #linebreak() '
                        f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_acc}"))[{val}]]'
                    )
                elif layout == "vibrant":
                    cards.append(
                        f'block(width: 100%, fill: rgb("{c_soft}"), stroke: (top: 3pt + rgb("{c_acc}")), inset: 10pt, radius: 6pt)['
                        f'#text(size: 8pt, fill: rgb("{muted_txt}"))[{lbl}] #linebreak() '
                        f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_pri}"))[{val}]]'
                    )
                else:
                    cards.append(
                        f'block(width: 100%, fill: rgb("#F8FAFC"), stroke: 0.7pt + rgb("#CBD5E1"), inset: 10pt, radius: 3pt)['
                        f'#text(size: 8pt, fill: rgb("{muted_txt}"))[{lbl}] #linebreak() '
                        f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_acc}"))[{val}]]'
                    )
            chunks.append(f"#grid(columns: ({cols}), gutter: 8pt,\n  " + ",\n  ".join(cards) + "\n)\n#v(10pt)\n")

        if exec_sum:
            if is_dark:
                chunks.append(
                    f'#block(width: 100%, fill: rgb("#1E293B"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 10pt, radius: 4pt)['
                    f'#text(size: 9.5pt, weight: "bold", fill: rgb("{c_acc}"))[Summary] #linebreak() #v(2pt) '
                    f'{_typst_rich_text(exec_sum)}]\n#v(10pt)\n'
                )
            elif layout == "minimal":
                chunks.append(
                    f'#block(width: 100%, inset: (left: 10pt, top: 2pt, bottom: 2pt), stroke: (left: 2pt + rgb("{c_acc}")))['
                    f'{_typst_rich_text(exec_sum)}]\n#v(12pt)\n'
                )
            else:
                chunks.append(
                    f'#block(width: 100%, fill: rgb("{c_soft}"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 10pt, radius: 3pt)['
                    f'#text(size: 9.5pt, weight: "bold", fill: rgb("{c_pri}"))[Executive Summary] #linebreak() #v(2pt) '
                    f'{_typst_rich_text(exec_sum)}]\n#v(10pt)\n'
                )

    def _render_section_content(sec: dict) -> str:
        inner: list[str] = []
        body = str(sec.get("body") or "").strip()
        if body:
            inner.append(f"{_typst_rich_text(body)}\n#v(5pt)\n")
        for b in (sec.get("bullets") or []):
            bt = str(b or "").strip()
            if bt:
                inner.append(f"- {_typst_rich_text(bt)}\n")
        if sec.get("bullets"):
            inner.append("#v(4pt)\n")
        for c in (sec.get("checklist") or []):
            ct = str(c or "").strip()
            if ct:
                inner.append(f"- ☐ {_typst_rich_text(ct)}\n")
        if sec.get("checklist"):
            inner.append("#v(4pt)\n")

        tbl = sec.get("table")
        if isinstance(tbl, dict) and tbl.get("headers") and tbl.get("rows"):
            headers = [str(h) for h in tbl["headers"]]
            ncols = len(headers)
            col_spec = ", ".join(["1fr"] * ncols)
            if is_dark:
                cell_items = [f'[#text(weight: "bold", fill: rgb("{c_acc}"), size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = '(_, row) => if row == 0 { rgb("#1E293B") } else if calc.odd(row) { rgb("#0F172A") } else { rgb("#172033") }'
                t_stroke = '0.5pt + rgb("#334155")'
            elif layout == "minimal":
                cell_items = [f'[#text(weight: "bold", fill: rgb("{c_pri}"), size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = f'(_, row) => if row == 0 {{ rgb("{c_soft}") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }}'
                t_stroke = "none"
            else:
                hdr_bg = c_acc if layout == "executive" else c_pri
                cell_items = [f'[#text(weight: "bold", fill: white, size: 9pt)[{_typst_escape(h)}]]' for h in headers]
                t_fill = f'(_, row) => if row == 0 {{ rgb("{hdr_bg}") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }}'
                t_stroke = '0.5pt + rgb("#CBD5E1")'

            for row in tbl["rows"]:
                if not isinstance(row, list):
                    continue
                padded = [str(x) for x in row[:ncols]] + [""] * max(0, ncols - len(row))
                for val in padded:
                    cell_items.append(f'[#text(size: 9pt)[{_typst_rich_text(val)}]]')
            inner.append(
                f'#v(4pt)\n#table(\n  columns: ({col_spec}),\n  inset: 6pt,\n  stroke: {t_stroke},\n'
                f'  fill: {t_fill},\n  ' + ",\n  ".join(cell_items) + "\n)\n#v(6pt)\n"
            )

        callout = str(sec.get("callout") or "").strip()
        if callout:
            if is_dark:
                inner.append(
                    f'#block(width: 100%, fill: rgb("#1E293B"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 9pt, radius: 4pt)['
                    f'#text(size: 9.5pt, fill: rgb("#E2E8F0"))[{_typst_rich_text(callout)}]]\n#v(6pt)\n'
                )
            else:
                inner.append(
                    f'#block(width: 100%, fill: rgb("{c_soft}"), stroke: (left: 3pt + rgb("{c_acc}")), inset: 9pt, radius: 3pt)['
                    f'#text(size: 9.5pt, fill: rgb("{c_pri}"))[{_typst_rich_text(callout)}]]\n#v(6pt)\n'
                )
        return "".join(inner)

    if layout == "magazine":
        chunks.append("#columns(2, gutter: 14pt)[\n")

    for idx, sec in enumerate(doc_data.get("sections") or [], start=1):
        if not isinstance(sec, dict):
            continue
        heading = str(sec.get("heading") or f"Section {idx}").strip()
        sec_content = _render_section_content(sec)

        if layout == "minimal":
            # Swiss 2-column asymmetric grid: heading on left 28%, content on right 72%
            chunks.append(
                f'#v(6pt)\n#line(length: 100%, stroke: 0.4pt + rgb("{border_col}"))\n#v(6pt)\n'
                f'#grid(columns: (28%, 1fr), gutter: 14pt,\n'
                f'  [#text(size: 8pt, weight: "bold", fill: rgb("{c_acc}"))[0{idx}] #linebreak() '
                f'#text(size: 11.5pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(heading)}]],\n'
                f'  [\n{sec_content}  ]\n)\n#v(6pt)\n'
            )
            continue

        if layout == "blueprint":
            chunks.append(
                f'#v(6pt)\n#block(width: 100%, fill: rgb("#F1F5F9"), inset: (x: 8pt, y: 5pt), stroke: (left: 3pt + rgb("{c_acc}")))['
                f'#text(font: ("Menlo", "Courier New"), size: 11pt, weight: "bold", fill: rgb("{c_pri}"))[{idx:02d} \\/\\/ {_typst_escape(heading)}]]\n#v(4pt)\n'
            )
        elif layout == "vibrant":
            chunks.append(
                f'#v(6pt)\n#box(fill: rgb("{c_acc}"), inset: (x: 7pt, y: 2.5pt), radius: 9pt)[#text(size: 8.5pt, weight: "bold", fill: white)[{idx}]] '
                f'#h(5pt) #text(size: 13pt, weight: "bold", fill: rgb("{c_pri}"))[{_typst_escape(heading)}]\n'
                f'#v(2pt)\n#line(length: 100%, stroke: 0.8pt + rgb("{c_soft}"))\n#v(4pt)\n'
            )
        elif layout == "dark":
            chunks.append(
                f'#v(6pt)\n#text(size: 13pt, weight: "bold", fill: rgb("{c_acc}"))[{idx:02d}. {_typst_escape(heading)}]\n'
                f'#v(2pt)\n#line(length: 100%, stroke: 0.6pt + rgb("{border_col}"))\n#v(4pt)\n'
            )
        elif layout == "executive":
            chunks.append(
                f'#v(6pt)\n#text(size: 12.5pt, weight: "bold", fill: rgb("{c_pri}"))[{idx}. {_typst_escape(heading)}]\n'
                f'#v(2pt)\n#line(length: 100%, stroke: 1.2pt + rgb("{c_acc}"))\n#v(5pt)\n'
            )
        else:
            chunks.append(
                f'#v(6pt)\n#text(size: 13pt, weight: "bold", fill: rgb("{c_acc}"))[{idx}. {_typst_escape(heading)}]\n'
                f'#v(2pt)\n#line(length: 100%, stroke: 0.75pt + rgb("{border_col}"))\n#v(4pt)\n'
            )
        chunks.append(sec_content)

    if layout == "magazine":
        chunks.append("]\n")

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


def fallback_doc_data(title: str, content: str, design_style: str = "") -> dict:
    """Build a structured doc_data dict from plain Markdown/text when Gemini structuring is unavailable."""
    layout = normalize_design_style(design_style)
    lines = (content or "").replace("\r\n", "\n").split("\n")
    sections: list[dict] = []
    cur: dict | None = None

    def _flush() -> None:
        if cur is not None:
            cur["body"] = "\n".join(cur["_body"]).strip()
            del cur["_body"]
            sections.append(cur)

    for ln in lines:
        s = ln.strip()
        if s.startswith("## ") or s.startswith("# "):
            _flush()
            cur = {"heading": s.lstrip("#").strip(), "_body": [], "bullets": [], "checklist": []}
        else:
            if cur is None:
                cur = {"heading": "Overview", "_body": [], "bullets": [], "checklist": []}
            if re.match(r"^[-*]\s+\[[ xX]\]\s+", s):
                cur["checklist"].append(re.sub(r"^[-*]\s+\[[ xX]\]\s+", "", s))
            elif re.match(r"^[-*•]\s+", s):
                cur["bullets"].append(re.sub(r"^[-*•]\s+", "", s))
            elif s:
                cur["_body"].append(s)
    _flush()

    if not sections:
        sections = [{"heading": "Summary", "body": (content or title or "").strip()}]

    return {
        "title": title or "Jarvis Document",
        "subtitle": "",
        "theme": {"layout": layout},
        "executive_summary": "",
        "highlights": [],
        "sections": sections,
    }


def render_pdf(
    out_path: Path,
    doc_data: dict,
    design_style: str = "",
    hero_img_path: Path | None = None,
    gallery_img_paths: list[Path] | None = None,
    work_dir: Path | None = None,
) -> str:
    """Render `doc_data` to `out_path` using LaTeX (for academic_latex/textbook_latex) or Typst.

    Returns the engine+style label used (e.g. 'latex:academic_latex' or 'typst:minimal').
    """
    theme = doc_data.get("theme") if isinstance(doc_data.get("theme"), dict) else {}
    raw_style = (design_style or "").strip() or str(theme.get("layout") or "vibrant")
    layout = normalize_design_style(raw_style)

    if layout in ("academic_latex", "textbook_latex") and _find_tex_engine() is not None:
        try:
            _compile_latex_pdf(
                out_path,
                layout,
                doc_data,
                hero_img_path=hero_img_path,
                gallery_img_paths=gallery_img_paths,
                work_dir=work_dir,
            )
            return f"latex:{layout}"
        except Exception as e:
            print(f"[pdf] LaTeX render failed for {layout} ({e}); falling back to Typst", file=sys.stderr)

    _render_typst_pdf(
        out_path,
        layout,
        doc_data,
        hero_img_path=hero_img_path,
        gallery_img_paths=gallery_img_paths,
        work_dir=work_dir,
    )
    return f"typst:{layout}"
