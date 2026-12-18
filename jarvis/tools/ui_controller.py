"""Fast direct commands, live UI inspection (DOM/AX/OCR/icons), action execution, and ui_automate."""
from __future__ import annotations

import concurrent.futures
import difflib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

from .. import policy
from ..config import Config
from . import browser_dom, computer, icon_parser, native_ax, screen_watcher
from .registry import tool

_ui_cancel = threading.Event()


def cancel_ui_automation() -> None:
    """Signal any active ui_automate / exec_actions loop to stop immediately."""
    _ui_cancel.set()


def clear_ui_cancel() -> None:
    """Reset the cooperative UI automation cancel signal."""
    _ui_cancel.clear()


def is_ui_cancelled() -> bool:
    """Return True if UI automation cancellation has been requested."""
    return _ui_cancel.is_set()


def _interruptible_sleep(seconds: float) -> bool:
    """Sleep up to `seconds`, returning True immediately if UI automation was cancelled."""
    return _ui_cancel.wait(timeout=max(0.0, float(seconds)))

KEYS = {
    "enter": "enter", "return": "enter", "tab": "tab", "escape": "esc", "esc": "esc",
    "delete": "backspace", "backspace": "backspace", "space": "space",
    "up": "up", "down": "down", "left": "left", "right": "right",
    "home": "home", "end": "end", "page up": "pageup", "page down": "pagedown",
}

HOTKEYS = {
    "copy": ("command", "c"), "paste": ("command", "v"), "cut": ("command", "x"),
    "undo": ("command", "z"), "redo": ("command", "shift", "z"), "select all": ("command", "a"),
    "save": ("command", "s"), "new tab": ("command", "t"), "close tab": ("command", "w"),
    "reopen tab": ("command", "shift", "t"), "next tab": ("ctrl", "tab"),
    "previous tab": ("ctrl", "shift", "tab"), "address bar": ("command", "l"),
    "new window": ("command", "n"), "close window": ("command", "w"),
    "minimize": ("command", "m"), "minimize window": ("command", "m"),
    "hide window": ("command", "h"), "switch app": ("command", "tab"),
    "spotlight": ("command", "space"), "find": ("command", "f"),
    "refresh": ("command", "r"), "reload": ("command", "r"),
    "go back": ("command", "["), "go forward": ("command", "]"),
    "zoom in": ("command", "="), "zoom out": ("command", "-"), "reset zoom": ("command", "0"),
    "top of page": ("command", "up"), "bottom of page": ("command", "down"),
    "full screen": ("command", "ctrl", "f"),
}

_DIRECT_SITES = {
    "youtube": "https://www.youtube.com", "chatgpt": "https://chatgpt.com",
    "gmail": "https://mail.google.com", "github": "https://github.com",
    "google": "https://www.google.com", "whatsapp": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com", "reddit": "https://www.reddit.com",
    "netflix": "https://www.netflix.com", "amazon": "https://www.amazon.in",
    "linkedin": "https://www.linkedin.com", "spotify": "https://open.spotify.com",
    "wikipedia": "https://www.wikipedia.org", "twitter": "https://x.com", "x": "https://x.com",
}


def _sh(*args: str, timeout: float = 5.0) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def front_app() -> str:
    """Return the lowercased name of the currently frontmost macOS application."""
    try:
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is not None:
            name = str(front.localizedName() or "").strip().lower()
            if name:
                return name
    except Exception:
        pass
    return _sh(
        "osascript",
        "-e",
        'tell application "System Events" to get name of first application process whose frontmost is true',
        timeout=2.5,
    ).lower()


def _is_browser_app(app_name: str) -> bool:
    low = (app_name or "").strip().lower()
    if not low:
        return False
    if browser_dom.resolve_dom_browser(low) is not None:
        return True
    return any(b in low for b in ("brave", "chrome", "safari", "arc", "edge", "firefox"))


def _front_window_title() -> str:
    return _sh(
        "osascript",
        "-e",
        'tell application "System Events" to tell (first application process whose frontmost is true) to get name of front window',
        timeout=1.0,
    )[:80]


def _spotify_is_playing() -> bool | None:
    """Return True if Spotify is currently playing, False if paused/stopped, None if unknown."""
    st = _sh("osascript", "-e", 'tell application "Spotify" to get player state', timeout=0.8).lower()
    if st == "playing":
        return True
    if st in ("paused", "stopped"):
        return False
    return None


def _verify_or_dblclick_spotify(actions: list[dict], app_name: str, goal: str) -> None:
    """If a single click in Spotify aimed to play a track but Spotify stayed paused, double-click it."""
    if "spotify" not in (app_name or "").lower() or not re.search(r"\bplay\b", goal or "", re.I):
        return
    clicks = [a for a in actions if a.get("type") == "click_xy" and not a.get("double") and not a.get("right")]
    if not clicks:
        return
    last_c = clicks[-1]
    cy = int(last_c.get("y", 0))
    if not (180 <= cy <= 700):
        return
    time.sleep(0.25)
    if _spotify_is_playing() is False:
        cx = int(last_c["x"])
        _show_virtual_cursor(cx, cy, "Double-click to play")
        native_ax.fast_click(cx, cy, double=True)
        time.sleep(0.2)


def _wait_for_ui_settle(
    actions: list[dict],
    app_name: str,
    prev_title: str = "",
    before_hash: bytes | None = None,
    win_frame: tuple[int, int, int, int] | None = None,
) -> bool:
    """Wait using fast frame-delta settle detection so we proceed immediately once UI updates."""
    is_nav = False
    for a in actions:
        t = a.get("type")
        if t in ("click_xy", "click_text"):
            is_nav = True
            break
        if t == "type_at" and a.get("press_enter", True):
            is_nav = True
            break
        if t == "press" and str(a.get("key", "")).lower() in ("enter", "return"):
            is_nav = True
            break
        if t == "hotkey":
            keys_low = {str(k).lower() for k in (a.get("keys") or [])}
            if keys_low & {"t", "l", "n", "return", "enter"}:
                is_nav = True
                break

    if not is_nav:
        return _interruptible_sleep(0.15)

    max_wait = 1.2 if _is_browser_app(app_name) else 0.7
    if before_hash is not None:
        deadline = time.monotonic() + max_wait
        changed = False
        last_h = before_hash
        stable_since = 0.0
        while time.monotonic() < deadline:
            if _interruptible_sleep(0.1):
                return True
            cur_h = native_ax.capture_frame_hash(win_frame)
            if cur_h is None:
                break
            if not changed:
                if native_ax.frames_differ(before_hash, cur_h):
                    changed = True
                    last_h = cur_h
                    stable_since = time.monotonic()
            else:
                if native_ax.frames_differ(last_h, cur_h):
                    last_h = cur_h
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= 0.15:
                    return False
        return False

    return _interruptible_sleep(0.45 if _is_browser_app(app_name) else 0.35)


def screen_size() -> tuple[int, int]:
    return computer._screen_size()


def _enable_ax_for_front_app() -> None:
    """Ask Chromium/Electron apps on macOS to expose their Accessibility tree before JXA runs."""
    try:
        import ctypes
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return
        pid = int(front.processIdentifier())
        if pid <= 0:
            return

        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        as_lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")

        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        as_lib.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
        as_lib.AXUIElementCreateApplication.restype = ctypes.c_void_p
        as_lib.AXUIElementSetAttributeValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        as_lib.AXUIElementSetAttributeValue.restype = ctypes.c_int32

        k_true = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue")
        ax_app = as_lib.AXUIElementCreateApplication(pid)
        if not ax_app:
            return
        try:
            for attr in (b"AXManualAccessibility", b"AXEnhancedUserInterface"):
                cf_attr = cf.CFStringCreateWithCString(None, attr, 0x08000100)
                if cf_attr:
                    try:
                        as_lib.AXUIElementSetAttributeValue(ax_app, cf_attr, k_true)
                    finally:
                        cf.CFRelease(cf_attr)
        finally:
            cf.CFRelease(ax_app)
    except Exception:
        pass


def _jxa_elements(max_elements: int = 90) -> tuple[str, list[dict]]:
    """Query the frontmost window's Accessibility tree via JXA (bounded & timeout-safe)."""
    _enable_ax_for_front_app()
    jxa = f"""
const se = Application('System Events');
const procs = se.processes.whose({{frontmost: true}});
const out = {{window_title: '', elements: []}};
if (procs.length > 0 && procs[0].windows.length > 0) {{
  const w = procs[0].windows[0];
  try {{ out.window_title = String(w.name() || ''); }} catch (e) {{}}
  const roles = new Set(['AXTextField','AXSearchField','AXTextArea','AXComboBox','AXButton','AXLink','AXTab','AXCheckBox','AXPopUpButton','AXMenuItem','AXRow','AXCell','AXRadioButton','AXDisclosureTriangle']);
  const els = w.entireContents();
  const limit = Math.min(els.length, 1500);
  for (let i = 0; i < limit && out.elements.length < {int(max_elements)}; i++) {{
    try {{
      const el = els[i];
      const role = String(el.role() || '');
      if (!roles.has(role)) continue;
      let label = '';
      try {{ label = String(el.title() || el.description() || el.value() || el.help() || ''); }} catch (e) {{}}
      label = label.replace(/\\s+/g, ' ').trim();
      if (!label && !role.includes('Text') && role !== 'AXSearchField' && role !== 'AXComboBox') continue;
      const pos = el.position();
      const sz = el.size();
      if (!pos || !sz || sz[0] <= 0 || sz[1] <= 0) continue;
      out.elements.push({{role: role, label: label.slice(0, 65), x: Math.round(pos[0] + sz[0] / 2), y: Math.round(pos[1] + sz[1] / 2), w: Math.round(sz[0]), h: Math.round(sz[1])}});
    }} catch (e) {{}}
  }}
}}
JSON.stringify(out);
"""
    try:
        res = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", jxa],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout.strip())
            win = str(parsed.get("window_title", ""))
            els = parsed.get("elements")
            return win, els if isinstance(els, list) else []
    except Exception:
        pass
    return "", []


def _front_window_frame() -> tuple[int, int, int, int] | None:
    """Return global (x, y, w, h) points of the frontmost app's main window across all monitors."""
    try:
        import Quartz
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return None
        pid = int(front.processIdentifier())
        if pid <= 0:
            return None

        opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        wins = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
        best: tuple[int, tuple[int, int, int, int]] | None = None
        for w in wins:
            if int(w.get("kCGWindowOwnerPID", -1)) != pid:
                continue
            if int(w.get("kCGWindowLayer", 0)) != 0:
                continue
            b = w.get("kCGWindowBounds") or {}
            x, y = int(round(float(b.get("X", 0)))), int(round(float(b.get("Y", 0))))
            ww, wh = int(round(float(b.get("Width", 0)))), int(round(float(b.get("Height", 0))))
            if ww < 150 or wh < 100:
                continue
            area = ww * wh
            if best is None or area > best[0]:
                best = (area, (x, y, ww, wh))
        return best[1] if best else None
    except Exception:
        return None


def _vision_ocr(
    max_ocr: int = 120,
    screenshot_path: str | None = None,
    region: tuple[int, int, int, int] | None = None,
) -> list[dict]:
    """Run fast on-device Apple Vision OCR on a screenshot (supports multi-monitor regions)."""
    try:
        if not computer.check_screen_recording(prompt=False):
            return []
        import Vision
        from Foundation import NSURL

        own_shot = screenshot_path is None
        path = tempfile.mktemp(suffix=".png") if own_shot else screenshot_path
        try:
            if own_shot:
                args = ["screencapture", "-x"]
                if region:
                    args += ["-R", f"{region[0]},{region[1]},{region[2]},{region[3]}"]
                args.append(path)
                res = subprocess.run(args, capture_output=True, timeout=3)
                if res.returncode != 0:
                    return []
            if not path or not os.path.isfile(path) or os.path.getsize(path) == 0:
                return []
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(0)
            req.setUsesLanguageCorrection_(True)
            h = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(path), None)
            h.performRequests_error_([req], None)
            results = req.results() or []
            if region:
                rx, ry, rw, rh = region
            else:
                sw, shh = screen_size()
                rx, ry, rw, rh = 0, 0, sw, shh
            items: list[dict] = []
            for o in results[:int(max_ocr)]:
                t_raw = str(o.topCandidates_(1)[0].string())
                b = o.boundingBox()
                cx = rx + round((b.origin.x + b.size.width / 2) * rw)
                cy = ry + round((1 - (b.origin.y + b.size.height / 2)) * rh)
                items.append({
                    "text": t_raw,
                    "x": cx,
                    "y": cy,
                    "w": round(b.size.width * rw),
                    "h": round(b.size.height * rh),
                })
            return items
        finally:
            if own_shot and path and os.path.exists(path):
                os.remove(path)
    except Exception:
        return []


_INSPECT_CACHE: dict[str, object] = {"hash": None, "app": "", "ts": 0.0, "data": None}


def inspect_ui(max_elements: int = 90, max_ocr: int = 120, include_icons: bool = True) -> dict:
    """Inspect the active window using browser DOM first (for supported browsers), falling back to Native AX + cached Vision OCR."""
    sw, shh = screen_size()
    win_frame = _front_window_frame()
    app = front_app()
    dom_hint = ""

    # 0ms frame-delta cache hit when screen hasn't changed within 2.5s
    cur_hash = native_ax.capture_frame_hash(win_frame)
    now_ts = time.monotonic()
    cached_data = _INSPECT_CACHE.get("data")
    cached_hash = _INSPECT_CACHE.get("hash")
    if (
        cached_data is not None
        and _INSPECT_CACHE.get("app") == app
        and (now_ts - float(_INSPECT_CACHE.get("ts") or 0.0)) < 2.5
        and cur_hash is not None
        and isinstance(cached_hash, (bytes, bytearray))
        and not native_ax.frames_differ(cached_hash, cur_hash, threshold=1.5)
    ):
        return cached_data  # type: ignore[return-value]

    if browser_dom.resolve_dom_browser(app) is not None:
        dom = browser_dom.extract_browser_dom(app, max_elements=max(max_elements, 140))
        if dom.get("ok") and dom.get("elements"):
            return {
                "ok": True,
                "source": "dom",
                "front_app": app,
                "window_title": dom.get("window_title", ""),
                "url": dom.get("url", ""),
                "screen_size": [sw, shh],
                "window_frame": list(win_frame) if win_frame else None,
                "elements": dom["elements"],
                "icons": [],
                "ocr_text": [],
            }
        if dom.get("hint"):
            dom_hint = str(dom["hint"])
            print(f"[ui] {dom_hint}", file=sys.stderr)

    # Fast path 2: direct in-process AXUIElement tree (~15-40ms, zero subprocesses)
    win_title, ax_elements = native_ax.get_front_ax_elements(max_elements=max_elements)
    labeled_ax = sum(1 for e in ax_elements if e.get("label"))
    if len(ax_elements) >= 8 and labeled_ax >= 6:
        out = {
            "ok": True,
            "source": "native_ax",
            "front_app": app,
            "window_title": win_title,
            "screen_size": [sw, shh],
            "window_frame": list(win_frame) if win_frame else None,
            "elements": ax_elements,
            "icons": [],
            "ocr_text": [],
        }
        if dom_hint:
            out["dom_hint"] = dom_hint
        return out

    shot_path: str | None = None
    if computer.check_screen_recording(prompt=False):
        cand = tempfile.mktemp(suffix=".png")
        try:
            if win_frame:
                rx, ry, rw, rh = win_frame
                res = subprocess.run(
                    ["screencapture", "-x", "-R", f"{rx},{ry},{rw},{rh}", cand],
                    capture_output=True,
                    timeout=3,
                )
            else:
                res = subprocess.run(["screencapture", "-x", cand], capture_output=True, timeout=3)
            if (res.returncode != 0 or not os.path.isfile(cand) or os.path.getsize(cand) == 0) and win_frame:
                win_frame = None
                res = subprocess.run(["screencapture", "-x", cand], capture_output=True, timeout=3)
            if res.returncode == 0 and os.path.isfile(cand) and os.path.getsize(cand) > 0:
                shot_path = cand
            elif os.path.exists(cand):
                os.remove(cand)
        except Exception:
            if os.path.exists(cand):
                os.remove(cand)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_front = pool.submit(front_app) if not app else None
            # Skip slow JXA subprocess for browsers (exposes almost nothing beyond Vision OCR)
            f_jxa = pool.submit(_jxa_elements, max_elements) if (not ax_elements and not _is_browser_app(app)) else None
            f_ocr = pool.submit(_vision_ocr, max_ocr, shot_path, win_frame) if shot_path else None
            if shot_path and include_icons and not _is_browser_app(app) and icon_parser.is_available():
                if win_frame:
                    wx, wy, ww, wh = win_frame
                    f_icons = pool.submit(icon_parser.detect_icons, shot_path, ww, wh, 20, wx, wy, True)
                else:
                    f_icons = pool.submit(icon_parser.detect_icons, shot_path, sw, shh, 20)
            else:
                f_icons = None
            if f_front is not None:
                app = f_front.result()
            if f_jxa is not None:
                win_title, elements = f_jxa.result()
            else:
                elements = ax_elements
            ocr_items = f_ocr.result() if f_ocr else []
            icons = f_icons.result() if f_icons else []
    finally:
        if shot_path and os.path.exists(shot_path):
            os.remove(shot_path)

    out = {
        "ok": True,
        "source": "ax_ocr",
        "front_app": app,
        "window_title": win_title,
        "screen_size": [sw, shh],
        "window_frame": list(win_frame) if win_frame else None,
        "elements": elements,
        "icons": icons,
        "ocr_text": ocr_items,
    }
    if dom_hint:
        out["dom_hint"] = dom_hint
    _INSPECT_CACHE.update({"hash": cur_hash, "app": app, "ts": time.monotonic(), "data": out})
    return out


def find_text_on_screen(target: str) -> tuple[int, int] | None:
    """Fuzzy OCR match returning (x, y) screen point coordinates, or None."""
    items = _vision_ocr(max_ocr=120)
    if not items:
        return None
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()
    tn = norm(target)
    if not tn:
        return None
    t_words = tn.split()
    best: tuple[float, tuple[int, int]] | None = None
    for item in items:
        t = norm(item["text"])
        if tn in t:
            score = 1.0
        elif len(t_words) > 1 and all(w in t.split() for w in t_words):
            score = 0.9
        else:
            score = difflib.SequenceMatcher(None, tn, t).ratio()
        if score >= 0.65:
            score *= min(1, len(tn) / max(len(t), 1)) ** 0.3
            pos = (int(item["x"]), int(item["y"]))
            if not best or score > best[0]:
                best = (score, pos)
    return best[1] if best else None


_JSON_LEAK_RE = re.compile(r'"(?:op|type|actions|done|id|keys|amount)"\s*:', re.I)

_UI_QUERY_NOISE = {
    "bar", "box", "input", "input field", "search bar", "search box", "search input",
    "the search bar", "the search box", "the search input field", "field",
    "music", "song", "songs", "the song", "first", "first song", "the first song",
    "the first music", "the first result", "it", "results", "result", "press enter",
}


def _sanitize_typed_text(raw: object, fallback: str = "") -> str:
    """Ensure text to be typed or searched is clean plain text — never raw JSON, code fences, or Python dicts."""
    if isinstance(raw, dict):
        inner = raw.get("query") or raw.get("text")
        if isinstance(inner, str):
            raw = inner
        else:
            return fallback
    elif isinstance(raw, (list, tuple, set)):
        return fallback

    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s:
        return fallback

    # Strip accidental markdown code fences
    m_fence = re.match(r"^```(?:\w+)?\s*(.*?)\s*```$", s, re.DOTALL)
    if m_fence:
        s = m_fence.group(1).strip()

    # If the string is JSON or contains JSON action payload keys, unwrap 'query'/'text' or reject it
    if s.startswith(("{", "[")) or _JSON_LEAK_RE.search(s):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                cand = parsed.get("query") or parsed.get("text")
                if isinstance(cand, str) and not _JSON_LEAK_RE.search(cand):
                    s = re.sub(r"\s+", " ", cand).strip()
                else:
                    return fallback
            else:
                return fallback
        except Exception:
            return fallback

    # Strip matching outer quotes
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'", "`"):
        s = s[1:-1].strip()
    return s or fallback


def _paste_text(text: str) -> None:
    clean = _sanitize_typed_text(text)
    if not clean:
        return
    native_ax.fast_paste(clean)


def _show_virtual_cursor(x: int, y: int, label: str = "Click") -> None:
    try:
        from ..interfaces import skydive_hud

        skydive_hud.show_cursor(x, y, label)
    except Exception:
        pass


def exec_actions(actions: list[dict]) -> dict:
    """Execute a list of UI action dicts in-process."""
    import pyautogui
    from .system import open_app, quit_app

    executed = 0
    replies: list[str] = []
    problems: list[str] = []

    for act in actions:
        if is_ui_cancelled():
            problems.append("Stopped by user.")
            return {
                "ok": True,
                "success": False,
                "cancelled": True,
                "problem": "Stopped by user.",
                "executed": executed,
                "front_app": front_app(),
                "reply": "Stopped by user.",
                "replies": replies,
            }
        if not isinstance(act, dict):
            continue
        t = str(act.get("type") or act.get("action") or "").strip().lower()
        t = {"type_text": "type", "focus_app": "switch_app", "press_keys": "hotkey", "click": "click_xy"}.get(t, t)
        if Config.UI_DRY_RUN:
            print(f"[dry-run] {act}", file=sys.stderr)
            replies.append(f"[dry-run] {t}")
            executed += 1
            continue
        try:
            did_one = True
            if t == "open_app" and (act.get("name") or act.get("app_name")):
                replies.append(open_app(str(act.get("name") or act.get("app_name"))))
            elif t == "close_app" and (act.get("name") or act.get("app_name")):
                replies.append(quit_app(str(act.get("name") or act.get("app_name"))))
            elif t == "switch_app" and (act.get("name") or act.get("app_name")):
                n = str(act.get("name") or act.get("app_name"))
                subprocess.run(["osascript", "-e", f'tell application "{n}" to activate'], capture_output=True, timeout=4)
                replies.append(f"Switched to {n}")
            elif t == "open_url" and act.get("url"):
                subprocess.run(["open", str(act["url"])])
                replies.append(f"Opened {act['url']}")
            elif t == "type" and act.get("text") is not None:
                _paste_text(str(act["text"]))
                replies.append(f"Typed: {act['text']}")
            elif t == "type_at" and act.get("x") is not None and act.get("y") is not None and act.get("text") is not None:
                x, y = int(act["x"]), int(act["y"])
                _show_virtual_cursor(x, y, f"Type: {str(act['text'])[:22]}")
                ax_id = act.get("ax_id")
                used_bg = False
                if Config.UI_BACKGROUND_MODE and ax_id and not act.get("press_enter"):
                    used_bg = native_ax.ax_set_value(int(ax_id), str(act["text"]))
                if not used_bg:
                    native_ax.fast_click(x, y)
                    time.sleep(0.06)
                    if act.get("clear"):
                        pyautogui.hotkey("command", "a")
                        time.sleep(0.04)
                    _paste_text(str(act["text"]))
                    if act.get("press_enter"):
                        time.sleep(0.06)
                        pyautogui.press("enter")
                replies.append(f"Typed at ({x}, {y}): {act['text']}")
            elif t == "press" and act.get("key"):
                k = str(act["key"]).lower()
                pyautogui.press(KEYS.get(k, k))
                replies.append(f"Pressed {k}")
            elif t == "hotkey" and isinstance(act.get("keys"), list) and act["keys"]:
                ks = [str(k).lower() for k in act["keys"]]
                pyautogui.hotkey(*ks, interval=0.03)
                replies.append(f"Pressed {'+'.join(ks)}")
            elif t == "click_xy" and act.get("x") is not None and act.get("y") is not None:
                x, y = int(act["x"]), int(act["y"])
                ax_id = act.get("ax_id")
                is_right = bool(act.get("right"))
                is_double = bool(act.get("double"))
                _show_virtual_cursor(x, y, "Double-click" if is_double else "Right-click" if is_right else "Click")
                used_bg = False
                if Config.UI_BACKGROUND_MODE and ax_id and not is_right and not is_double:
                    used_bg = native_ax.ax_press(int(ax_id))
                if not used_bg:
                    native_ax.fast_click(x, y, double=is_double, right=is_right)
                replies.append(f"Clicked ({x}, {y})" + (" [bg]" if used_bg else ""))
            elif t == "click_text" and act.get("text"):
                target = str(act["text"])
                pos = find_text_on_screen(target)
                if not pos:
                    problems.append(f"I can't see '{target}' on the screen")
                else:
                    _show_virtual_cursor(pos[0], pos[1], f"Click: {target[:22]}")
                    native_ax.fast_click(pos[0], pos[1], double=bool(act.get("double")), right=bool(act.get("right")))
                    replies.append(f"Clicked {target}")
            elif t == "scroll":
                pyautogui.scroll(int(act.get("amount", -10)))
                replies.append("Scrolled")
            elif t == "volume":
                if "mute" in act:
                    _sh("osascript", "-e", f"set volume output muted {'true' if act['mute'] else 'false'}")
                else:
                    d = int(act.get("delta", 10))
                    _sh("osascript", "-e", f"set volume output volume ((output volume of (get volume settings)) + {d})")
                replies.append("Updated volume")
            elif t == "screenshot":
                p = os.path.expanduser(f"~/Desktop/shot_{int(time.time())}.png")
                pyautogui.screenshot(p)
                replies.append(f"Saved {p}")
            elif t == "wait":
                if _interruptible_sleep(min(max(float(act.get("seconds", 0.5)), 0.1), 5.0)):
                    problems.append("Stopped by user.")
                    break
                replies.append("Waited")
            elif t == "applescript" and act.get("script"):
                script = str(act["script"])
                if "do shell script" not in script.lower():
                    _sh("osascript", "-e", script, timeout=6.0)
                    replies.append("Ran AppleScript")
            else:
                did_one = False
                problems.append(f"Unknown or incomplete UI action: {t!r}")
            if did_one:
                executed += 1
        except Exception as e:
            problems.append(f"Action {t} failed: {e}")

    if executed == 0 and not problems:
        problems.append(
            "No valid UI action dicts were executed; pass valid action objects or call "
            "ui_automate(goal=..., target_app_or_url=...) for high-level goals."
        )

    if executed > 0:
        screen_watcher.invalidate()
    return {
        "ok": True,
        "success": len(problems) == 0 and executed > 0,
        "problem": "; ".join(problems),
        "executed": executed,
        "front_app": front_app(),
        "reply": replies[-1] if replies else "",
        "replies": replies,
    }


_FAST_APPS = {
    "safari": "Safari", "brave": "Brave Browser", "chrome": "Google Chrome",
    "google chrome": "Google Chrome", "arc": "Arc", "firefox": "Firefox",
    "finder": "Finder", "terminal": "Terminal", "notes": "Notes",
    "calculator": "Calculator", "calendar": "Calendar", "reminders": "Reminders",
    "spotify": "Spotify", "music": "Music", "apple music": "Music",
    "messages": "Messages", "whatsapp": "WhatsApp", "mail": "Mail",
    "settings": "System Settings", "system settings": "System Settings",
    "vscode": "Visual Studio Code", "vs code": "Visual Studio Code",
    "slack": "Slack", "discord": "Discord", "zoom": "zoom.us",
}


def try_fast_command(user_text: str) -> str | None:
    """Execute unambiguous single-step desktop shortcuts directly with 0 LLM calls (~1-5ms).

    Returns a short confirmation string if handled, or None to fall through to the LLM Agent.
    """
    raw = re.sub(r"[^\w\s]", " ", (user_text or "").lower())
    cmd = re.sub(r"\s+", " ", raw).strip()
    cmd = re.sub(r"^(?:please|can you|could you|hey jarvis|jarvis)\s+", "", cmd)
    cmd = re.sub(r"\s+please$", "", cmd).strip()
    if not cmd:
        return None
    # Never hijack multi-step commands
    if any(sep in f" {cmd} " for sep in (" and ", " then ", " search ", " play ", " send ", " type ")):
        return None

    import pyautogui

    if cmd in HOTKEYS:
        if not Config.UI_DRY_RUN:
            pyautogui.hotkey(*HOTKEYS[cmd], interval=0.03)
        return f"Done: {cmd}."

    if re.fullmatch(r"(?:open|create|make) (?:a )?new tab(?: (?:here|in this \w+))?", cmd):
        if not Config.UI_DRY_RUN:
            pyautogui.hotkey("command", "t", interval=0.03)
        return "Done: new tab."

    if re.fullmatch(r"close (?:this |the )?tab", cmd):
        if not Config.UI_DRY_RUN:
            pyautogui.hotkey("command", "w", interval=0.03)
        return "Done: close tab."

    if cmd in ("click", "left click", "double click", "right click"):
        if not Config.UI_DRY_RUN:
            ({"double click": pyautogui.doubleClick, "right click": pyautogui.rightClick}.get(cmd, pyautogui.click))()
        return f"Done: {cmd}."

    if m := re.fullmatch(r"scroll (up|down)(?: (a lot|a little|more|less))?", cmd):
        amt = 20 if m[2] in ("a lot", "more") else 5 if m[2] in ("a little", "less") else 10
        if not Config.UI_DRY_RUN:
            pyautogui.scroll(amt if m[1] == "up" else -amt)
        return f"Scrolled {m[1]}."

    if cmd in ("page up", "page down"):
        if not Config.UI_DRY_RUN:
            pyautogui.press("pageup" if cmd == "page up" else "pagedown")
        return f"Done: {cmd}."

    if m := re.fullmatch(r"(?:press|hit) (?:the )?(.+?)(?: key)?", cmd):
        k = KEYS.get(m[1])
        if k:
            if not Config.UI_DRY_RUN:
                pyautogui.press(k)
            return f"Pressed {m[1]}."

    if m := re.fullmatch(r"(?:turn )?(?:the )?volume (up|down)|(mute|unmute)", cmd):
        if m[2]:
            if not Config.UI_DRY_RUN:
                _sh("osascript", "-e", f"set volume output muted {'true' if m[2] == 'mute' else 'false'}")
            return f"Volume {m[2]}d."
        d = 10 if m[1] == "up" else -10
        if not Config.UI_DRY_RUN:
            _sh("osascript", "-e", f"set volume output volume ((output volume of (get volume settings)) + {d})")
        return f"Volume {m[1]}."

    if cmd in ("pause music", "resume music", "play pause", "next track", "next song", "previous track", "previous song"):
        if not Config.UI_DRY_RUN:
            if "next" in cmd:
                _sh("osascript", "-e", 'tell application "Spotify" to next track')
            elif "previous" in cmd:
                _sh("osascript", "-e", 'tell application "Spotify" to previous track')
            else:
                _sh("osascript", "-e", 'tell application "Spotify" to playpause')
        return f"Done: {cmd}."

    if cmd in ("take a screenshot", "screenshot", "take screenshot"):
        if not Config.UI_DRY_RUN:
            p = os.path.expanduser(f"~/Desktop/shot_{int(time.time())}.png")
            subprocess.run(["screencapture", "-x", p], check=False)
            return f"Saved screenshot to {p}."
        return "Done: screenshot."

    if m := re.fullmatch(r"(?:open|launch|switch to) ([a-z0-9 ]{2,24})", cmd):
        target = m[1].strip()
        if target in _FAST_APPS:
            if not Config.UI_DRY_RUN:
                subprocess.Popen(["open", "-a", _FAST_APPS[target]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Opened {_FAST_APPS[target]}."
        if target in _DIRECT_SITES:
            if not Config.UI_DRY_RUN:
                subprocess.Popen(["open", _DIRECT_SITES[target]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Opened {target}."

    return None


@tool(
    "Inspect the live UI of the active app on screen (uses live browser DOM with exact screen (x, y) coordinates when a browser is active, falling back to Accessibility elements + OCR).",
    {},
    category="computer",
)
def inspect_screen() -> str:
    return json.dumps(inspect_ui(), ensure_ascii=False)


@tool(
    "Verify whether a task succeeded on screen: checks if expected_app is frontmost and/or expected_text is visible via OCR.",
    {"expected_app": "Optional expected frontmost app name", "expected_text": "Optional text expected to be visible on screen"},
    category="computer",
)
def verify_screen_state(expected_app: str = "", expected_text: str = "") -> str:
    app = front_app()
    problems: list[str] = []
    if expected_app and expected_app.lower() not in app:
        problems.append(f"Expected front app '{expected_app}', but active app is '{app}'")
    if expected_text and find_text_on_screen(expected_text) is None:
        problems.append(f"Expected text '{expected_text}' not visible on screen")
    return json.dumps(
        {
            "ok": True,
            "verified": len(problems) == 0,
            "front_app": app,
            "problems": problems,
            "problem": "; ".join(problems),
        },
        ensure_ascii=False,
    )


@tool(
    "Execute a structured list of UI actions directly on the Mac: open_app(name), close_app(name), switch_app(name), "
    "open_url(url), type(text), type_at(x, y, text, press_enter, clear), press(key), hotkey(keys), "
    "click_xy(x, y, double, right), click_text(text, double, right), scroll(amount), volume(delta|mute), screenshot(), wait(seconds), applescript(script).",
    {"actions": "JSON array string (or list) of action objects"},
    category="computer",
)
def run_ui_actions(actions: str | list) -> str:
    if isinstance(actions, str):
        try:
            parsed = json.loads(actions)
        except Exception as e:
            return f"Invalid actions JSON: {e}"
    else:
        parsed = actions
    if not isinstance(parsed, list):
        return "Error: 'actions' must be a JSON array of action objects."
    return json.dumps(exec_actions(parsed), ensure_ascii=False)


def capture_screen_jpeg(quality: int = 75, max_width: int = 1280) -> tuple[bytes, int, int, int, int] | None:
    """Capture main display as scaled JPEG bytes plus (img_w, img_h, screen_w, screen_h), or None.

    Uses pure in-memory Quartz.CGWindowListCreateImage (~25ms, zero disk I/O) first,
    falling back to `screencapture` CLI only if Quartz returns None.
    """
    try:
        if not computer.check_screen_recording(prompt=False):
            return None
        from PIL import Image

        sw, shh = screen_size()
        if max_width and sw > max_width:
            scale = max_width / float(sw)
            img_w = max_width
            img_h = max(1, round(shh * scale))
        else:
            img_w, img_h = sw, shh

        # Fast path: pure in-memory Quartz capture (~25ms vs ~660ms screencapture CLI!)
        try:
            import Quartz

            img_ref = Quartz.CGWindowListCreateImage(
                Quartz.CGRectInfinite,
                Quartz.kCGWindowListOptionOnScreenOnly,
                Quartz.kCGNullWindowID,
                Quartz.kCGWindowImageNominalResolution,
            )
            if img_ref is not None:
                cw = int(Quartz.CGImageGetWidth(img_ref))
                ch = int(Quartz.CGImageGetHeight(img_ref))
                bpr = int(Quartz.CGImageGetBytesPerRow(img_ref))
                prov = Quartz.CGImageGetDataProvider(img_ref)
                raw = Quartz.CGDataProviderCopyData(prov) if prov is not None else None
                if raw is not None and cw > 0 and ch > 0:
                    img = Image.frombuffer("RGBA", (cw, ch), bytes(raw), "raw", "BGRA", bpr, 1)
                    if img.size != (img_w, img_h):
                        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
                        img = img.resize((img_w, img_h), resample)
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="JPEG", quality=quality)
                    return buf.getvalue(), img_w, img_h, sw, shh
        except Exception:
            pass

        # Fallback: screencapture CLI
        path = tempfile.mktemp(suffix=".png")
        try:
            res = subprocess.run(["screencapture", "-x", "-C", "-m", path], capture_output=True, timeout=3)
            if res.returncode != 0 or not os.path.isfile(path) or os.path.getsize(path) == 0:
                return None
            img = Image.open(path)
            if img.size != (img_w, img_h):
                resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
                img = img.resize((img_w, img_h), resample)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=quality)
            return buf.getvalue(), img_w, img_h, sw, shh
        finally:
            if os.path.exists(path):
                os.remove(path)
    except Exception:
        return None


def _scale_action_coords(actions: list[dict], img_w: int, img_h: int, sw: int, shh: int) -> list[dict]:
    """Rescale (x, y) coordinates from scaled vision image space back to macOS screen points."""
    if not actions or img_w <= 0 or img_h <= 0 or (img_w == sw and img_h == shh):
        return actions
    sx = sw / float(img_w)
    sy = shh / float(img_h)
    scaled: list[dict] = []
    for act in actions:
        item = dict(act)
        if "x" in item and "y" in item:
            try:
                nx = max(0, min(sw, round(float(item["x"]) * sx)))
                ny = max(0, min(shh, round(float(item["y"]) * sy)))
                item["x"] = nx
                item["y"] = ny
            except (TypeError, ValueError):
                pass
        scaled.append(item)
    return scaled


def _looks_like_ui_noise(q: str) -> bool:
    low = re.sub(r"\s+", " ", (q or "")).strip().lower()
    if not low or len(low) < 2 or low in _UI_QUERY_NOISE:
        return True
    if re.search(r"\b(?:search\s+(?:bar|box|input|field)|press\s+enter|at\s+the\s+top\s+of|click\s+the|play\s+button|results\s+for)\b", low):
        return True
    if low.startswith(("bar ", "box ", "input field", "results for ")):
        return True
    return False


def _regex_fallback_query(goal: str) -> str:
    g = re.sub(r"\s+", " ", (goal or "")).strip()
    # Prefer explicitly quoted query if present (e.g., type "Shreya Ghoshal")
    qm = re.search(r'(?:type|search(?:\s+for)?)\s+["\']([^"\']{2,80})["\']', g, re.I)
    if qm and not _looks_like_ui_noise(qm.group(1)):
        return qm.group(1).strip()

    # Handle "search results for <query>"
    rm = re.search(r"\bsearch\s+results\s+for\s+([^,.;]+?)(?:\s*,|\s+(?:click|and|then)\b|$)", g, re.I)
    if rm and not _looks_like_ui_noise(rm.group(1)):
        return rm.group(1).strip()

    # Handle "type <query> into/press"
    tm = re.search(r"\btype\s+(?!the\s+search\b)([^,]+?)(?:\s+(?:into|in)\s+the\s+|\s*,|\s+(?:and|then|press)\b|$)", g, re.I)
    if tm and not _looks_like_ui_noise(tm.group(1)):
        return tm.group(1).strip()

    # Handle "search [for] <query>" excluding UI words like bar/box/input/results
    sm = re.search(
        r"\bsearch\s+(?:for\s+)?(?!bar\b|box\b|input\b|field\b|results\b|the\s+search\b)(.+?)(?:\s+(?:and|then)\s+(?:play|click|open)\b|\s+in\s+(?:spotify|youtube|brave|chrome|safari)\b|,|$)",
        g,
        re.I,
    )
    if sm and not _looks_like_ui_noise(sm.group(1)):
        return sm.group(1).strip()
    return ""


_ROLE_CODES = {
    "AXButton": "btn",
    "AXTextField": "input",
    "AXSearchField": "search",
    "AXTextArea": "input",
    "AXComboBox": "input",
    "AXLink": "link",
    "AXTab": "tab",
    "AXCheckBox": "chk",
    "AXPopUpButton": "menu",
    "AXMenuItem": "menu",
    "btn": "btn",
    "link": "link",
    "input": "input",
    "search": "search",
    "tab": "tab",
    "chk": "chk",
    "menu": "menu",
    "ui": "ui",
}


def _size_bucket(w: int, h: int, role_code: str) -> str | None:
    if w <= 0 or h <= 0:
        return None
    m = max(w, h)
    if m <= 28:
        return "S"
    if m >= 40 and role_code in ("btn", "icon", "ui"):
        return "L"
    return "M"


def _build_ui_maps(
    ui: dict, max_items: int = 90
) -> tuple[list[dict], dict[int, tuple[int, int]], dict[int, int], dict[int, str]]:
    """Build compact numbered elements plus id->(x,y), id->ax_id, and id->label lookup maps."""
    effective_max = max(max_items, 130) if ui.get("source") == "dom" else max_items
    compact_els: list[dict] = []
    id_map: dict[int, tuple[int, int]] = {}
    ax_map: dict[int, int] = {}
    label_map: dict[int, str] = {}
    coords: list[tuple[int, int]] = []
    scr = ui.get("screen_size") or [0, 0]
    shh = int(scr[1]) if len(scr) >= 2 else 0
    wf = ui.get("window_frame")
    has_wf = isinstance(wf, (list, tuple)) and len(wf) == 4
    wf_y0 = int(wf[1]) if has_wf else 0
    wf_y1 = int(wf[1]) + int(wf[3]) if has_wf else 0

    def _in_app(y: int) -> bool:
        if has_wf:
            return wf_y0 <= y <= wf_y1
        if y < 32:
            return False
        if shh > 200 and y > shh - 90:
            return False
        return True

    def _add(role_code: str, text: str, x: int, y: int, w: int = 0, h: int = 0, ax_id: int | None = None) -> None:
        idx = len(compact_els) + 1
        entry: dict = {"id": idx, "r": role_code, "t": text[:65], "xy": [x, y]}
        sz = _size_bucket(w, h, role_code)
        if sz:
            entry["sz"] = sz
        compact_els.append(entry)
        id_map[idx] = (x, y)
        label_map[idx] = text[:65]
        if ax_id:
            ax_map[idx] = int(ax_id)
        coords.append((x, y))

    # Pre-index OCR & element text for horizontal row pairing with small icons
    row_texts: list[tuple[str, int, int]] = []
    for ocr in ui.get("ocr_text", []):
        txt = re.sub(r"\s+", " ", str(ocr.get("text", ""))).strip()
        if len(txt) >= 2:
            try:
                row_texts.append((txt, int(ocr["x"]), int(ocr["y"])))
            except Exception:
                pass
    for el in ui.get("elements", []):
        lbl = re.sub(r"\s+", " ", str(el.get("label", ""))).strip()
        if lbl and str(el.get("role", "")) in ("AXLink", "AXRow", "AXCell", "link", "txt"):
            try:
                row_texts.append((lbl, int(el["x"]), int(el["y"])))
            except Exception:
                pass

    def _row_context(ix: int, iy: int) -> str:
        cands: list[tuple[int, str]] = []
        for txt, tx, ty in row_texts:
            if abs(iy - ty) <= 18 and abs(tx - ix) <= 350 and tx != ix:
                # Prefer text to the right of the play icon, or close on the same row
                dist = abs(tx - ix) + (0 if tx >= ix else 120)
                cands.append((dist, txt))
        if not cands:
            return ""
        cands.sort(key=lambda item: item[0])
        return cands[0][1][:35]

    for el in ui.get("elements", []):
        if len(compact_els) >= effective_max:
            break
        role = str(el.get("role", ""))
        label = re.sub(r"\s+", " ", str(el.get("label", ""))).strip()
        if not label and role not in ("input", "search", "AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"):
            continue
        try:
            x, y = int(el["x"]), int(el["y"])
            w, h = int(el.get("w", 0) or 0), int(el.get("h", 0) or 0)
        except Exception:
            continue
        if not _in_app(y):
            continue
        rc = _ROLE_CODES.get(role, "ui")
        if rc in ("btn", "icon") and 0 < max(w, h) <= 28 and "[" not in label:
            ctx = _row_context(x, y)
            if ctx and ctx.lower() not in label.lower():
                label = f"{label} [row: {ctx}]"
        _add(rc, label, x, y, w, h, ax_id=el.get("ax_id"))

    for ic in ui.get("icons", []):
        if len(compact_els) >= effective_max:
            break
        label = re.sub(r"\s+", " ", str(ic.get("label", ""))).strip() or "icon"
        try:
            x, y = int(ic["x"]), int(ic["y"])
            w, h = int(ic.get("w", 0) or 0), int(ic.get("h", 0) or 0)
        except Exception:
            continue
        if not _in_app(y):
            continue
        if any(abs(px - x) <= 10 and abs(py - y) <= 10 for px, py in coords):
            continue
        ctx = _row_context(x, y)
        if ctx:
            label = f"{label} [row: {ctx}]"
        _add("icon", label, x, y, w, h)

    for ocr in ui.get("ocr_text", []):
        if len(compact_els) >= effective_max:
            break
        txt = re.sub(r"\s+", " ", str(ocr.get("text", ""))).strip()
        if len(txt) < 2:
            continue
        try:
            x, y = int(ocr["x"]), int(ocr["y"])
            w, h = int(ocr.get("w", 0) or 0), int(ocr.get("h", 0) or 0)
        except Exception:
            continue
        if not _in_app(y):
            continue
        if any(abs(px - x) <= 10 and abs(py - y) <= 10 for px, py in coords):
            continue
        _add("txt", txt, x, y, w, h)

    return compact_els, id_map, ax_map, label_map


def _parse_dsl_line(
    line: str,
    id_map: dict[int, tuple[int, int]],
    ax_map: dict[int, int] | None = None,
    label_map: dict[int, str] | None = None,
    fallback_query: str = "",
) -> tuple[str, dict | str | None]:
    """Parse one Freefall-style streaming DSL line into ('action'|'done'|'blocked'|'noop', payload).

    Supported syntax:
      click <id> | dblclick <id> | rclick <id>
      type <id> <text> | type_enter <id> <text>
      hotkey <k1>+<k2>[+<k3>] | press <key>
      scroll <amount> | wait <sec>
      done <reason>
    """
    raw = re.sub(r"^[\-\*\d\.\)\s]+", "", (line or "").strip())
    if not raw or raw.startswith("#"):
        return "noop", None
    # Normalize slight LLM variations like `click(3)`, `click id=3`, `type(1, "foo")`
    m_fn = re.match(r"^(click|dblclick|rclick|type|type_enter|press|scroll|wait|done)\s*\((.*)\)\s*$", raw, re.I)
    if m_fn:
        raw = f"{m_fn.group(1)} {m_fn.group(2).replace(',', ' ')}"
    parts = raw.split(None, 2)
    op = parts[0].lower().rstrip(":")
    ax_m = ax_map or {}
    lbl_m = label_map or {}

    def _parse_id(tok: str) -> int | None:
        m_id = re.search(r"\d+", tok or "")
        return int(m_id.group(0)) if m_id else None

    if op == "done":
        reason = raw[4:].strip(" :")
        return "done", reason or "completed"

    if op in ("click", "dblclick", "rclick") and len(parts) >= 2:
        eid = _parse_id(parts[1])
        if eid is None:
            return "noop", None
        pt = id_map.get(eid)
        if not pt:
            return "noop", None
        lbl = lbl_m.get(eid, "")
        blocked = policy.is_sensitive_ui_action(op, lbl)
        if blocked:
            return "blocked", blocked
        act: dict = {"type": "click_xy", "x": pt[0], "y": pt[1]}
        if op == "dblclick":
            act["double"] = True
        elif op == "rclick":
            act["right"] = True
        if eid in ax_m:
            act["ax_id"] = ax_m[eid]
        return "action", act

    if op in ("type", "type_enter", "select") and len(parts) >= 3:
        eid = _parse_id(parts[1])
        if eid is None:
            return "noop", None
        txt = _sanitize_typed_text(parts[2], fallback=fallback_query)
        if not txt:
            return "noop", None
        pt = id_map.get(eid)
        lbl = lbl_m.get(eid, "")
        if op == "type_enter":
            blocked = policy.is_sensitive_ui_action("type_enter", lbl, txt)
            if blocked:
                return "blocked", blocked
        if pt:
            act = {
                "type": "type_at",
                "x": pt[0],
                "y": pt[1],
                "text": txt,
                "press_enter": op == "type_enter",
                "select_autocomplete": op == "select",
                "clear": True,
            }
            if eid in ax_m:
                act["ax_id"] = ax_m[eid]
            return "action", act
        return "action", {"type": "type", "text": txt}

    if op == "hotkey" and len(parts) >= 2:
        combo = raw[len("hotkey"):].strip()
        keys = [k.strip().lower() for k in re.split(r"[+,\s]+", combo) if k.strip()]
        if keys:
            return "action", {"type": "hotkey", "keys": keys}
        return "noop", None

    if op == "press" and len(parts) >= 2:
        return "action", {"type": "press", "key": parts[1].strip().lower()}

    if op == "scroll" and len(parts) >= 2:
        try:
            amt = int(float(parts[1]))
        except ValueError:
            amt = -8
        return "action", {"type": "scroll", "amount": amt}

    if op == "wait" and len(parts) >= 2:
        try:
            sec = float(parts[1])
        except ValueError:
            sec = 0.5
        return "action", {"type": "wait", "seconds": sec}

    return "noop", None


def _resolve_id_actions(
    raw_actions: list[dict],
    id_map: dict[int, tuple[int, int]],
    fallback_query: str = "",
) -> list[dict]:
    """Translate compact numbered-JSON decision ops into executable exec_actions dicts."""
    resolved: list[dict] = []
    for a in raw_actions:
        if not isinstance(a, dict):
            continue
        if "type" in a:
            item = dict(a)
            if item.get("type") in ("type", "type_at"):
                cleaned = _sanitize_typed_text(item.get("text", ""), fallback=fallback_query)
                if not cleaned:
                    continue
                item["text"] = cleaned
                if item.get("type") == "type_at" and "clear" not in item:
                    item["clear"] = True
            resolved.append(item)
            continue
        op = str(a.get("op", "")).strip().lower()
        target_id = a.get("id")
        try:
            pt = id_map.get(int(target_id)) if target_id is not None else None
        except (TypeError, ValueError):
            pt = None

        if op in ("click", "dblclick", "rclick"):
            if pt:
                act: dict = {"type": "click_xy", "x": pt[0], "y": pt[1]}
                if op == "dblclick":
                    act["double"] = True
                elif op == "rclick":
                    act["right"] = True
                resolved.append(act)
            elif a.get("text"):
                act = {"type": "click_text", "text": str(a["text"])}
                if op == "dblclick":
                    act["double"] = True
                elif op == "rclick":
                    act["right"] = True
                resolved.append(act)
        elif op == "type":
            txt = _sanitize_typed_text(a.get("text", ""), fallback=fallback_query)
            if not txt:
                continue
            enter = bool(a.get("enter", True))
            if pt:
                resolved.append({"type": "type_at", "x": pt[0], "y": pt[1], "text": txt, "press_enter": enter, "clear": True})
            else:
                resolved.append({"type": "type", "text": txt})
                if enter:
                    resolved.append({"type": "press", "key": "enter"})
        elif op == "hotkey":
            resolved.append({"type": "hotkey", "keys": a.get("keys", [])})
        elif op == "press":
            resolved.append({"type": "press", "key": str(a.get("key", "enter"))})
        elif op == "scroll":
            resolved.append({"type": "scroll", "amount": int(a.get("amount", -8))})
        elif op == "wait":
            resolved.append({"type": "wait", "seconds": float(a.get("sec", a.get("seconds", 0.5)))})
    return resolved


def _browser_mentioned(text: str) -> str:
    """Return canonical browser name if explicitly mentioned in text, else empty string."""
    low = (text or "").lower()
    for pat, canonical in (
        (r"\bgoogle chrome\b|\bchrome\b", "Google Chrome"),
        (r"\bbrave browser\b|\bbrave\b", "Brave Browser"),
        (r"\bsafari\b", "Safari"),
        (r"\barc\b", "Arc"),
        (r"\bfirefox\b", "Firefox"),
        (r"\bmicrosoft edge\b|\bedge\b", "Microsoft Edge"),
    ):
        if re.search(pat, low):
            return canonical
    return ""


@tool(
    "Universal autonomous UI automation for ANY app or website: opens target_app_or_url (if provided), inspects browser DOM directly (no screenshot/OCR) or native Accessibility elements + OCR as concise numbered JSON, decides exact ID-based actions quickly, executes directly, and repeats until complete.",
    {
        "goal": "Exact user goal to accomplish inside the active app or website",
        "target_app_or_url": "Optional app name or URL to open first",
        "max_steps": "Maximum observe-act cycles (default 8)",
    },
    category="computer",
)
def ui_automate(goal: str, target_app_or_url: str = "", max_steps: int = 8) -> str:
    from .. import llm
    from .system import _active_browser, _preferred_browser, _wait_for_front_app, open_app
    from .web import open_in_browser

    if is_ui_cancelled():
        return "Stopped by user."

    history: list[str] = []
    raw_target = (target_app_or_url or "").strip()
    target_app = ""
    cached_query = ""
    _generic_browsers = {
        "browser", "web browser", "the browser", "my browser",
        "default browser", "active browser", "current browser", "new tab", "tab",
    }
    if raw_target:
        low_t = raw_target.lower()
        is_url = bool(re.match(r"^(https?://|www\.)", low_t) or re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/.*)?$", low_t))
        if is_url:
            browser = _browser_mentioned(goal) or _active_browser() or _preferred_browser()
            open_in_browser(raw_target, browser=browser)
            if browser:
                _wait_for_front_app(browser, timeout=4.0)
                target_app = browser
            if _interruptible_sleep(2.0):
                return "Stopped by user."
        elif low_t in _generic_browsers:
            browser = _browser_mentioned(goal) or _active_browser() or _preferred_browser() or "Safari"
            open_app(browser)
            _wait_for_front_app(browser, timeout=4.0)
            target_app = browser
            if _interruptible_sleep(0.8):
                return "Stopped by user."
        else:
            open_app(raw_target)
            _wait_for_front_app(raw_target, timeout=4.0)
            target_app = raw_target
            if _interruptible_sleep(0.8):
                return "Stopped by user."

    steps = max(1, min(int(max_steps), 12))
    last_app = ""
    last_win_title = ""

    decision_sys_msg = (
        "Universal macOS UI decision engine (works for any desktop app or website). Input JSON has els: [{id, r, t, xy, sz}].\n"
        'Output ONLY valid JSON: {"done": false, "r": "short reason", "a": [...]}\n'
        "Ops:\n"
        '- {"op":"click","id":N} (click buttons, links, tabs, filters, Play/Submit icons)\n'
        '- {"op":"dblclick","id":N} (double-click to open/play a list item, file, or media row)\n'
        '- {"op":"rclick","id":N} (right-click)\n'
        '- {"op":"type","id":N,"text":"clean query","enter":true} (click input, clear, type plain text, Enter)\n'
        '- {"op":"hotkey","keys":["command","k"]} | {"op":"press","key":"enter"}\n'
        '- {"op":"scroll","amount":-8} | {"op":"wait","sec":0.5}\n'
        "Rules:\n"
        "1) For any search/input op, put ONLY the clean plain-text query or text in 'text' — never UI instructions or JSON.\n"
        "2) If a search bar is not visible in an app, try a universal shortcut (e.g. ['command','k'], ['command','f'], or ['command','l'] in browsers).\n"
        "3) If the goal asks to open a new tab in a browser, emit {\"op\":\"hotkey\",\"keys\":[\"command\",\"t\"]} first, then type the query or URL.\n"
        "4) NEVER click or re-type into a search bar once matching results are already displayed.\n"
        "5) Set done=true ONLY when the live UI clearly shows the goal is completed. Batch 1-3 deterministic sequential ops on visible elements in ONE step (e.g. click input + type + click Submit, or hotkey + type + Enter) instead of spending extra cycles, but stop the batch right after any click/navigation that opens a new page or tab.\n"
        "6) Once hist shows you already executed the final action of the goal (e.g. clicked Play, Submit, Send, or opened the target item) with no error, IMMEDIATELY set done=true and emit [] — NEVER wait repeatedly or click Create/New/Open/Blank or the same toggle button a second time while a page or new tab is still loading.\n"
        "7) To play a song, podcast episode, or media row when no Play icon is visible, use {\"op\":\"dblclick\",\"id\":N} on the row (or click it to open its page and click Play on the next screen) — NEVER set done=true after only single-clicking text.\n"
        "8) SMALL vs LARGE BUTTONS (Spotify/Apple Music/YouTube): NEVER click a Large play button (sz='L' or label with 'Large'/'playlist/header'/'Top result') when asked to play a SPECIFIC song/track — that plays the whole artist/playlist! Instead, find the specific song in the Songs list (check xy and [row: ...] context) and click its Small play button (sz='S') OR use {\"op\":\"dblclick\",\"id\":N} directly on that song's title text."
    )

    vision_sys_msg = (
        "You are a universal macOS UI automation planner controlling ANY app or website directly.\n"
        "Look at the current UI screenshot and output ONLY valid JSON:\n"
        '{"done": true/false, "reason": "short explanation", "actions": [...]}\n\n'
        "Available action objects:\n"
        '- {"type": "click_xy", "x": 120, "y": 45, "double": false, "right": false}\n'
        '- {"type": "type_at", "x": 120, "y": 45, "text": "clean query", "press_enter": true, "clear": true}\n'
        '- {"type": "click_text", "text": "exact visible label", "double": false, "right": false}\n'
        '- {"type": "type", "text": "text to type"}\n'
        '- {"type": "press", "key": "enter|tab|esc|space|backspace|up|down|left|right"}\n'
        '- {"type": "hotkey", "keys": ["command", "k"]}\n'
        '- {"type": "scroll", "amount": -8}\n'
        '- {"type": "wait", "seconds": 1.0}\n\n'
        "Rules:\n"
        "1. Set done=true ONLY when the live screen clearly shows the goal has already been completed.\n"
        "2. NEVER spend a step only clicking an input box — ALWAYS use type_at(x, y, '<clean query>', press_enter=true, clear=true).\n"
        "3. Click action/play/submit buttons directly or double-click (`double: true`) list/media/file rows when opening or playing items.\n"
        "4. Put ONLY clean plain text in 'text' — never UI instructions.\n"
        "5. SMALL vs LARGE PLAY BUTTONS: When asked to play a SPECIFIC song/track (not a playlist or artist), NEVER click the large circular Play button on a Top Result/Artist/Playlist card — instead click the small play icon in that exact song's row or double-click (`double: true`) the song title row in the Songs list."
    )

    stream_sys_msg = (
        "Fast macOS UI agent. Emit ONLY 1-3 terse action lines (NO JSON, NO prose, NO markdown).\n"
        "Commands (one per line):\n"
        "click <id> | dblclick <id> | rclick <id>\n"
        "type <id> <plain text> | type_enter <id> <plain text> | select <id> <plain text>\n"
        "hotkey command+k | press enter | press down | scroll -8 | wait 0.4\n"
        "done <short reason>\n"
        "Rules:\n"
        "1) Output ONLY plain text after type/type_enter/select (never UI words). Use `select <id> <text>` for autocomplete inputs (like Google Flights/Maps) to type and pick the top dropdown suggestion in ONE step!\n"
        "2) NEVER spend a step only clicking an input box — use `type <id> <text>`, `type_enter <id> <text>`, or `select <id> <text>` directly.\n"
        "3) Stop after any navigation that opens a new page or tab.\n"
        "4) If hist shows the final action succeeded, output: done <reason>.\n"
        "5) SPOTIFY/MUSIC: To play a specific song/track, ALWAYS use `dblclick <id>` on the song's TITLE text row in the upper/middle Songs list — NEVER click icons near the bottom player bar and NEVER click a large (sz=L) playlist/artist play button.\n"
        "6) If no search bar is visible, use hotkey command+k or command+l (in browsers)."
    )

    last_win_frame: tuple[int, int, int, int] | None = None

    def _run_streaming_step(step_num: int, use_cloud: bool) -> tuple[str, str, list[dict], dict | None]:
        """Freefall-style streaming line-by-line execution. Returns (status, message, executed_actions, ui)."""
        nonlocal last_app, last_win_title, last_win_frame, cached_query
        if is_ui_cancelled():
            return "cancelled", "Stopped by user.", [], None
        ui = screen_watcher.get_cached_ui() if step_num == 1 else None
        if ui is not None:
            print(f"[ui-stream] step=1/{steps} 0ms cache hit ({ui.get('front_app')}, {ui.get('source')})", file=sys.stderr)
        else:
            ui = inspect_ui(max_elements=50, max_ocr=60)
        if is_ui_cancelled():
            return "cancelled", "Stopped by user.", [], ui
        last_app = str(ui.get("front_app", ""))
        win_title = str(ui.get("window_title", ""))[:60]
        last_win_title = win_title
        wf = ui.get("window_frame")
        last_win_frame = tuple(int(v) for v in wf) if isinstance(wf, (list, tuple)) and len(wf) == 4 else None
        src = str(ui.get("source", "ax_ocr"))
        compact_els, id_map, ax_map, label_map = _build_ui_maps(ui, max_items=48)
        if not compact_els:
            return "no_els", "", [], ui
        if not cached_query:
            cached_query = _sanitize_typed_text(_regex_fallback_query(goal))
        el_lines = [
            f"{e['id']}:{e['r']}{('[' + e['sz'] + ']') if e.get('sz') else ''} {e['t'][:42]}"
            for e in compact_els
        ]
        user_payload = (
            f"App:{last_app} Win:{win_title}"
            + (f" URL:{str(ui['url'])[:80]}" if ui.get("url") else "")
            + f"\nGoal:{goal}\nStep:{step_num}/{steps}\n"
            + (f"Hist:{' ; '.join(history[-2:])}\n" if history else "")
            + "Els:\n" + "\n".join(el_lines)
        )
        executed_acts: list[dict] = []
        done_reason = ""
        blocked_reason = ""
        skipped_dup = False
        raw_lines: list[str] = []
        for line in llm.chat_stream_lines(
            [{"role": "system", "content": stream_sys_msg}, {"role": "user", "content": user_payload}],
            prefer_cloud=use_cloud,
            cancel_event=_ui_cancel,
        ):
            if is_ui_cancelled():
                return "cancelled", "Stopped by user.", executed_acts, ui
            raw_lines.append(line)
            kind, payload = _parse_dsl_line(line, id_map, ax_map, label_map, fallback_query=cached_query)
            if kind == "done":
                done_reason = str(payload or goal)
                break
            if kind == "blocked":
                blocked_reason = str(payload or "Blocked sensitive UI action")
                break
            if kind == "action" and isinstance(payload, dict):
                if real_actions_done > 0 and _is_duplicate_click(payload, last_win_title):
                    skipped_dup = True
                    continue
                res = exec_actions([payload])
                if res.get("cancelled") or is_ui_cancelled():
                    return "cancelled", "Stopped by user.", executed_acts, ui
                if payload.get("select_autocomplete"):
                    if _interruptible_sleep(0.4):
                        return "cancelled", "Stopped by user.", executed_acts, ui
                    exec_actions([
                        {"type": "press", "key": "down"},
                        {"type": "wait", "seconds": 0.08},
                        {"type": "press", "key": "enter"},
                    ])
                executed_acts.append(payload)
                print(
                    f"[ui-stream] step={step_num}/{steps} app={last_app} src={src} -> {line} | {res.get('reply') or res.get('problem')}",
                    file=sys.stderr,
                )
                # Batch up to 3 actions per step; only break early on actual page/tab navigation
                is_nav = (
                    (payload.get("type") == "type_at" and payload.get("press_enter"))
                    or (payload.get("type") == "press" and str(payload.get("key", "")).lower() in ("enter", "return"))
                    or (payload.get("type") == "hotkey" and bool({"t", "l", "w", "n"} & {str(k).lower() for k in (payload.get("keys") or [])}))
                )
                if is_nav or len(executed_acts) >= 3:
                    break
        if blocked_reason:
            return "blocked", blocked_reason, executed_acts, ui
        if done_reason:
            # Verify Spotify actually started playing if the goal asks to play music
            if "spotify" in last_app and re.search(r"\bplay\b", goal, re.I):
                if _spotify_is_playing() is False:
                    return "acted", "Spotify is still paused; double-click the song title row to start playback", executed_acts, ui
            return "done", done_reason, executed_acts, ui
        if executed_acts:
            return "acted", f"Executed {len(executed_acts)} streamed action(s)", executed_acts, ui
        if skipped_dup:
            return "dup", "Skipped duplicate click on unchanged screen", [], ui
        if raw_lines:
            print(f"[ui-stream] step={step_num}/{steps} unparsed: {raw_lines[:3]}", file=sys.stderr)
        return "empty", "", [], ui

    def _plan_via_decision(step_num: int, use_cloud: bool, cached_ui: dict | None = None) -> tuple[dict | None, bool]:
        nonlocal last_app, last_win_title, last_win_frame
        if is_ui_cancelled():
            return None, True
        ui = cached_ui if cached_ui is not None else inspect_ui(max_elements=55, max_ocr=65)
        if is_ui_cancelled():
            return None, True
        last_app = str(ui.get("front_app", ""))
        win_title = str(ui.get("window_title", ""))[:60]
        last_win_title = win_title
        wf = ui.get("window_frame")
        last_win_frame = tuple(int(v) for v in wf) if isinstance(wf, (list, tuple)) and len(wf) == 4 else None
        src = str(ui.get("source", "ax_ocr"))
        compact_els, id_map, ax_map, _ = _build_ui_maps(ui, max_items=55)
        if not compact_els:
            return None, False
        payload = {
            "app": last_app,
            "win": win_title,
            "goal": goal,
            "step": f"{step_num}/{steps}",
            "hist": history[-3:],
            "els": compact_els,
        }
        if ui.get("url"):
            payload["url"] = str(ui["url"])[:120]
        plan = llm.chat_json(
            [{"role": "system", "content": decision_sys_msg}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            prefer_cloud=use_cloud,
        )
        if is_ui_cancelled() or not plan:
            return None, True
        raw_ops = plan.get("a") if isinstance(plan.get("a"), list) else plan.get("actions")
        nonlocal cached_query
        if isinstance(raw_ops, list) and any(isinstance(op, dict) and op.get("op") == "type" for op in raw_ops) and not cached_query:
            cached_query = _sanitize_typed_text(_regex_fallback_query(goal))
        actions = _resolve_id_actions(raw_ops, id_map, fallback_query=cached_query) if isinstance(raw_ops, list) else []
        for raw_op, act in zip(raw_ops or [], actions):
            if isinstance(raw_op, dict) and raw_op.get("id") is not None:
                try:
                    eid = int(raw_op["id"])
                    if eid in ax_map:
                        act["ax_id"] = ax_map[eid]
                except (TypeError, ValueError):
                    pass
        reason = str(plan.get("r") or plan.get("reason") or "").strip()
        icon_preview = [e["t"] for e in compact_els if e["r"] == "icon"][:6]
        print(
            f"[ui] step={step_num}/{steps} app={last_app} src={src} els={len(compact_els)} "
            f"icons={icon_preview} -> {reason} | {actions}",
            file=sys.stderr,
        )
        return {
            "done": bool(plan.get("done")),
            "reason": reason,
            "actions": actions,
        }, True

    def _plan_via_vision(step_num: int, hist_txt: str, use_cloud: bool) -> dict | None:
        nonlocal last_app, last_win_title
        shot = capture_screen_jpeg()
        if shot is None:
            return None
        jpg, _, _, sw, shh = shot
        last_app = front_app()
        last_win_title = _front_window_title()
        vision_user_msg = (
            f"Goal: {goal}\n"
            f"Step: {step_num}/{steps}\n"
            f"Active app: {last_app}\n"
            "Coordinates: return x and y normalized to 0..1000 (origin top-left; 0=left/top, 1000=right/bottom).\n"
            f"Previous steps:\n{hist_txt}"
        )
        res = llm.chat_vision_json(jpg, vision_sys_msg, vision_user_msg, mime="image/jpeg", prefer_cloud=use_cloud)
        if res and isinstance(res.get("actions"), list):
            res = dict(res)
            res["actions"] = _scale_action_coords(
                [a for a in res["actions"] if isinstance(a, dict)],
                1000,
                1000,
                sw,
                shh,
            )
        return res

    def _action_sig(act: dict) -> str | None:
        t = act.get("type")
        if t == "click_xy" and "x" in act and "y" in act:
            return f"click:{round(int(act['x']) / 12)}:{round(int(act['y']) / 12)}:{bool(act.get('double'))}:{bool(act.get('right'))}"
        if t == "type_at" and act.get("text") is not None:
            return f"type:{str(act['text']).strip().lower()}"
        return None

    executed_sigs: set[str] = set()
    executed_clicks: list[tuple[int, int, str]] = []
    real_actions_done = 0
    repeated_wait_used = False
    escalate_next = False

    def _is_duplicate_click(act: dict, cur_title: str) -> bool:
        if act.get("type") != "click_xy":
            return False
        sig = _action_sig(act)
        if sig and sig in executed_sigs:
            return True
        if "x" in act and "y" in act:
            ax, ay = int(act["x"]), int(act["y"])
            for px, py, ptitle in executed_clicks:
                if ptitle == cur_title and abs(ax - px) <= 28 and abs(ay - py) <= 28:
                    return True
        return False

    for step in range(1, steps + 1):
        if is_ui_cancelled():
            return "Stopped by user."
        hist_txt = "\n".join(history[-4:]) or "(none yet)"
        use_cloud = escalate_next
        escalate_next = False
        plan: dict | None = None

        # Fast path: Freefall-style streaming line-by-line execution
        cached_step_ui: dict | None = None
        if Config.UI_STREAM_ACTIONS:
            before_h = native_ax.capture_frame_hash(last_win_frame)
            prev_t = last_win_title or _front_window_title()
            st_status, st_msg, st_acts, cached_step_ui = _run_streaming_step(step, use_cloud=llm.cloud_ready())
            if st_status == "cancelled" or is_ui_cancelled():
                return "Stopped by user."
            if st_status == "blocked":
                return f"Safety pause in {last_app}: {st_msg}. Ask the user to confirm before proceeding."
            if st_status == "done":
                return f"Completed in {last_app}: {st_msg or goal}"
            if st_status == "dup":
                if not repeated_wait_used:
                    repeated_wait_used = True
                    if _interruptible_sleep(0.8):
                        return "Stopped by user."
                    continue
                return f"Completed in {last_app}: {goal}"
            if st_status == "acted":
                repeated_wait_used = False
                for a in st_acts:
                    if a.get("type") != "wait":
                        real_actions_done += 1
                    if a.get("type") == "click_xy" and "x" in a and "y" in a:
                        executed_clicks.append((int(a["x"]), int(a["y"]), prev_t))
                    sig = _action_sig(a)
                    if sig:
                        executed_sigs.add(sig)
                history.append(f"Step {step}: {st_msg}")
                _verify_or_dblclick_spotify(st_acts, last_app, goal)
                if _wait_for_ui_settle(st_acts, last_app, prev_t, before_hash=before_h, win_frame=last_win_frame):
                    return "Stopped by user."
                continue

        if use_cloud and llm.cloud_ready():
            if browser_dom.resolve_dom_browser(last_app) is not None:
                plan, _ = _plan_via_decision(step, use_cloud, cached_ui=cached_step_ui)
                if plan is None and not is_ui_cancelled():
                    plan = _plan_via_vision(step, hist_txt, use_cloud)
            else:
                plan = _plan_via_vision(step, hist_txt, use_cloud)
                if plan is None and not is_ui_cancelled():
                    plan, _ = _plan_via_decision(step, use_cloud, cached_ui=cached_step_ui)
        else:
            plan, has_els = _plan_via_decision(step, use_cloud, cached_ui=cached_step_ui)
            if plan is None and not has_els and not is_ui_cancelled():
                plan = _plan_via_vision(step, hist_txt, use_cloud)

        if is_ui_cancelled():
            return "Stopped by user."

        if not plan:
            if not computer.check_screen_recording(prompt=False):
                return (
                    "Permission required: Jarvis.app does not have macOS Screen Recording / Accessibility permission. "
                    "Enable Jarvis in System Settings -> Privacy & Security -> Screen Recording, Accessibility, and Input Monitoring, then restart Jarvis."
                )
            history.append(f"Step {step}: planner returned no JSON")
            escalate_next = True
            continue

        reason = str(plan.get("reason", "")).strip()
        if plan.get("done"):
            if "spotify" in last_app and re.search(r"\bplay\b", goal, re.I) and _spotify_is_playing() is False:
                history.append(f"Step {step}: Spotify is still paused — must double-click a song row to play")
                continue
            return f"Completed in {last_app}: {reason or goal}"

        raw_actions = plan.get("actions") if isinstance(plan.get("actions"), list) else []
        actions = [a for a in raw_actions if isinstance(a, dict)]
        if not actions:
            history.append(f"Step {step}: invalid or empty actions ({reason})")
            escalate_next = True
            continue

        if real_actions_done > 0 and all(a.get("type") == "wait" for a in actions):
            return f"Completed in {last_app}: {reason or goal}"

        if real_actions_done > 0 and all(a.get("type") == "click_xy" for a in actions):
            if all(_is_duplicate_click(a, last_win_title) for a in actions):
                if not repeated_wait_used:
                    repeated_wait_used = True
                    history.append(f"Step {step}: skipped duplicate click on same screen; waiting for page/tab to load")
                    if _interruptible_sleep(2.2):
                        return "Stopped by user."
                    continue
                return f"Completed in {last_app}: {reason or goal}"

        if target_app:
            cur_front = front_app()
            t_low = target_app.replace(".app", "").lower()
            if t_low not in cur_front:
                open_app(target_app)
                _wait_for_front_app(target_app, timeout=2.0)
                if _interruptible_sleep(0.25):
                    return "Stopped by user."
                last_app = front_app()

        if is_ui_cancelled():
            return "Stopped by user."

        prev_title = last_win_title or _front_window_title()
        before_hash = native_ax.capture_frame_hash(last_win_frame)
        act_res = exec_actions(actions)
        if act_res.get("cancelled") or is_ui_cancelled():
            return "Stopped by user."
        if act_res.get("problem"):
            escalate_next = True
        else:
            repeated_wait_used = False
            for a in actions:
                if a.get("type") != "wait":
                    real_actions_done += 1
                if a.get("type") == "click_xy" and "x" in a and "y" in a:
                    executed_clicks.append((int(a["x"]), int(a["y"]), prev_title))
                sig = _action_sig(a)
                if sig:
                    executed_sigs.add(sig)
        summary = act_res.get("problem") or act_res.get("reply") or "ok"
        _verify_or_dblclick_spotify(actions, last_app, goal)
        history.append(f"Step {step}: {reason} -> {summary}")
        if _wait_for_ui_settle(actions, last_app, prev_title, before_hash=before_hash, win_frame=last_win_frame):
            return "Stopped by user."

    return f"Finished {steps} UI automation steps in {last_app}. History: " + " | ".join(history)
