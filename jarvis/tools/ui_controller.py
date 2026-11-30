"""Native in-process UI controller merged from Friday into Jarvis.

Provides:
- Fast direct desktop commands (`try_fast_command`) with 0 LLM calls.
- Parallel live UI inspection (`inspect_ui`: JXA Accessibility tree + Apple Vision OCR).
- Coordinate & text-based UI execution (`exec_actions`: click_xy, type_at, click_text, etc.).
- Universal Observe -> Plan -> Act -> Verify autonomous UI automation (`ui_automate`).
"""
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
import urllib.parse

from . import browser_dom, computer, icon_parser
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
    "new window": ("command", "n"), "find": ("command", "f"), "refresh": ("command", "r"),
    "reload": ("command", "r"), "go back": ("command", "["), "go forward": ("command", "]"),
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


def _wait_for_ui_settle(actions: list[dict], app_name: str, prev_title: str = "") -> bool:
    """Wait appropriately after UI actions so websites/apps finish loading; return True if cancelled."""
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
        return _interruptible_sleep(0.35)

    if _is_browser_app(app_name):
        if _interruptible_sleep(0.9):
            return True
        for _ in range(7):
            cur = _front_window_title()
            if cur and prev_title and cur != prev_title:
                return _interruptible_sleep(0.8)
            if _interruptible_sleep(0.25):
                return True
        return False

    return _interruptible_sleep(0.85)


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


def _jxa_elements(max_elements: int = 50) -> tuple[str, list[dict]]:
    """Query the frontmost window's Accessibility tree via JXA (bounded & timeout-safe)."""
    _enable_ax_for_front_app()
    jxa = f"""
const se = Application('System Events');
const procs = se.processes.whose({{frontmost: true}});
const out = {{window_title: '', elements: []}};
if (procs.length > 0 && procs[0].windows.length > 0) {{
  const w = procs[0].windows[0];
  try {{ out.window_title = String(w.name() || ''); }} catch (e) {{}}
  const roles = new Set(['AXTextField','AXSearchField','AXTextArea','AXComboBox','AXButton','AXLink','AXTab','AXCheckBox','AXPopUpButton','AXMenuItem']);
  const els = w.entireContents();
  const limit = Math.min(els.length, 800);
  for (let i = 0; i < limit && out.elements.length < {int(max_elements)}; i++) {{
    try {{
      const el = els[i];
      const role = String(el.role() || '');
      if (!roles.has(role)) continue;
      let label = '';
      try {{ label = String(el.title() || el.description() || el.value() || ''); }} catch (e) {{}}
      label = label.replace(/\\s+/g, ' ').trim();
      if (!label && !role.includes('Text') && role !== 'AXSearchField' && role !== 'AXComboBox') continue;
      const pos = el.position();
      const sz = el.size();
      if (!pos || !sz || sz[0] <= 0 || sz[1] <= 0) continue;
      out.elements.push({{role: role, label: label.slice(0, 60), x: Math.round(pos[0] + sz[0] / 2), y: Math.round(pos[1] + sz[1] / 2)}});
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
    max_ocr: int = 80,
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
                items.append({"text": t_raw, "x": cx, "y": cy})
            return items
        finally:
            if own_shot and path and os.path.exists(path):
                os.remove(path)
    except Exception:
        return []


def inspect_ui(max_elements: int = 50, max_ocr: int = 80, include_icons: bool = True) -> dict:
    """Inspect the active window using browser DOM first (for supported browsers), falling back to JXA AX, OCR, and icons."""
    sw, shh = screen_size()
    win_frame = _front_window_frame()
    app = front_app()
    dom_hint = ""

    if browser_dom.resolve_dom_browser(app) is not None:
        dom = browser_dom.extract_browser_dom(app, max_elements=max(max_elements, 80))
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
            f_jxa = pool.submit(_jxa_elements, max_elements)
            f_ocr = pool.submit(_vision_ocr, max_ocr, shot_path, win_frame) if shot_path else None
            if shot_path and include_icons and icon_parser.is_available():
                if win_frame:
                    wx, wy, ww, wh = win_frame
                    f_icons = pool.submit(icon_parser.detect_icons, shot_path, ww, wh, 8, wx, wy, True)
                else:
                    f_icons = pool.submit(icon_parser.detect_icons, shot_path, sw, shh, 8)
            else:
                f_icons = None
            if f_front is not None:
                app = f_front.result()
            win_title, elements = f_jxa.result()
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
    old = _sh("pbpaste")
    subprocess.run(["pbcopy"], input=clean, text=True)
    time.sleep(0.06)
    import pyautogui
    pyautogui.hotkey("command", "v")
    time.sleep(0.25)
    subprocess.run(["pbcopy"], input=old, text=True)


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
        t = act.get("type")
        try:
            if t == "open_app" and act.get("name"):
                replies.append(open_app(str(act["name"])))
            elif t == "close_app" and act.get("name"):
                replies.append(quit_app(str(act["name"])))
            elif t == "switch_app" and act.get("name"):
                n = str(act["name"])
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
                pyautogui.click(x, y)
                time.sleep(0.2)
                if act.get("clear"):
                    pyautogui.hotkey("command", "a")
                    time.sleep(0.1)
                _paste_text(str(act["text"]))
                if act.get("press_enter"):
                    time.sleep(0.15)
                    pyautogui.press("enter")
                replies.append(f"Typed at ({x}, {y}): {act['text']}")
            elif t == "press" and act.get("key"):
                k = str(act["key"]).lower()
                pyautogui.press(KEYS.get(k, k))
                replies.append(f"Pressed {k}")
            elif t == "hotkey" and isinstance(act.get("keys"), list) and act["keys"]:
                ks = [str(k).lower() for k in act["keys"]]
                pyautogui.hotkey(*ks, interval=0.05)
                replies.append(f"Pressed {'+'.join(ks)}")
            elif t == "click_xy" and act.get("x") is not None and act.get("y") is not None:
                x, y = int(act["x"]), int(act["y"])
                pyautogui.moveTo(x, y, duration=0.2)
                (pyautogui.rightClick if act.get("right") else pyautogui.doubleClick if act.get("double") else pyautogui.click)()
                replies.append(f"Clicked ({x}, {y})")
            elif t == "click_text" and act.get("text"):
                target = str(act["text"])
                pos = find_text_on_screen(target)
                if not pos:
                    problems.append(f"I can't see '{target}' on the screen")
                else:
                    pyautogui.moveTo(*pos, duration=0.2)
                    (pyautogui.rightClick if act.get("right") else pyautogui.doubleClick if act.get("double") else pyautogui.click)()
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
            executed += 1
        except Exception as e:
            problems.append(f"Action {t} failed: {e}")

    if executed == 0 and not problems:
        problems.append(
            "No valid UI action dicts were executed; pass valid action objects or call "
            "ui_automate(goal=..., target_app_or_url=...) for high-level goals."
        )

    return {
        "ok": True,
        "success": len(problems) == 0 and executed > 0,
        "problem": "; ".join(problems),
        "executed": executed,
        "front_app": front_app(),
        "reply": replies[-1] if replies else "",
        "replies": replies,
    }


def try_fast_command(user_text: str) -> str | None:
    """Execute unambiguous single-step desktop shortcuts directly with 0 LLM calls.

    Returns a short confirmation string if handled, or None to fall through to the LLM Agent.
    """
    raw = re.sub(r"[^\w\s]", " ", (user_text or "").lower())
    cmd = re.sub(r"\s+", " ", raw).strip()
    cmd = re.sub(r"^(?:please|can you|could you|hey jarvis|jarvis)\s+", "", cmd)
    cmd = re.sub(r"\s+please$", "", cmd).strip()
    if not cmd:
        return None

    import pyautogui

    if cmd in HOTKEYS:
        pyautogui.hotkey(*HOTKEYS[cmd], interval=0.05)
        return f"Done: {cmd}."

    if cmd in ("click", "left click", "double click", "right click"):
        ({"double click": pyautogui.doubleClick, "right click": pyautogui.rightClick}.get(cmd, pyautogui.click))()
        return f"Done: {cmd}."

    if m := re.fullmatch(r"scroll (up|down)", cmd):
        pyautogui.scroll(10 if m[1] == "up" else -10)
        return f"Scrolled {m[1]}."

    if m := re.fullmatch(r"(?:press|hit) (?:the )?(.+?)(?: key)?", cmd):
        k = KEYS.get(m[1])
        if k:
            pyautogui.press(k)
            return f"Pressed {m[1]}."

    if m := re.fullmatch(r"(?:turn )?(?:the )?volume (up|down)|(mute|unmute)", cmd):
        if m[2]:
            _sh("osascript", "-e", f"set volume output muted {'true' if m[2] == 'mute' else 'false'}")
            return f"Volume {m[2]}d."
        d = 10 if m[1] == "up" else -10
        _sh("osascript", "-e", f"set volume output volume ((output volume of (get volume settings)) + {d})")
        return f"Volume {m[1]}."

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


def capture_screen_jpeg(quality: int = 65, max_width: int = 640) -> tuple[bytes, int, int, int, int] | None:
    """Capture main display as scaled JPEG bytes plus (img_w, img_h, screen_w, screen_h), or None."""
    try:
        if not computer.check_screen_recording(prompt=False):
            return None
        from PIL import Image

        path = tempfile.mktemp(suffix=".png")
        try:
            res = subprocess.run(["screencapture", "-x", "-C", "-m", path], capture_output=True, timeout=3)
            if res.returncode != 0 or not os.path.isfile(path) or os.path.getsize(path) == 0:
                return None
            img = Image.open(path)
            sw, shh = screen_size()
            if max_width and sw > max_width:
                scale = max_width / float(sw)
                img_w = max_width
                img_h = max(1, round(shh * scale))
            else:
                img_w, img_h = sw, shh
            if img.size != (img_w, img_h):
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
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


def _extract_clean_search_query(goal: str, app_name: str = "") -> str:
    """Use the LLM (with safe fallback) to extract ONLY the clean search query from a UI goal."""
    from .. import llm

    g = re.sub(r"\s+", " ", (goal or "")).strip()
    if not g:
        return ""
    if not re.search(r"\b(?:search|find|type|play)\b", g, re.I):
        return ""

    sys_msg = (
        "Extract ONLY the clean search query from the user's goal.\n"
        'Output ONLY valid JSON: {"query": "..."}\n'
        "Never include UI instructions or words like 'search bar', 'search box', 'input field', "
        "'click', 'type', 'press enter', 'results for', 'first song', or any JSON/code. "
        'If there is no specific search query, return {"query": ""}.'
    )
    user_msg = f"App: {app_name or 'active'}\nGoal: {g}"
    try:
        res = llm.chat_json(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        )
        if isinstance(res, dict) and res.get("query") is not None:
            q_ai = _sanitize_typed_text(res.get("query", ""))
            return "" if _looks_like_ui_noise(q_ai) else q_ai
    except Exception:
        pass

    return _sanitize_typed_text(_regex_fallback_query(g))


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


def _build_ui_elements(ui: dict, max_items: int = 55) -> tuple[list[dict], dict[int, tuple[int, int]]]:
    """Build a compact numbered element list [{id, r, t}] plus an id -> (x, y) lookup map."""
    effective_max = max(max_items, 80) if ui.get("source") == "dom" else max_items
    compact_els: list[dict] = []
    id_map: dict[int, tuple[int, int]] = {}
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

    def _add(role_code: str, text: str, x: int, y: int) -> None:
        idx = len(compact_els) + 1
        compact_els.append({"id": idx, "r": role_code, "t": text[:60]})
        id_map[idx] = (x, y)
        coords.append((x, y))

    for el in ui.get("elements", []):
        if len(compact_els) >= effective_max:
            break
        role = str(el.get("role", ""))
        label = re.sub(r"\s+", " ", str(el.get("label", ""))).strip()
        if not label and role not in ("input", "search", "AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"):
            continue
        try:
            x, y = int(el["x"]), int(el["y"])
        except Exception:
            continue
        if not _in_app(y):
            continue
        _add(_ROLE_CODES.get(role, "ui"), label, x, y)

    for ic in ui.get("icons", []):
        if len(compact_els) >= effective_max:
            break
        label = re.sub(r"\s+", " ", str(ic.get("label", ""))).strip() or "icon"
        try:
            x, y = int(ic["x"]), int(ic["y"])
        except Exception:
            continue
        if not _in_app(y):
            continue
        if any(abs(px - x) <= 18 and abs(py - y) <= 18 for px, py in coords):
            continue
        _add("icon", label, x, y)

    for ocr in ui.get("ocr_text", []):
        if len(compact_els) >= effective_max:
            break
        txt = re.sub(r"\s+", " ", str(ocr.get("text", ""))).strip()
        if len(txt) < 2:
            continue
        try:
            x, y = int(ocr["x"]), int(ocr["y"])
        except Exception:
            continue
        if not _in_app(y):
            continue
        if any(abs(px - x) <= 20 and abs(py - y) <= 20 for px, py in coords):
            continue
        _add("txt", txt, x, y)

    return compact_els, id_map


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

    steps = max(1, min(int(max_steps), 8))
    last_app = ""
    last_win_title = ""

    decision_sys_msg = (
        "Universal macOS UI decision engine (works for any desktop app or website). Input JSON has els: [{id, r, t}].\n"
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
        "7) To play a song, podcast episode, or media row when no Play icon is visible, use {\"op\":\"dblclick\",\"id\":N} on the row (or click it to open its page and click Play on the next screen) — NEVER set done=true after only single-clicking text."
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
        "4. Put ONLY clean plain text in 'text' — never UI instructions."
    )

    def _plan_via_decision(step_num: int, use_cloud: bool) -> tuple[dict | None, bool]:
        nonlocal last_app, last_win_title
        if is_ui_cancelled():
            return None, True
        ui = inspect_ui()
        if is_ui_cancelled():
            return None, True
        last_app = str(ui.get("front_app", ""))
        win_title = str(ui.get("window_title", ""))[:60]
        last_win_title = win_title
        src = str(ui.get("source", "ax_ocr"))
        compact_els, id_map = _build_ui_elements(ui)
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
            cached_query = _extract_clean_search_query(goal, last_app or target_app)
        actions = _resolve_id_actions(raw_ops, id_map, fallback_query=cached_query) if isinstance(raw_ops, list) else []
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
        jpg, img_w, img_h, sw, shh = shot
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

        if use_cloud and llm.cloud_ready():
            if browser_dom.resolve_dom_browser(last_app) is not None:
                plan, _ = _plan_via_decision(step, use_cloud)
                if plan is None and not is_ui_cancelled():
                    plan = _plan_via_vision(step, hist_txt, use_cloud)
            else:
                plan = _plan_via_vision(step, hist_txt, use_cloud)
                if plan is None and not is_ui_cancelled():
                    plan, _ = _plan_via_decision(step, use_cloud)
        else:
            plan, has_els = _plan_via_decision(step, use_cloud)
            if plan is None and not has_els and not is_ui_cancelled():
                plan = _plan_via_vision(step, hist_txt, use_cloud)

        if is_ui_cancelled():
            return "Stopped by user."

        if not plan:
            history.append(f"Step {step}: planner returned no JSON")
            escalate_next = True
            continue

        reason = str(plan.get("reason", "")).strip()
        if plan.get("done"):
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
        history.append(f"Step {step}: {reason} -> {summary}")
        if _wait_for_ui_settle(actions, last_app, prev_title):
            return "Stopped by user."

    return f"Finished {steps} UI automation steps in {last_app}. History: " + " | ".join(history)
