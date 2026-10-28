"""Computer-use tools: see the screen (vision + on-device OCR), click, type, press keys, scroll, move mouse.

Coordinates are always in macOS screen *points* (what pyautogui uses), not Retina pixels.
"""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
import time

from .. import llm
from .mac import osascript, q
from .registry import tool


def check_accessibility(prompt: bool = True) -> bool:
    """Check if process has macOS Accessibility trust."""
    try:
        import ctypes
        app_services = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
        trusted = bool(app_services.AXIsProcessTrusted())
        if not trusted and prompt:
            try:
                osascript('tell application "System Events" to get name of first process')
            except Exception:
                pass
            subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"])
        return trusted
    except Exception:
        return True


def check_screen_recording(prompt: bool = True) -> bool:
    """Check if process has macOS Screen Recording permission."""
    try:
        import Quartz
        trusted = bool(Quartz.CGPreflightScreenCaptureAccess())
        if not trusted and prompt:
            Quartz.CGRequestScreenCaptureAccess()
            subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"])
        return trusted
    except Exception:
        return True


@tool("Check and request macOS system permissions for Screen Recording and Accessibility (mouse/keyboard control). Opens System Settings if needed.",
      {}, category="computer")
def request_permissions() -> str:
    acc = check_accessibility(prompt=True)
    screen = check_screen_recording(prompt=True)
    status = []
    status.append(f"Accessibility (Clicking & Typing): {'GRANTED' if acc else 'NEEDS PERMISSION (System Settings opened)'}")
    status.append(f"Screen Recording (Look at Screen & OCR): {'GRANTED' if screen else 'NEEDS PERMISSION (System Settings opened)'}")
    if not acc or not screen:
        status.append("\nPlease toggle ON the switch for Terminal (or your terminal app) in System Settings.")
    else:
        status.append("\nAll screen, clicking, and typing permissions are fully granted!")
    return "\n".join(status)


def _screen_size() -> tuple[int, int]:
    import pyautogui
    w, h = pyautogui.size()
    return int(w), int(h)


def _capture() -> tuple[str, bytes]:
    """Capture main display, downscale to point-resolution. Returns (path, png bytes)."""
    from PIL import Image
    path = tempfile.mktemp(suffix=".png")
    try:
        res = subprocess.run(["screencapture", "-x", "-C", "-m", path], capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
            check_screen_recording(prompt=True)
            raise RuntimeError(
                "Screen capture failed. macOS requires Screen Recording permission for your Terminal.\n"
                "System Settings has been opened to Privacy & Security -> Screen Recording. Please toggle it ON."
            )
    except Exception as e:
        if "Screen Recording permission" in str(e):
            raise
        check_screen_recording(prompt=True)
        raise RuntimeError(
            f"Screen capture error ({e}). Please ensure Screen Recording permission is granted in System Settings."
        ) from e

    img = Image.open(path)
    w, h = _screen_size()
    if img.size != (w, h):
        img = img.resize((w, h))
    img.save(path)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=80)
    return path, buf.getvalue()


def _ocr(path: str) -> list[dict]:
    """On-device text recognition via Apple's Vision framework, with screen coordinates."""
    import Vision
    from Foundation import NSURL
    w, h = _screen_size()
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(path), None)
    handler.performRequests_error_([req], None)
    out = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)[0]
        bb = obs.boundingBox()  # normalised, origin bottom-left
        cx = (bb.origin.x + bb.size.width / 2) * w
        cy = (1 - (bb.origin.y + bb.size.height / 2)) * h
        out.append({"text": str(cand.string()), "x": round(cx), "y": round(cy)})
    return out


@tool("Look at the screen: takes a screenshot and asks the vision model a question about it "
      "(e.g. 'what's on screen?', 'read the latest WhatsApp messages', 'where is the Send button? give x,y').",
      {"question": "What you want to know about the screen"}, category="computer")
def look_at_screen(question: str = "Describe what is on the screen in detail.") -> str:
    _, jpg = _capture()
    w, h = _screen_size()
    prompt = (f"{question}\n\nThe screenshot is {w}x{h} points. If you mention UI elements to click, "
              f"give their approximate centre coordinates as (x, y) in this {w}x{h} space.")
    return llm.ask_about_image(jpg, prompt, mime="image/jpeg")


@tool("Read all visible text on screen with exact click coordinates (fast on-device OCR, no LLM call).",
      {"contains": "Optional filter: only return text containing this"}, category="computer")
def read_screen_text(contains: str = "") -> str:
    path, _ = _capture()
    items = _ocr(path)
    if contains:
        items = [i for i in items if contains.lower() in i["text"].lower()]
    return "\n".join(f"{i['text']}  @({i['x']},{i['y']})" for i in items) or "No text found."


@tool("Find visible text on screen via OCR and click it (most reliable way to click buttons/links/menu labels).",
      {"text": "The visible text to click", "occurrence": "Which match if several (1 = first)", "double": "Double click"},
      category="computer")
def click_text(text: str, occurrence: int = 1, double: bool = False) -> str:
    import pyautogui
    path, _ = _capture()
    items = _ocr(path)
    exact = [i for i in items if i["text"].strip().lower() == text.lower()]
    matches = exact or [i for i in items if text.lower() in i["text"].lower()]
    if not matches:
        return f"Text '{text}' not found on screen."
    idx = max(0, min(int(occurrence) - 1, len(matches) - 1))
    m = matches[idx]
    if double:
        pyautogui.doubleClick(m["x"], m["y"])
    else:
        pyautogui.click(m["x"], m["y"])
    return f"Clicked '{m['text']}' at ({m['x']},{m['y']})."


@tool("Click the mouse at screen coordinates (points).",
      {"x": "X coordinate", "y": "Y coordinate", "button": "left | right", "clicks": "1 or 2"}, category="computer")
def mouse_click(x: int, y: int, button: str = "left", clicks: int = 1) -> str:
    import pyautogui
    x_i, y_i = int(x), int(y)
    pyautogui.click(x_i, y_i, clicks=int(clicks), button=str(button).lower(), interval=0.1)
    return f"Clicked {button} at ({x_i},{y_i})."


@tool("Move the mouse cursor to screen coordinates (points).",
      {"x": "X coordinate", "y": "Y coordinate"}, category="computer")
def mouse_move(x: int, y: int) -> str:
    import pyautogui
    x_i, y_i = int(x), int(y)
    pyautogui.moveTo(x_i, y_i, duration=0.2)
    return f"Moved mouse to ({x_i},{y_i})."


@tool("Drag the mouse from (x1, y1) to (x2, y2).",
      {"x1": "Start X", "y1": "Start Y", "x2": "End X", "y2": "End Y"}, category="computer")
def mouse_drag(x1: int, y1: int, x2: int, y2: int) -> str:
    import pyautogui
    pyautogui.moveTo(int(x1), int(y1))
    pyautogui.dragTo(int(x2), int(y2), duration=0.5, button="left")
    return f"Dragged mouse from ({x1},{y1}) to ({x2},{y2})."


@tool("Type text into the currently focused field (supports any unicode/emoji).",
      {"text": "Text to type", "press_enter": "Press Return afterwards"}, category="computer")
def type_text(text: str, press_enter: bool = False) -> str:
    from .messaging import _key, _paste
    _paste(str(text))
    if press_enter:
        time.sleep(0.2)
        _key(36)
    return f"Typed: {text}"


@tool("Press a keyboard shortcut, e.g. ['command','t'], ['command','shift','4'], ['enter'], ['esc'], ['tab'].",
      {"keys": "List of keys pressed together or key combination string like 'command+c'"}, category="computer")
def press_keys(keys: list[str] | str) -> str:
    import pyautogui
    if isinstance(keys, str):
        if "+" in keys:
            raw = [k.strip() for k in keys.split("+")]
        elif "," in keys:
            raw = [k.strip() for k in keys.split(",")]
        else:
            raw = [keys.strip()]
    else:
        raw = list(keys)
    mapping = {
        "cmd": "command",
        "ctrl": "ctrl",
        "control": "ctrl",
        "opt": "option",
        "alt": "option",
        "return": "enter",
    }
    ks = [mapping.get(k.lower(), k.lower()) for k in raw]
    pyautogui.hotkey(*ks, interval=0.05)
    return f"Pressed {'+'.join(ks)}."


@tool("Scroll the mouse wheel at the current position (or at x,y).",
      {"amount": "Positive = up, negative = down (try 5-15)", "x": "Optional X", "y": "Optional Y"}, category="computer")
def scroll(amount: int, x: int = -1, y: int = -1) -> str:
    import pyautogui
    x_i, y_i = int(x), int(y)
    if x_i >= 0 and y_i >= 0:
        pyautogui.moveTo(x_i, y_i)
    pyautogui.scroll(int(amount))
    return f"Scrolled {amount}."


@tool("Click a menu-bar item of an app, e.g. app='Safari', menu='File', item='New Private Window'.",
      {"app": "App process name", "menu": "Top menu name", "item": "Menu item name"}, category="computer")
def click_menu_item(app: str, menu: str, item: str) -> str:
    osascript(f'tell application {q(app)} to activate')
    time.sleep(0.4)
    osascript(f'tell application "System Events" to tell process {q(app)} to click menu item {q(item)} of menu {q(menu)} of menu bar 1')
    return f"Clicked {menu} > {item} in {app}."


@tool("Save a screenshot to a file (default Desktop).", {"path": "Where to save"}, category="computer")
def save_screenshot(path: str = "~/Desktop/jarvis_screenshot.png") -> str:
    from pathlib import Path
    p = Path(path).expanduser()
    subprocess.run(["screencapture", "-x", str(p)], check=True)
    return f"Saved screenshot to {p}"


@tool("Wait for a number of seconds (e.g. for an app or page to load).", {"seconds": "Seconds"}, category="computer")
def wait(seconds: float = 2) -> str:
    time.sleep(min(float(seconds), 60))
    return f"Waited {seconds}s."
