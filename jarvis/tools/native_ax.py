"""In-process macOS Accessibility tree reading, fast input events, and frame-hash change detection."""
from __future__ import annotations

import ctypes
import subprocess
import threading
import time

_lock = threading.Lock()
_ready = False
_cf = None
_ax = None
_ax_enabled_pids: set[int] = set()
_snapshot: dict[int, int] = {}  # ax_id -> retained AXUIElementRef
_k_true = None

_ROLES = {
    "AXTextField", "AXSearchField", "AXTextArea", "AXComboBox", "AXButton", "AXLink", "AXTab",
    "AXCheckBox", "AXPopUpButton", "AXMenuItem", "AXRow", "AXCell", "AXRadioButton", "AXDisclosureTriangle",
}
_UTF8 = 0x08000100
_vp = ctypes.c_void_p


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("w", ctypes.c_double), ("h", ctypes.c_double)]


def _init() -> bool:
    global _ready, _cf, _ax, _k_true
    if _ready:
        return True
    try:
        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ax = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")

        cf.CFStringCreateWithCString.argtypes = [_vp, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = _vp
        cf.CFRelease.argtypes = [_vp]
        cf.CFRelease.restype = None
        cf.CFRetain.argtypes = [_vp]
        cf.CFRetain.restype = _vp
        cf.CFGetTypeID.argtypes = [_vp]
        cf.CFGetTypeID.restype = ctypes.c_ulong
        cf.CFStringGetTypeID.argtypes = []
        cf.CFStringGetTypeID.restype = ctypes.c_ulong
        cf.CFArrayGetTypeID.argtypes = []
        cf.CFArrayGetTypeID.restype = ctypes.c_ulong
        cf.CFNumberGetTypeID.argtypes = []
        cf.CFNumberGetTypeID.restype = ctypes.c_ulong
        cf.CFStringGetCString.argtypes = [_vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFStringGetLength.argtypes = [_vp]
        cf.CFStringGetLength.restype = ctypes.c_long
        cf.CFArrayGetCount.argtypes = [_vp]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [_vp, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = _vp

        ax.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
        ax.AXUIElementCreateApplication.restype = _vp
        ax.AXUIElementCopyAttributeValue.argtypes = [_vp, _vp, ctypes.POINTER(_vp)]
        ax.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
        ax.AXUIElementSetAttributeValue.argtypes = [_vp, _vp, _vp]
        ax.AXUIElementSetAttributeValue.restype = ctypes.c_int32
        ax.AXUIElementPerformAction.argtypes = [_vp, _vp]
        ax.AXUIElementPerformAction.restype = ctypes.c_int32
        ax.AXUIElementSetMessagingTimeout.argtypes = [_vp, ctypes.c_float]
        ax.AXUIElementSetMessagingTimeout.restype = ctypes.c_int32
        ax.AXValueGetValue.argtypes = [_vp, ctypes.c_int, _vp]
        ax.AXValueGetValue.restype = ctypes.c_bool

        _k_true = _vp.in_dll(cf, "kCFBooleanTrue")
        _cf, _ax = cf, ax
        _ready = True
    except Exception:
        _ready = False
    return _ready


def _cfstr(s: str):
    return _cf.CFStringCreateWithCString(None, s.encode("utf-8"), _UTF8)


def _to_py_str(ref) -> str:
    if not ref:
        return ""
    try:
        if _cf.CFGetTypeID(ref) != _cf.CFStringGetTypeID():
            return ""
        n = _cf.CFStringGetLength(ref)
        buf = ctypes.create_string_buffer(n * 4 + 2)
        if _cf.CFStringGetCString(ref, buf, len(buf), _UTF8):
            return buf.value.decode("utf-8", "ignore")
    except Exception:
        pass
    return ""


def _copy_attr(el, name: str):
    """Return an owned CF object for attribute (caller must CFRelease) or None."""
    key = _cfstr(name)
    if not key:
        return None
    out = _vp()
    try:
        err = _ax.AXUIElementCopyAttributeValue(el, key, ctypes.byref(out))
    finally:
        _cf.CFRelease(key)
    if err != 0 or not out.value:
        return None
    return out.value


def _attr_str(el, name: str) -> str:
    v = _copy_attr(el, name)
    if not v:
        return ""
    try:
        return _to_py_str(v)
    finally:
        _cf.CFRelease(v)


def _attr_point_size(el) -> tuple[float, float, float, float] | None:
    pos = _copy_attr(el, "AXPosition")
    if not pos:
        return None
    size = _copy_attr(el, "AXSize")
    if not size:
        _cf.CFRelease(pos)
        return None
    try:
        p, s = _CGPoint(), _CGSize()
        if not _ax.AXValueGetValue(pos, 1, ctypes.byref(p)):
            return None
        if not _ax.AXValueGetValue(size, 2, ctypes.byref(s)):
            return None
        return p.x, p.y, s.w, s.h
    finally:
        _cf.CFRelease(pos)
        _cf.CFRelease(size)


def _children(el) -> list[int]:
    """Return retained child refs (caller must CFRelease each)."""
    arr = _copy_attr(el, "AXChildren")
    if not arr:
        return []
    out: list[int] = []
    try:
        if _cf.CFGetTypeID(arr) != _cf.CFArrayGetTypeID():
            return []
        for i in range(_cf.CFArrayGetCount(arr)):
            c = _cf.CFArrayGetValueAtIndex(arr, i)
            if c:
                out.append(_cf.CFRetain(c))
    finally:
        _cf.CFRelease(arr)
    return out


def _enable_ax(pid: int, app) -> None:
    if pid in _ax_enabled_pids:
        return
    for attr in ("AXManualAccessibility", "AXEnhancedUserInterface"):
        k = _cfstr(attr)
        if k:
            try:
                _ax.AXUIElementSetAttributeValue(app, k, _k_true)
            finally:
                _cf.CFRelease(k)
    _ax_enabled_pids.add(pid)


def _release_snapshot() -> None:
    for ref in _snapshot.values():
        if ref:
            _cf.CFRelease(ref)
    _snapshot.clear()


def get_front_ax_elements(max_elements: int = 90, timeout_sec: float = 0.35) -> tuple[str, list[dict]]:
    """Return (window_title, elements) for the frontmost app via a bounded in-process AX BFS."""
    if not _init():
        return "", []
    try:
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return "", []
        pid = int(front.processIdentifier())
        if pid <= 0:
            return "", []
    except Exception:
        return "", []

    deadline = time.monotonic() + max(0.05, timeout_sec)
    app = _ax.AXUIElementCreateApplication(pid)
    if not app:
        return "", []
    owned: list[int] = []  # refs to release at the end if not kept in snapshot
    elements: list[dict] = []
    title = ""
    with _lock:
        _release_snapshot()
        try:
            _ax.AXUIElementSetMessagingTimeout(app, 0.25)
            _enable_ax(pid, app)
            win = _copy_attr(app, "AXFocusedWindow")
            if not win:
                wins = _copy_attr(app, "AXWindows")
                if wins:
                    try:
                        if _cf.CFArrayGetCount(wins) > 0:
                            first = _cf.CFArrayGetValueAtIndex(wins, 0)
                            win = _cf.CFRetain(first) if first else None
                    finally:
                        _cf.CFRelease(wins)
            if not win:
                return "", []
            owned.append(win)
            title = _attr_str(win, "AXTitle")[:120]

            queue: list[tuple[int, int]] = [(win, 0)]
            visited = 0
            next_id = 1
            qi = 0
            while qi < len(queue) and visited < 800 and len(elements) < max_elements:
                if time.monotonic() > deadline:
                    break
                el, depth = queue[qi]
                qi += 1
                visited += 1
                role = _attr_str(el, "AXRole")
                if role in _ROLES:
                    label = ""
                    for a in ("AXTitle", "AXDescription", "AXValue", "AXHelp"):
                        label = _attr_str(el, a)
                        if label:
                            break
                    label = " ".join(label.split())[:65]
                    is_input = role in ("AXTextField", "AXSearchField", "AXTextArea", "AXComboBox")
                    if label or is_input:
                        geo = _attr_point_size(el)
                        if geo and geo[2] > 0 and geo[3] > 0:
                            x, y, w, h = geo
                            ref = _cf.CFRetain(el)
                            _snapshot[next_id] = ref
                            elements.append({
                                "role": role, "label": label,
                                "x": round(x + w / 2), "y": round(y + h / 2),
                                "w": round(w), "h": round(h), "ax_id": next_id,
                            })
                            next_id += 1
                if depth < 14:
                    for c in _children(el):
                        owned.append(c)
                        queue.append((c, depth + 1))
        except Exception:
            pass
        finally:
            for r in owned:
                _cf.CFRelease(r)
            _cf.CFRelease(app)
    return title, elements


def ax_press(ax_id: int) -> bool:
    """Pointer-independent AXPress on a previously inspected element."""
    if not _init():
        return False
    with _lock:
        ref = _snapshot.get(int(ax_id))
        if not ref:
            return False
        act = _cfstr("AXPress")
        if not act:
            return False
        try:
            return _ax.AXUIElementPerformAction(ref, act) == 0
        finally:
            _cf.CFRelease(act)


def ax_set_value(ax_id: int, text: str) -> bool:
    """Focus an element and set its AXValue without moving the mouse."""
    if not _init():
        return False
    with _lock:
        ref = _snapshot.get(int(ax_id))
        if not ref:
            return False
        k_focus, k_val, v = _cfstr("AXFocused"), _cfstr("AXValue"), _cfstr(str(text))
        try:
            if not (k_focus and k_val and v):
                return False
            _ax.AXUIElementSetAttributeValue(ref, k_focus, _k_true)
            return _ax.AXUIElementSetAttributeValue(ref, k_val, v) == 0
        finally:
            for o in (k_focus, k_val, v):
                if o:
                    _cf.CFRelease(o)


def fast_click(x: int, y: int, double: bool = False, right: bool = False) -> None:
    try:
        import Quartz

        btn = Quartz.kCGMouseButtonRight if right else Quartz.kCGMouseButtonLeft
        down_t = Quartz.kCGEventRightMouseDown if right else Quartz.kCGEventLeftMouseDown
        up_t = Quartz.kCGEventRightMouseUp if right else Quartz.kCGEventLeftMouseUp
        pt = (float(x), float(y))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, btn))
        for n in range(2 if double else 1):
            for t in (down_t, up_t):
                ev = Quartz.CGEventCreateMouseEvent(None, t, pt, btn)
                Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventClickState, n + 1)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            if double and n == 0:
                time.sleep(0.02)
    except Exception:
        import pyautogui

        (pyautogui.rightClick if right else pyautogui.doubleClick if double else pyautogui.click)(int(x), int(y))


_MAC_KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "enter": 36, "return": 36,
    "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45,
    "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50, "backspace": 51, "delete": 51,
    "esc": 53, "escape": 53, "left": 123, "right": 124, "down": 125, "up": 126,
    "pageup": 116, "pagedown": 121, "home": 115, "end": 119,
}


def fast_hotkey(keys: list[str]) -> bool:
    """Post a native Quartz keyboard event / shortcut from any thread (with real modifier key events)."""
    try:
        import Quartz

        mod_specs = {
            "command": (55, Quartz.kCGEventFlagMaskCommand),
            "cmd": (55, Quartz.kCGEventFlagMaskCommand),
            "super": (55, Quartz.kCGEventFlagMaskCommand),
            "win": (55, Quartz.kCGEventFlagMaskCommand),
            "shift": (56, Quartz.kCGEventFlagMaskShift),
            "option": (58, Quartz.kCGEventFlagMaskAlternate),
            "opt": (58, Quartz.kCGEventFlagMaskAlternate),
            "alt": (58, Quartz.kCGEventFlagMaskAlternate),
            "ctrl": (59, Quartz.kCGEventFlagMaskControl),
            "control": (59, Quartz.kCGEventFlagMaskControl),
        }
        mods: list[tuple[int, int]] = []
        main_key = ""
        for raw_k in keys:
            k = str(raw_k or "").strip().lower()
            if k in mod_specs:
                spec = mod_specs[k]
                if spec not in mods:
                    mods.append(spec)
            else:
                main_key = k
        if not main_key or main_key not in _MAC_KEYCODES:
            return False
        kc = _MAC_KEYCODES[main_key]
        flags = 0
        for mkc, mflag in mods:
            flags |= mflag
            ev = Quartz.CGEventCreateKeyboardEvent(None, mkc, True)
            Quartz.CGEventSetFlags(ev, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.01)
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, kc, down)
            Quartz.CGEventSetFlags(ev, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.012)
        cur = flags
        for mkc, mflag in reversed(mods):
            cur &= ~mflag
            ev = Quartz.CGEventCreateKeyboardEvent(None, mkc, False)
            Quartz.CGEventSetFlags(ev, cur)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.008)
        return True
    except Exception:
        return False


def fast_paste(text: str) -> None:
    """Type/paste text via clipboard + Cmd+V (works reliably in Chromium/Electron address bars and inputs)."""
    text = str(text or "")
    if not text:
        return
    old = ""
    try:
        old = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        pass
    try:
        subprocess.run(["pbcopy"], input=text, text=True, timeout=2)
        time.sleep(0.04)
        if fast_hotkey(["command", "v"]):
            time.sleep(0.18)
            return
    except Exception:
        pass
    finally:
        if old:
            try:
                subprocess.run(["pbcopy"], input=old, text=True, timeout=2)
            except Exception:
                pass


def capture_frame_hash(region: tuple[int, int, int, int] | None = None) -> bytes | None:
    """16x16 grayscale signature of the screen/region captured in-memory (no disk I/O)."""
    try:
        import Quartz

        if region:
            rect = Quartz.CGRectMake(*[float(v) for v in region])
        else:
            rect = Quartz.CGRectInfinite
        img = Quartz.CGWindowListCreateImage(
            rect, Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID, Quartz.kCGWindowImageNominalResolution
        )
        if img is None:
            return None
        cs = Quartz.CGColorSpaceCreateDeviceGray()
        ctx = Quartz.CGBitmapContextCreate(None, 16, 16, 8, 16, cs, Quartz.kCGImageAlphaNone)
        if ctx is None:
            return None
        Quartz.CGContextSetInterpolationQuality(ctx, Quartz.kCGInterpolationLow)
        Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, 16, 16), img)
        data = Quartz.CGBitmapContextGetData(ctx)
        if data is None:
            return None
        return bytes(data.as_buffer(256)) if hasattr(data, "as_buffer") else bytes(ctypes.string_at(int(data), 256))
    except Exception:
        return None


def frames_differ(h1: bytes | None, h2: bytes | None, threshold: float = 2.5) -> bool:
    if not h1 or not h2 or len(h1) != len(h2):
        return False
    return sum(abs(a - b) for a, b in zip(h1, h2)) / len(h1) > threshold
