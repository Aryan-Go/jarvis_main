"""Background Screen Watcher (Skydive-style 0ms screen perception).

Change-driven cache of the active window's UI elements; re-inspects only when the
frontmost app or 16x16 frame hash changes.
"""
from __future__ import annotations

import threading
import time

from ..config import Config
from . import native_ax

_lock = threading.Lock()
_running = False
_thread: threading.Thread | None = None

_cached_ui: dict | None = None
_cached_app: str = ""
_cached_hash: bytes | None = None
_cached_at: float = 0.0
_last_seen_app: str = ""
_last_seen_hash: bytes | None = None


def invalidate() -> None:
    """Clear cached UI immediately after an action modifies the screen."""
    global _cached_ui, _cached_at, _last_seen_hash
    with _lock:
        _cached_ui = None
        _cached_at = 0.0
        _last_seen_hash = None


def get_cached_ui(max_age: float = 2.5) -> dict | None:
    """Return a fresh cached UI snapshot for the current frontmost app in <1ms, or None."""
    from . import ui_controller

    with _lock:
        ui = _cached_ui
        app = _cached_app
        ts = _cached_at
    if ui is None or (time.monotonic() - ts) > max_age:
        return None
    cur_app = ui_controller.front_app()
    if cur_app != app:
        return None
    return ui


def _loop() -> None:
    global _cached_ui, _cached_app, _cached_hash, _cached_at, _last_seen_app, _last_seen_hash
    from . import ui_controller

    while True:
        with _lock:
            if not _running:
                return
        try:
            app = ui_controller.front_app()
            if not app or app in ("jarvis", "python", "python3"):
                time.sleep(0.5)
                continue
            cur_hash = native_ax.capture_frame_hash()
            with _lock:
                app_changed = app != _last_seen_app
                frame_changed = (
                    cur_hash is not None
                    and (_last_seen_hash is None or native_ax.frames_differ(_last_seen_hash, cur_hash, threshold=2.0))
                )
                stale = (time.monotonic() - _cached_at) > 4.0
            if app_changed or frame_changed or stale:
                ui = ui_controller.inspect_ui(max_elements=50, max_ocr=60, include_icons=True)
                with _lock:
                    _cached_ui = ui
                    _cached_app = app
                    _cached_hash = cur_hash
                    _cached_at = time.monotonic()
                    _last_seen_app = app
                    _last_seen_hash = cur_hash
        except Exception:
            pass
        time.sleep(0.45)


def start() -> bool:
    """Start the background screen watcher daemon thread (idempotent)."""
    global _running, _thread
    if not Config.SCREEN_WATCHER_ENABLED:
        return False
    with _lock:
        if _running:
            return True
        _running = True
    _thread = threading.Thread(target=_loop, name="jarvis-screen-watcher", daemon=True)
    _thread.start()
    return True


def stop() -> None:
    global _running
    with _lock:
        _running = False
