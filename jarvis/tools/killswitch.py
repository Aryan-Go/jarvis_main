"""Global Double-Esc emergency kill switch (Skydive / Freefall-style).

Pressing Esc twice within 0.5s from ANY macOS app immediately triggers all registered
cancel callbacks (stopping UI automation, agent reasoning, and TTS playback).
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from typing import Callable

_ESC_KEYCODE = 53
_CTRL_KEYCODES = {59, 62}  # left / right Control
_DOUBLE_PRESS_WINDOW = 0.5


class DoubleEscKillSwitch:
    def __init__(self, window_sec: float = _DOUBLE_PRESS_WINDOW) -> None:
        self._window = float(window_sec)
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._ptt_on_down: Callable[[], None] | None = None
        self._ptt_on_up: Callable[[], None] | None = None
        self._ptt_held = False
        self._last_esc: float = 0.0
        self._agent_acting = False
        self._last_synthetic: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._run_loop = None
        self._tap = None

    def register_callback(self, cb: Callable[[], None]) -> None:
        if not callable(cb):
            return
        with self._lock:
            if cb not in self._callbacks:
                self._callbacks.append(cb)

    def register_ptt_callbacks(
        self, on_down: Callable[[], None] | None, on_up: Callable[[], None] | None
    ) -> None:
        with self._lock:
            self._ptt_on_down = on_down
            self._ptt_on_up = on_up

    def handle_ptt_event(self, is_down: bool) -> bool:
        """Handle Push-to-Talk (hold Control) key down/up transitions cleanly."""
        cb = None
        with self._lock:
            if is_down and not self._ptt_held:
                self._ptt_held = True
                cb = self._ptt_on_down
            elif not is_down and self._ptt_held:
                self._ptt_held = False
                cb = self._ptt_on_up
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
            return True
        return False

    def set_agent_acting(self, active: bool) -> None:
        with self._lock:
            self._agent_acting = bool(active)

    def mark_synthetic_event(self) -> None:
        with self._lock:
            self._last_synthetic = time.monotonic()

    def handle_user_takeover(self, now: float | None = None) -> bool:
        """If the user physically presses a key or clicks while Jarvis is acting, yield control immediately."""
        t = time.monotonic() if now is None else float(now)
        cbs: list[Callable[[], None]] = []
        with self._lock:
            if not self._agent_acting:
                return False
            if (t - self._last_synthetic) < 0.35:
                return False
            self._agent_acting = False
            cbs = list(self._callbacks)
        print("[killswitch] User input detected — yielding control immediately", file=sys.stderr)
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass
        return True

    def handle_esc_press(self, now: float | None = None) -> bool:
        """Record an Esc keydown timestamp; return True and fire callbacks on double-Esc."""
        t = time.monotonic() if now is None else float(now)
        triggered = False
        cbs: list[Callable[[], None]] = []
        with self._lock:
            if self._last_esc > 0.0 and (t - self._last_esc) <= self._window:
                triggered = True
                self._last_esc = 0.0
                cbs = list(self._callbacks)
            else:
                self._last_esc = t
        if triggered:
            print("[killswitch] Double-Esc triggered — halting execution", file=sys.stderr)
            try:
                subprocess.Popen(
                    ["afplay", "/System/Library/Sounds/Basso.aiff"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
            for cb in cbs:
                try:
                    cb()
                except Exception:
                    pass
        return triggered

    def start(self) -> bool:
        """Start the background Quartz global key monitor (idempotent, permission-safe)."""
        with self._lock:
            if self._running:
                return True
            self._running = True
        self._thread = threading.Thread(target=self._run_tap, name="jarvis-killswitch", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            rl = self._run_loop
            self._run_loop = None
        if rl is not None:
            try:
                import Quartz

                Quartz.CFRunLoopStop(rl)
            except Exception:
                pass

    def _run_tap(self) -> None:
        try:
            import Quartz

            mask = (
                Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
                | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
                | Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
                | Quartz.CGEventMaskBit(Quartz.kCGEventLeftMouseDown)
                | Quartz.CGEventMaskBit(Quartz.kCGEventRightMouseDown)
            )

            def _cb(_proxy, event_type, event, _refcon):
                try:
                    if event_type == Quartz.kCGEventTapDisabledByTimeout and self._tap is not None:
                        Quartz.CGEventTapEnable(self._tap, True)
                        return event
                    if event_type == Quartz.kCGEventFlagsChanged:
                        kc = int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
                        flags = int(Quartz.CGEventGetFlags(event))
                        if kc in _CTRL_KEYCODES:
                            if flags & Quartz.kCGEventFlagMaskControl:
                                self.handle_ptt_event(True)
                            elif self._ptt_held:
                                self.handle_ptt_event(False)
                        return event
                    if event_type == Quartz.kCGEventKeyDown:
                        kc = int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
                        if kc == _ESC_KEYCODE:
                            self.handle_esc_press()
                        else:
                            self.handle_user_takeover()
                    elif event_type in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventRightMouseDown):
                        self.handle_user_takeover()
                except Exception:
                    pass
                return event

            tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                mask,
                _cb,
                None,
            )
            if tap is None:
                print(
                    "[killswitch] Global Double-Esc tap unavailable (grant Input Monitoring/Accessibility to enable).",
                    file=sys.stderr,
                )
                with self._lock:
                    self._running = False
                return

            self._tap = tap
            src = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            rl = Quartz.CFRunLoopGetCurrent()
            with self._lock:
                self._run_loop = rl
            Quartz.CFRunLoopAddSource(rl, src, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
            Quartz.CFRunLoopRun()
        except Exception as e:
            print(f"[killswitch] Listener stopped: {e}", file=sys.stderr)
        finally:
            with self._lock:
                self._running = False
                self._run_loop = None
                self._tap = None


_singleton = DoubleEscKillSwitch()


def register_callback(cb: Callable[[], None]) -> None:
    _singleton.register_callback(cb)


def start() -> bool:
    return _singleton.start()


def stop() -> None:
    _singleton.stop()


def handle_esc_press(now: float | None = None) -> bool:
    return _singleton.handle_esc_press(now)


def set_agent_acting(active: bool) -> None:
    _singleton.set_agent_acting(active)


def mark_synthetic_event() -> None:
    _singleton.mark_synthetic_event()


def handle_user_takeover(now: float | None = None) -> bool:
    return _singleton.handle_user_takeover(now)


def register_ptt_callbacks(
    on_down: Callable[[], None] | None, on_up: Callable[[], None] | None
) -> None:
    _singleton.register_ptt_callbacks(on_down, on_up)
