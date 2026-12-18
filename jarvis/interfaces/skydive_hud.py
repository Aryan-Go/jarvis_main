"""Floating top-center HUD pill, click-through virtual cursor overlay, and menu bar controls."""
from __future__ import annotations

import threading
import time

import AppKit
import Foundation
import objc
from PyObjCTools import AppHelper

from ..agent import Agent
from ..config import Config
from ..tools import productivity
from ..voice import tts
from .notch_ui import VoiceController

_STATE_COLORS: dict[str, tuple[float, float, float]] = {
    VoiceController.STATE_LISTENING: (0.06, 0.73, 0.51),    # emerald
    VoiceController.STATE_OPENING_MIC: (0.96, 0.62, 0.04),  # amber
    VoiceController.STATE_THINKING: (0.55, 0.36, 0.96),     # violet
    VoiceController.STATE_SPEAKING: (0.02, 0.71, 0.83),     # cyan
    VoiceController.STATE_CONFIRM: (0.96, 0.62, 0.04),      # amber
    VoiceController.STATE_PAUSED: (0.39, 0.45, 0.55),       # slate
    VoiceController.STATE_MCQ: (0.23, 0.51, 0.96),          # blue
}

_active_cursor: "VirtualCursorOverlay | None" = None
_active_hud: "SkydiveHUD | None" = None


def show_cursor(x: int, y: int, label: str = "Click") -> None:
    """Thread-safe: display the Skydive virtual cursor + target ring at macOS screen points (x, y)."""
    cur = _active_cursor
    if cur is None:
        return
    try:
        AppHelper.callAfter(cur.show_at, int(x), int(y), str(label or "")[:36])
    except Exception:
        pass


def update_action_ticker(text: str) -> None:
    """Thread-safe: update the live action ticker in the floating Skydive pill."""
    hud = _active_hud
    if hud is None:
        return
    try:
        AppHelper.callAfter(hud.set_ticker, str(text or "")[:52])
    except Exception:
        pass


class _CursorCanvas(AppKit.NSView):
    """Custom Cocoa view drawing a glowing cyan ring, virtual cursor pointer, and pill label."""

    def initWithFrame_(self, frame):
        self = objc.super(_CursorCanvas, self).initWithFrame_(frame)
        if self is None:
            return None
        self._label = "Jarvis"
        return self

    def setLabel_(self, text: str):
        self._label = str(text or "Jarvis")
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect):
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(rect)

        # Target center inside the 220x70 overlay window (cursor tip at (24, 46) in AppKit coords)
        cx, cy = 24.0, 46.0

        # Outer glowing halo ring
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.02, 0.78, 0.92, 0.25).setFill()
        halo = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(cx - 18, cy - 18, 36, 36))
        halo.fill()

        # Crisp inner ring
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.85, 0.98, 0.95).setStroke()
        ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(cx - 10, cy - 10, 20, 20))
        ring.setLineWidth_(2.2)
        ring.stroke()

        # Virtual cursor pointer arrow (pointing to (cx, cy))
        arrow = AppKit.NSBezierPath.bezierPath()
        arrow.moveToPoint_(Foundation.NSMakePoint(cx, cy))
        arrow.lineToPoint_(Foundation.NSMakePoint(cx, cy - 18))
        arrow.lineToPoint_(Foundation.NSMakePoint(cx + 5, cy - 13))
        arrow.lineToPoint_(Foundation.NSMakePoint(cx + 12, cy - 15))
        arrow.closePath()
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.85, 0.98, 1.0).setFill()
        arrow.fill()
        AppKit.NSColor.whiteColor().setStroke()
        arrow.setLineWidth_(1.3)
        arrow.stroke()

        # Action badge pill to the right of cursor
        lbl = self._label
        if lbl:
            attrs = {
                AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(11.5, AppKit.NSFontWeightSemibold),
                AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
            }
            ns_str = Foundation.NSString.stringWithString_(lbl)
            sz = ns_str.sizeWithAttributes_(attrs)
            bw = min(176.0, sz.width + 18.0)
            bh = 22.0
            bx = cx + 16.0
            by = cy - 22.0
            pill = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                Foundation.NSMakeRect(bx, by, bw, bh), 11.0, 11.0
            )
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.07, 0.09, 0.14, 0.92).setFill()
            pill.fill()
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.85, 0.98, 0.7).setStroke()
            pill.setLineWidth_(1.0)
            pill.stroke()
            ns_str.drawInRect_withAttributes_(
                Foundation.NSMakeRect(bx + 9.0, by + 3.5, bw - 14.0, bh - 4.0), attrs
            )


class VirtualCursorOverlay:
    """Click-through transparent macOS overlay that renders Jarvis's virtual cursor at (x, y)."""

    def __init__(self) -> None:
        self._win: AppKit.NSWindow | None = None
        self._canvas: _CursorCanvas | None = None
        self._hide_seq = 0
        self._setup()

    def _setup(self) -> None:
        rect = Foundation.NSMakeRect(0, 0, 220, 70)
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect,
            AppKit.NSWindowStyleMaskBorderless,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        win.setOpaque_(False)
        win.setBackgroundColor_(AppKit.NSColor.clearColor())
        win.setHasShadow_(False)
        win.setIgnoresMouseEvents_(True)
        win.setLevel_(AppKit.NSStatusWindowLevel + 3)
        win.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        canvas = _CursorCanvas.alloc().initWithFrame_(rect)
        win.setContentView_(canvas)
        win.orderOut_(None)
        self._win = win
        self._canvas = canvas

    def show_at(self, x: int, y: int, label: str = "Click") -> None:
        if self._win is None or self._canvas is None:
            return
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:
            return
        sh = float(screen.frame().size.height)
        # Convert macOS top-left screen points (x, y) to Cocoa bottom-left window origin
        cocoa_y = sh - float(y)
        ox = float(x) - 24.0
        oy = cocoa_y - 46.0
        self._canvas.setLabel_(label)
        self._win.setFrameOrigin_(Foundation.NSMakePoint(ox, oy))
        self._win.orderFrontRegardless()
        self._hide_seq += 1
        seq = self._hide_seq

        def _auto_hide():
            time.sleep(1.15)
            AppHelper.callAfter(self._hide_if_seq, seq)

        threading.Thread(target=_auto_hide, daemon=True).start()

    def _hide_if_seq(self, seq: int) -> None:
        if seq == self._hide_seq and self._win is not None:
            self._win.orderOut_(None)


class _HUDDelegate(AppKit.NSObject):
    """Handles pill buttons, inline text submit, and menu bar actions."""

    def initWithHUD_(self, hud):
        self = objc.super(_HUDDelegate, self).init()
        if self is None:
            return None
        self._hud = hud
        return self

    def toggleMic_(self, _sender):
        self._hud.on_toggle_mic()

    def stopAction_(self, _sender):
        self._hud.on_stop_action()

    def toggleTypeMode_(self, _sender):
        self._hud.on_toggle_type_mode()

    def submitText_(self, sender):
        txt = str(sender.stringValue() or "").strip()
        sender.setStringValue_("")
        self._hud.on_submit_text(txt)

    def listenNow_(self, _sender):
        self._hud.controller.resume()

    def quitApp_(self, _sender):
        self._hud.quit_all()


class _PillBackgroundView(AppKit.NSView):
    """Translucent dark rounded capsule with live state-colored border & dot."""

    def initWithFrame_(self, frame):
        self = objc.super(_PillBackgroundView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._rgb = (0.06, 0.73, 0.51)
        return self

    def setStateRGB_(self, rgb):
        self._rgb = rgb
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect):
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(rect)
        b = self.bounds()
        r = b.size.height / 2.0
        pill = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            Foundation.NSInsetRect(b, 1.0, 1.0), r, r
        )
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.08, 0.12, 0.90).setFill()
        pill.fill()
        cr, cg, cb = self._rgb
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(cr, cg, cb, 0.65).setStroke()
        pill.setLineWidth_(1.4)
        pill.stroke()

        # Glowing status dot on the left
        dot_y = (b.size.height - 10.0) / 2.0
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(cr, cg, cb, 0.30).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(13.0, dot_y - 3.0, 16.0, 16.0)).fill()
        AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(cr, cg, cb, 1.0).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(Foundation.NSMakeRect(16.0, dot_y, 10.0, 10.0)).fill()


class SkydiveHUD:
    """Floating top-center Skydive pill + virtual cursor overlay + menu bar controller."""

    def __init__(self, controller: VoiceController, agent: Agent, live_runner=None) -> None:
        self.controller = controller
        self.agent = agent
        self.live_runner = live_runner
        self._app = AppKit.NSApplication.sharedApplication()
        self._app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        self._delegate = _HUDDelegate.alloc().initWithHUD_(self)
        self._typing = False
        self._panel: AppKit.NSPanel | None = None
        self._bg: _PillBackgroundView | None = None
        self._status_lbl: AppKit.NSTextField | None = None
        self._input_field: AppKit.NSTextField | None = None
        self._mic_btn: AppKit.NSButton | None = None
        self._status_item = None
        self._cursor: VirtualCursorOverlay | None = None

    def _build_ui(self) -> None:
        screen = AppKit.NSScreen.mainScreen()
        sf = screen.frame() if screen else Foundation.NSMakeRect(0, 0, 1440, 900)
        w, h = 430.0, 44.0
        x = (sf.size.width - w) / 2.0
        y = sf.size.height - h - 34.0  # cleanly below the macOS menu bar / notch

        mask = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            Foundation.NSMakeRect(x, y, w, h),
            mask,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setFloatingPanel_(True)
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setLevel_(AppKit.NSStatusWindowLevel + 1)
        panel.setMovableByWindowBackground_(True)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
        )

        bg = _PillBackgroundView.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, w, h))
        panel.setContentView_(bg)

        # Live status / ticker label
        lbl = AppKit.NSTextField.alloc().initWithFrame_(Foundation.NSMakeRect(36, 12, 265, 20))
        lbl.setStringValue_("Jarvis · Starting…")
        lbl.setBezeled_(False)
        lbl.setDrawsBackground_(False)
        lbl.setEditable_(False)
        lbl.setSelectable_(False)
        lbl.setTextColor_(AppKit.NSColor.whiteColor())
        lbl.setFont_(AppKit.NSFont.systemFontOfSize_weight_(12.5, AppKit.NSFontWeightMedium))
        lbl.cell().setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        bg.addSubview_(lbl)

        # Inline quick-type input (hidden until ⌨️ clicked)
        inp = AppKit.NSTextField.alloc().initWithFrame_(Foundation.NSMakeRect(36, 10, 265, 24))
        inp.setPlaceholderString_("Ask Jarvis anything… (Enter)")
        inp.setBezeled_(False)
        inp.setDrawsBackground_(False)
        inp.setTextColor_(AppKit.NSColor.whiteColor())
        inp.setFont_(AppKit.NSFont.systemFontOfSize_(12.5))
        inp.setTarget_(self._delegate)
        inp.setAction_("submitText:")
        inp.setHidden_(True)
        bg.addSubview_(inp)

        def _make_btn(title: str, bx: float, action: str, tip: str) -> AppKit.NSButton:
            b = AppKit.NSButton.alloc().initWithFrame_(Foundation.NSMakeRect(bx, 8, 34, 28))
            b.setTitle_(title)
            b.setBordered_(False)
            b.setFont_(AppKit.NSFont.systemFontOfSize_(14))
            b.setTarget_(self._delegate)
            b.setAction_(action)
            b.setToolTip_(tip)
            bg.addSubview_(b)
            return b

        _make_btn("⌨️", 308, "toggleTypeMode:", "Type a command")
        mic_btn = _make_btn("🎙", 346, "toggleMic:", "Toggle Microphone")
        _make_btn("⏹", 384, "stopAction:", "Stop current action (or press Esc twice)")

        panel.orderFrontRegardless()
        self._panel = panel
        self._bg = bg
        self._status_lbl = lbl
        self._input_field = inp
        self._mic_btn = mic_btn

        # Virtual cursor overlay
        self._cursor = VirtualCursorOverlay()

        # Menu Bar companion icon
        sb = AppKit.NSStatusBar.systemStatusBar()
        item = sb.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
        item.button().setTitle_("⚡")
        menu = AppKit.NSMenu.alloc().init()
        for title, act in (
            ("Listen Now", "listenNow:"),
            ("Toggle Mic", "toggleMic:"),
            ("Type Command", "toggleTypeMode:"),
            ("Stop Action (Esc ×2)", "stopAction:"),
            ("Quit Jarvis", "quitApp:"),
        ):
            mi = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, act, "")
            mi.setTarget_(self._delegate)
            menu.addItem_(mi)
        item.setMenu_(menu)
        self._status_item = item

    def _on_state_change(self, state: str, text: str) -> None:
        AppHelper.callAfter(self._apply_state, state, text)

    def _apply_state(self, state: str, text: str) -> None:
        if self._bg is not None:
            self._bg.setStateRGB_(_STATE_COLORS.get(state, (0.06, 0.73, 0.51)))
        if self._status_lbl is not None and not self._typing:
            self._status_lbl.setStringValue_(str(text or state)[:56])
        if self._mic_btn is not None:
            self._mic_btn.setTitle_("🔇" if state == VoiceController.STATE_PAUSED else "🎙")

    def set_ticker(self, text: str) -> None:
        if self._status_lbl is not None and not self._typing:
            self._status_lbl.setStringValue_(text)

    def on_toggle_mic(self) -> None:
        if self.live_runner is not None:
            self.live_runner.set_muted(not self.live_runner.is_muted())
            return
        self.controller.toggle_pause()

    def on_stop_action(self) -> None:
        if self.live_runner is not None:
            self.live_runner.cancel_current()
        self.agent.cancel()
        tts.stop()
        self.set_ticker("⏹ Stopped — ready")

    def on_toggle_type_mode(self) -> None:
        self._typing = not self._typing
        if self._status_lbl is not None:
            self._status_lbl.setHidden_(self._typing)
        if self._input_field is not None:
            self._input_field.setHidden_(not self._typing)
            if self._typing and self._panel is not None:
                self._app.activateIgnoringOtherApps_(True)
                self._panel.makeKeyAndOrderFront_(None)
                self._panel.makeFirstResponder_(self._input_field)

    def on_submit_text(self, text: str) -> None:
        self._typing = False
        if self._input_field is not None:
            self._input_field.setHidden_(True)
        if self._status_lbl is not None:
            self._status_lbl.setHidden_(False)
        if not text:
            return
        if self.live_runner is not None:
            self.live_runner.send_text(text)
            return
        self.agent.cancel()
        tts.stop()
        self.controller.set_busy(True)
        self.controller.set_thinking(f"🧠 {text[:36]}")

        def _run():
            try:
                with self.controller.agent_lock:
                    ans = self.agent.run(text)
                    ran_tools = self.agent.last_ran_tools
                    failed = self.agent.last_failed
                    cancelled = self.agent.last_cancelled
                if not cancelled:
                    self.set_ticker(f"✓ {ans[:48]}")
                    if not ran_tools or failed:
                        self.controller.set_speaking("🔊 Speaking…")
                        tts.speak(ans)
            except Exception as e:
                self.set_ticker(f"⚠ {str(e)[:46]}")
            finally:
                self.controller.set_busy(False)
                if not self.controller.is_paused() and not self.controller.is_stopped():
                    self.controller.set_opening_mic("⏳ Opening mic…")

        threading.Thread(target=_run, daemon=True).start()

    def quit_all(self) -> None:
        if self.live_runner is not None:
            self.live_runner.stop()
        self.controller.request_stop()
        self.agent.cancel()
        tts.stop()
        AppHelper.stopEventLoop()

    def run(self) -> None:
        global _active_cursor, _active_hud
        self._build_ui()
        _active_cursor = self._cursor
        _active_hud = self
        self.controller.subscribe(self._on_state_change)
        self._apply_state(self.controller.state, self.controller.status_text)
        try:
            AppHelper.runEventLoop()
        finally:
            _active_cursor = None
            _active_hud = None


def run_skydive_hud() -> None:
    """Launch Jarvis with the Skydive-style floating pill HUD + virtual cursor overlay."""
    from .voice import _voice_worker, make_voice_confirm, on_event

    controller = VoiceController()

    def _hud_event(kind: str, data: dict) -> None:
        on_event(kind, data)
        if kind == "tool_call":
            name = str(data.get("name") or "")
            if name == "ui_automate":
                goal = str((data.get("args") or {}).get("goal") or "")[:34]
                update_action_ticker(f"⚡ {goal}")
            elif name:
                update_action_ticker(f"⚙ {name.replace('_', ' ')}")

    agent = Agent("voice", confirm=make_voice_confirm(controller), on_event=_hud_event)
    productivity.on_timer_fire.append(lambda msg: tts.speak(f"{Config.USER_NAME}, {msg}"))

    live_runner = None
    if Config.GEMINI_LIVE_MODE and Config.GEMINI_API_KEY:
        from ..live_session import GeminiLiveRunner

        def _live_status(state: str, text: str) -> None:
            st_map = {
                "listening": controller.set_listening,
                "opening_mic": controller.set_opening_mic,
                "thinking": controller.set_thinking,
                "speaking": controller.set_speaking,
            }
            if state == "paused":
                AppHelper.callAfter(hud._apply_state, VoiceController.STATE_PAUSED, text)
            elif state in st_map:
                st_map[state](text)

        live_runner = GeminiLiveRunner(agent=agent, on_status=_live_status)

    hud = SkydiveHUD(controller, agent, live_runner=live_runner)

    try:
        from ..tools import killswitch, screen_watcher, ui_controller
        from ..voice import live_stt

        if live_runner is not None:
            killswitch.register_callback(live_runner.cancel_current)
            if Config.LIVE_PUSH_TO_TALK:
                killswitch.register_ptt_callbacks(live_runner.ptt_start, live_runner.ptt_end)
        killswitch.register_callback(agent.cancel)
        killswitch.register_callback(ui_controller.cancel_ui_automation)
        killswitch.register_callback(tts.stop)
        killswitch.start()
        if live_runner is None:
            screen_watcher.start()
            live_stt.preload_partial_model()
    except Exception:
        pass

    if live_runner is not None:
        live_runner.start()
    else:
        # Pre-warm local Ollama/MLX fallback in background
        def _warm_local() -> None:
            try:
                from .. import llm

                if Config.LLM_FALLBACK_PROVIDER in ("ollama", "mlx"):
                    fb = llm.fallback_client()
                    if fb is not None:
                        fb.chat.completions.create(
                            model=Config.LLM_FALLBACK_MODEL,
                            messages=[{"role": "user", "content": "ok"}],
                            max_tokens=1,
                        )
            except Exception:
                pass

        threading.Thread(target=_warm_local, name="jarvis-warm-llm", daemon=True).start()
        worker = threading.Thread(target=_voice_worker, args=(agent, controller), daemon=True)
        worker.start()

    try:
        hud.run()
    finally:
        if live_runner is not None:
            live_runner.stop()
        controller.request_stop()
        tts.stop()
