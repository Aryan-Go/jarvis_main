"""Mac notch capsule + menu bar companion UI and thread-safe VoiceController."""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Callable

import AppKit
import objc
from PyObjCTools import AppHelper

from ..voice import tts


def _chime(name: str = "Tink") -> None:
    try:
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{name}.aiff"])
    except Exception:
        pass


class VoiceController:
    """Thread-safe controller coordinating voice recognition and notch UI state."""

    STATE_LISTENING = "listening"
    STATE_OPENING_MIC = "opening_mic"
    STATE_PAUSED = "paused"
    STATE_THINKING = "thinking"
    STATE_SPEAKING = "speaking"
    STATE_CONFIRM = "confirm"
    STATE_MCQ = "mcq"

    def __init__(self) -> None:
        self.state: str = self.STATE_OPENING_MIC
        self.status_text: str = "⏳ Starting..."
        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = active/unpaused; cleared = paused
        self._immediate_listen_event = threading.Event()
        self._stop_event = threading.Event()
        self._wake_interrupt = threading.Event()
        self._mic_cancel = threading.Event()
        self._confirm_cancel = threading.Event()
        self._mcq_event = threading.Event()  # set = waiting for MCQ click submission (mic suppressed)
        self._busy_event = threading.Event()  # set = typed/MCQ command is actively running
        self._listeners: list[Callable[[str, str], None]] = []
        self._msg_listeners: list[Callable[[str, str], None]] = []
        self.agent_lock = threading.Lock()  # serialises voice + typed requests
        self.on_stop: Callable[[], None] | None = None

    def is_busy(self) -> bool:
        return self._busy_event.is_set()

    def set_busy(self, active: bool) -> None:
        with self._lock:
            if active:
                self._busy_event.set()
                self._mic_cancel.set()
                self._wake_interrupt.set()
            else:
                self._busy_event.clear()
                if self._pause_event.is_set() and not self._stop_event.is_set() and not self._mcq_event.is_set():
                    self._mic_cancel.clear()

    def wait_while_busy(self) -> bool:
        """Block while a typed/MCQ command is running. Returns True if stopped."""
        while self._busy_event.is_set():
            if self._stop_event.is_set() or not self._pause_event.is_set():
                return self._stop_event.is_set()
            time.sleep(0.1)
        return self._stop_event.is_set()

    def is_waiting_for_mcq(self) -> bool:
        return self._mcq_event.is_set()

    def set_mcq_waiting(self, active: bool, text: str = "📋 Select options above") -> None:
        with self._lock:
            if active:
                self._mcq_event.set()
                self._mic_cancel.set()
                self._wake_interrupt.set()
                if self._pause_event.is_set() and not self._stop_event.is_set():
                    self.state = self.STATE_MCQ
                    self.status_text = text
            else:
                self._mcq_event.clear()
                if self._pause_event.is_set() and not self._stop_event.is_set():
                    if not self._busy_event.is_set():
                        self._mic_cancel.clear()
                    if self.state == self.STATE_MCQ:
                        self.state = self.STATE_OPENING_MIC
                        self.status_text = "⏳ Opening mic..."
        self._notify()

    def wait_while_mcq(self) -> bool:
        """Block while an MCQ card is awaiting user clicks. Returns True if stopped."""
        while self._mcq_event.is_set():
            if self._stop_event.is_set() or not self._pause_event.is_set():
                return self._stop_event.is_set()
            time.sleep(0.15)
        return self._stop_event.is_set()

    def get_mic_cancel_event(self) -> threading.Event:
        return self._mic_cancel

    def get_confirm_cancel_event(self) -> threading.Event:
        return self._confirm_cancel

    def subscribe_messages(self, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            self._msg_listeners.append(callback)

    def emit_message(self, role: str, text: str) -> None:
        """Broadcast a transcript line (role: user / assistant / tool / system)."""
        with self._lock:
            listeners = list(self._msg_listeners)
        for cb in listeners:
            try:
                cb(role, text)
            except Exception:
                pass

    def subscribe(self, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def _notify(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
            s = self.state
            t = self.status_text
        for cb in listeners:
            try:
                cb(s, t)
            except Exception:
                pass

    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def wait_if_paused(self) -> bool:
        """Blocks while paused. Returns True if stopped, False if resumed."""
        while not self._pause_event.is_set():
            if self._stop_event.is_set():
                return True
            self._pause_event.wait(timeout=0.2)
        return self._stop_event.is_set()

    def get_wake_interrupt_event(self) -> threading.Event:
        return self._wake_interrupt

    def check_immediate_listen(self) -> bool:
        if self._immediate_listen_event.is_set():
            self._immediate_listen_event.clear()
            return True
        return False

    def toggle_pause(self) -> None:
        if self.is_paused():
            self.resume()
        else:
            self.pause()

    def pause(self) -> None:
        with self._lock:
            self.state = self.STATE_PAUSED
            self.status_text = "🎙️ Mic Off"
            self._pause_event.clear()
            self._mcq_event.clear()
            self._mic_cancel.set()
            self._confirm_cancel.set()
            self._wake_interrupt.set()
        tts.stop()
        _chime("Bottle")
        self._notify()

    def resume(self) -> None:
        with self._lock:
            self.state = self.STATE_OPENING_MIC
            self.status_text = "⏳ Opening mic..."
            self._mcq_event.clear()
            self._mic_cancel.clear()
            self._confirm_cancel.clear()
            self._pause_event.set()
            self._immediate_listen_event.set()
            self._wake_interrupt.set()
        self._notify()

    def set_opening_mic(self, text: str = "⏳ Opening mic...") -> None:
        with self._lock:
            if not self._pause_event.is_set() or self._stop_event.is_set():
                return
            self.state = self.STATE_OPENING_MIC
            self.status_text = text
        self._notify()

    def set_listening(self, text: str = "🎙️ Mic live — Speak now") -> None:
        with self._lock:
            if not self._pause_event.is_set() or self._stop_event.is_set():
                return
            self.state = self.STATE_LISTENING
            self.status_text = text
            self._wake_interrupt.clear()
        self._notify()

    def set_thinking(self, text: str = "🧠 Thinking...") -> None:
        with self._lock:
            if not self._pause_event.is_set() or self._stop_event.is_set():
                return
            self.state = self.STATE_THINKING
            self.status_text = text
        self._notify()

    def set_speaking(self, text: str = "🔊 Speaking...") -> None:
        with self._lock:
            if not self._pause_event.is_set() or self._stop_event.is_set():
                return
            self.state = self.STATE_SPEAKING
            self.status_text = text
        self._notify()

    def set_confirm(self, text: str = "❓ Confirm (say yes / no)") -> None:
        with self._lock:
            self.state = self.STATE_CONFIRM
            self.status_text = text
        self._notify()

    def request_stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._mcq_event.clear()
            self._busy_event.clear()
            self._mic_cancel.set()
            self._confirm_cancel.set()
            self._pause_event.set()
            self._wake_interrupt.set()
        tts.stop()
        if self.on_stop is not None:
            self.on_stop()
        else:
            AppHelper.callAfter(AppHelper.stopEventLoop)


class NotchPillView(AppKit.NSView):
    """Custom view for the notch pill capsule with live status, glow, and click actions."""

    def initWithFrame_controller_(self, frame, controller: VoiceController):
        self = objc.super(NotchPillView, self).initWithFrame_(frame)
        if self is not None:
            self._controller = controller
            self._state = controller.state
            self._status_text = controller.status_text
            self._dragged = False
            self._click_start = AppKit.NSZeroPoint
            self._setup_view()
        return self

    def _setup_view(self) -> None:
        bounds = self.bounds()
        self._label = AppKit.NSTextField.alloc().initWithFrame_(
            AppKit.NSMakeRect(10, (bounds.size.height - 18) / 2, bounds.size.width - 20, 18)
        )
        self._label.setStringValue_(self._status_text)
        self._label.setFont_(AppKit.NSFont.boldSystemFontOfSize_(11.5))
        self._label.setTextColor_(AppKit.NSColor.whiteColor())
        self._label.setAlignment_(AppKit.NSTextAlignmentCenter)
        self._label.setBezeled_(False)
        self._label.setDrawsBackground_(False)
        self._label.setEditable_(False)
        self._label.setSelectable_(False)
        self.addSubview_(self._label)

        # Hover tooltip
        self.setToolTip_("Jarvis AI — Click to Pause/Resume, Right-click for menu")

    def acceptsFirstMouse_(self, event) -> bool:
        return True

    def hitTest_(self, point):
        # All clicks within the pill frame belong to NotchPillView
        return self

    def drawRect_(self, dirtyRect) -> None:
        bounds = self.bounds()
        radius = bounds.size.height / 2.0
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bounds, radius, radius)

        # Background: sleek deep dark glass
        bg_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.07, 0.09, 0.94)
        bg_color.setFill()
        path.fill()

        # Border color based on assistant state
        if self._state in (VoiceController.STATE_PAUSED, VoiceController.STATE_OPENING_MIC):
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.624, 0.039, 0.9)  # amber
            stroke_width = 1.4
        elif self._state == VoiceController.STATE_THINKING:
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.749, 0.353, 0.949, 0.95)  # purple
            stroke_width = 1.8
        elif self._state == VoiceController.STATE_SPEAKING:
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.039, 0.518, 1.0, 0.95)  # blue
            stroke_width = 1.8
        elif self._state == VoiceController.STATE_CONFIRM:
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.84, 0.0, 0.95)  # yellow
            stroke_width = 1.8
        elif self._state == VoiceController.STATE_MCQ:
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.22, 0.74, 0.97, 0.95)  # sky cyan
            stroke_width = 1.8
        else:
            # Listening
            stroke_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.188, 0.820, 0.345, 0.95)  # green
            stroke_width = 1.8

        stroke_color.setStroke()
        path.setLineWidth_(stroke_width)
        path.stroke()

    def update_state(self, state: str, text: str) -> None:
        self._state = state
        self._status_text = text
        self._label.setStringValue_(text)
        if state == VoiceController.STATE_PAUSED:
            self._label.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.75, 0.4, 1.0))
        elif state == VoiceController.STATE_LISTENING:
            self._label.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.4, 1.0, 0.5, 1.0))
        elif state == VoiceController.STATE_THINKING:
            self._label.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.85, 0.65, 1.0, 1.0))
        elif state == VoiceController.STATE_SPEAKING:
            self._label.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.5, 0.8, 1.0, 1.0))
        else:
            self._label.setTextColor_(AppKit.NSColor.whiteColor())
        self.setNeedsDisplay_(True)

    def mouseDown_(self, event) -> None:
        self._click_start = event.locationInWindow()
        self._dragged = False

    def mouseDragged_(self, event) -> None:
        cur = event.locationInWindow()
        dx = cur.x - self._click_start.x
        dy = cur.y - self._click_start.y
        if abs(dx) > 3 or abs(dy) > 3:
            self._dragged = True
            origin = self.window().frame().origin
            self.window().setFrameOrigin_(AppKit.NSMakePoint(origin.x + dx, origin.y + dy))

    def mouseUp_(self, event) -> None:
        if not self._dragged:
            # Clean left click: toggle pause / resume
            self._controller.toggle_pause()

    def menuForEvent_(self, event) -> AppKit.NSMenu:
        menu = AppKit.NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)

        if self._controller.is_paused():
            item_pause = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "▶️ Resume Voice Assistant", "resumeVoice:", ""
            )
        else:
            item_pause = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "⏸️ Pause Voice Assistant", "pauseVoice:", ""
            )
        item_pause.setTarget_(self)
        menu.addItem_(item_pause)

        item_listen = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "🎙️ Take Order Now", "listenNow:", ""
        )
        item_listen.setTarget_(self)
        menu.addItem_(item_listen)

        item_stop = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "🔇 Stop Speaking", "stopSpeaking:", ""
        )
        item_stop.setTarget_(self)
        menu.addItem_(item_stop)

        menu.addItem_(AppKit.NSMenuItem.separatorItem())

        item_quit = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "❌ Quit Jarvis", "quitJarvis:", "q"
        )
        item_quit.setTarget_(self)
        menu.addItem_(item_quit)
        return menu

    def resumeVoice_(self, sender) -> None:
        self._controller.resume()

    def pauseVoice_(self, sender) -> None:
        self._controller.pause()

    def listenNow_(self, sender) -> None:
        self._controller.resume()

    def stopSpeaking_(self, sender) -> None:
        tts.stop()

    def quitJarvis_(self, sender) -> None:
        self._controller.request_stop()


class MenuBarDelegate(AppKit.NSObject):
    """Delegate for status item actions."""

    def initWithController_pillView_(self, controller: VoiceController, pill_view: NotchPillView):
        self = objc.super(MenuBarDelegate, self).init()
        if self is not None:
            self._controller = controller
            self._pill_view = pill_view
        return self

    @objc.IBAction
    def statusClicked_(self, sender):
        event = AppKit.NSApp.currentEvent()
        if event and event.type() == AppKit.NSEventTypeRightMouseUp:
            menu = self._pill_view.menuForEvent_(event)
            sender.popUpStatusItemMenu_(menu)
        else:
            self._controller.toggle_pause()


class NotchUI:
    """Manages the floating notch button and menu bar companion item."""

    def __init__(self, controller: VoiceController) -> None:
        self.controller = controller
        self.app = AppKit.NSApplication.sharedApplication()
        self.app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

        # Compute placement directly beneath MacBook notch
        pill_width = 196.0
        pill_height = 30.0
        rect = self._compute_notch_rect(pill_width, pill_height)

        # Create floating notch panel
        self.panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect,
            AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        self.panel.setLevel_(AppKit.NSStatusWindowLevel + 2)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        self.panel.setHasShadow_(True)
        self.panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        self.pill_view = NotchPillView.alloc().initWithFrame_controller_(
            AppKit.NSMakeRect(0, 0, pill_width, pill_height), self.controller
        )
        self.panel.setContentView_(self.pill_view)
        self.panel.orderFrontRegardless()

        # Create Menu Bar Companion Item
        self.status_item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(
            AppKit.NSVariableStatusItemLength
        )
        self.delegate = MenuBarDelegate.alloc().initWithController_pillView_(
            self.controller, self.pill_view
        )
        btn = self.status_item.button()
        if btn:
            btn.setTitle_("🎙️ Jarvis")
            btn.setToolTip_("Jarvis Voice Assistant — Click to Pause/Resume")
            btn.setTarget_(self.delegate)
            btn.setAction_("statusClicked:")
            btn.sendActionOn_(
                AppKit.NSEventMaskLeftMouseUp | AppKit.NSEventMaskRightMouseUp
            )

        # Subscribe to controller state changes
        self.controller.subscribe(self._on_state_change)

        # Install interrupt handler for smooth Ctrl+C
        AppHelper.installMachInterrupt()

        # Schedule a periodic timer to ensure Python signals are handled
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.5, self, "timerTick:", None, True
        )

    def timerTick_(self, sender) -> None:
        if self.controller.is_stopped():
            AppHelper.stopEventLoop()

    def _compute_notch_rect(self, pill_w: float, pill_h: float) -> AppKit.NSRect:
        screen = AppKit.NSScreen.mainScreen() or AppKit.NSScreen.screens()[0]
        frame = screen.frame()
        screen_w = frame.size.width
        screen_h = frame.size.height

        notch_x = (screen_w - pill_w) / 2.0
        notch_bottom_y = screen_h - 32.0

        if hasattr(screen, "auxiliaryTopLeftArea") and hasattr(screen, "auxiliaryTopRightArea"):
            tl = screen.auxiliaryTopLeftArea()
            tr = screen.auxiliaryTopRightArea()
            if tl.size.height > 0 and tr.size.height > 0:
                notch_w = tr.origin.x - tl.size.width
                notch_x = tl.size.width + (notch_w - pill_w) / 2.0
                notch_bottom_y = tl.origin.y

        # Hug seamlessly right under the physical notch bezel
        pill_y = notch_bottom_y - pill_h + 4.0
        return AppKit.NSMakeRect(notch_x, pill_y, pill_w, pill_h)

    def _on_state_change(self, state: str, text: str) -> None:
        def _update():
            self.pill_view.update_state(state, text)
            btn = self.status_item.button()
            if btn:
                if state == VoiceController.STATE_PAUSED:
                    btn.setTitle_("⏸️ Jarvis (Paused)")
                elif state == VoiceController.STATE_THINKING:
                    btn.setTitle_("🧠 Jarvis...")
                elif state == VoiceController.STATE_SPEAKING:
                    btn.setTitle_("🔊 Jarvis...")
                else:
                    btn.setTitle_("🎙️ Jarvis")

        AppHelper.callAfter(_update)

    def run(self) -> None:
        AppHelper.runEventLoop()
