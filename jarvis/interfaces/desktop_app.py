"""Jarvis desktop app — a proper macOS window (Dock icon, Cmd+Tab, chat transcript).

Built the way most Python AI-assistant desktop apps are built: a native WebKit
window via pywebview, with an HTML/CSS/JS front-end and a Python bridge (js_api).
The existing voice worker keeps running in the background and streams its
state + transcript into the window.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import webview

from ..agent import Agent
from ..config import Config
from ..tools import productivity
from ..voice import tts
from .notch_ui import VoiceController
from .voice import _voice_worker, make_voice_confirm

WEB_DIR = Path(__file__).resolve().parent / "web"


class Bridge:
    """Methods callable from JavaScript as window.pywebview.api.<name>()."""

    def __init__(self, controller: VoiceController, agent: Agent, app: "DesktopApp") -> None:
        self._c = controller
        self._agent = agent
        self._app = app

    def get_info(self) -> dict:
        return {"name": Config.ASSISTANT_NAME, "user": Config.USER_NAME,
                "state": self._c.state, "status": self._c.status_text}

    def send_text(self, text: str, speak: bool = True) -> None:
        text = (text or "").strip()
        if not text:
            return
        threading.Thread(target=self._run_typed, args=(text, speak), daemon=True).start()

    def _run_typed(self, text: str, speak: bool) -> None:
        self._c.emit_message("user", text)
        self._app.set_busy(True)
        self._c.set_thinking("🧠 Thinking...")
        cancelled = False
        try:
            with self._c.agent_lock:
                answer = self._agent.run(text)
            cancelled = self._agent.is_cancelled()
            if cancelled:
                self._agent.clear_cancel()
        except Exception as e:  # noqa: BLE001
            answer = f"Sorry, something went wrong: {e}"
        if not cancelled:
            self._c.emit_message("assistant", answer)
            if speak and (not self._agent.last_ran_tools or self._agent.last_failed):
                self._c.set_speaking("🔊 Speaking...")
                tts.speak(answer)
        self._app.set_busy(False)
        if not self._c.is_paused() and not self._c.is_stopped():
            self._c.set_listening("🎙️ Listening...")

    def stop_and_listen(self) -> None:
        self._agent.cancel()
        tts.stop()
        self._app.set_busy(False)
        self._c.emit_message("system", "Stopped — listening for your next command.")
        self._c.resume()

    def listen_now(self) -> None:
        self._c.resume()

    def toggle_pause(self) -> None:
        self._c.toggle_pause()

    def stop_speaking(self) -> None:
        tts.stop()


class DesktopApp:
    def __init__(self) -> None:
        self.controller = VoiceController()
        self.agent = Agent("voice", confirm=make_voice_confirm(self.controller), on_event=self._on_agent_event)
        self.window: webview.Window | None = None
        self._ready = threading.Event()
        self._pending: list[str] = []
        self._lock = threading.Lock()

    # ---- Python -> JS -------------------------------------------------
    def _js(self, fn: str, *args) -> None:
        call = f"window.jarvis && window.jarvis.{fn}({', '.join(json.dumps(a) for a in args)})"
        with self._lock:
            if not self._ready.is_set() or self.window is None:
                self._pending.append(call)
                return
        try:
            self.window.evaluate_js(call)
        except Exception:
            pass

    def _flush(self) -> None:
        with self._lock:
            self._ready.set()
            pending, self._pending = self._pending, []
        for call in pending:
            try:
                self.window.evaluate_js(call)
            except Exception:
                pass

    def set_busy(self, busy: bool) -> None:
        self._js("setBusy", busy)

    def _on_agent_event(self, kind: str, data: dict) -> None:
        if kind == "tool_call":
            self._js("addMessage", "tool", f"{data['name']}({data.get('summary', '')})")

    # ---- lifecycle ----------------------------------------------------
    def _on_loaded(self) -> None:
        self._flush()

    def _background(self) -> None:
        self.controller.subscribe(lambda s, t: self._js("setState", s, t))
        self.controller.subscribe_messages(lambda r, t: self._js("addMessage", r, t))
        productivity.on_timer_fire.append(lambda msg: (self.controller.emit_message("assistant", msg),
                                                       tts.speak(f"{Config.USER_NAME}, {msg}")))
        threading.Thread(target=_voice_worker, args=(self.agent, self.controller), daemon=True).start()

    def _stop(self) -> None:
        if self.window is not None:
            try:
                self.window.destroy()
            except Exception:
                pass

    def run(self) -> None:
        self.controller.on_stop = self._stop
        bridge = Bridge(self.controller, self.agent, self)
        self.window = webview.create_window(
            Config.ASSISTANT_NAME,
            url=str(WEB_DIR / "index.html"),
            js_api=bridge,
            width=460,
            height=720,
            min_size=(380, 520),
            background_color="#0b0d12",
            text_select=True,
        )
        self.window.events.loaded += self._on_loaded
        try:
            webview.start(self._background)
        finally:
            self.controller.on_stop = None
            self.controller._stop_event.set()
            tts.stop()


def run_desktop_app() -> None:
    DesktopApp().run()
