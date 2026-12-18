"""Jarvis desktop app — a proper macOS window (Dock icon, Cmd+Tab, chat transcript, sessions & memory).

Built with a native WebKit window via pywebview, an HTML/CSS/JS front-end, and a
Python bridge (js_api). The background voice worker streams its live state,
latency-accurate microphone status, and transcript into the window.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
from pathlib import Path

import webview

from .. import memory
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
        self._run_seq = 0
        self._run_seq_lock = threading.Lock()

    def _next_run_seq(self) -> int:
        with self._run_seq_lock:
            self._run_seq += 1
            return self._run_seq

    def get_info(self) -> dict:
        sessions = memory.list_sessions()
        return {
            "name": Config.ASSISTANT_NAME,
            "user": Config.USER_NAME,
            "state": self._c.state,
            "status": self._c.status_text,
            "current_session_id": self._agent.session_id,
            "sessions": sessions,
            "messages": memory.get_session_messages(self._agent.session_id),
            "memories": memory.all_facts_detailed(),
        }

    def send_text(self, text: str, speak: bool = True) -> None:
        text = (text or "").strip()
        if not text:
            return
        my_seq = self._next_run_seq()
        self._c.set_busy(True)
        self._c.set_mcq_waiting(False)
        self._agent.cancel()
        tts.stop()
        threading.Thread(target=self._run_typed, args=(text, speak, my_seq), daemon=True).start()

    def _run_typed(self, text: str, speak: bool, run_seq: int) -> None:
        self._c.emit_message("user", text)
        self._app.set_busy(True)
        self._c.set_thinking("🧠 Thinking...")
        cancelled = False
        last_ran_tools = False
        last_failed = False
        has_mcq = False
        answer = ""
        try:
            try:
                with self._c.agent_lock:
                    if run_seq != self._run_seq:
                        return
                    answer = self._agent.run(text)
                    cancelled = self._agent.last_cancelled
                    last_ran_tools = self._agent.last_ran_tools
                    last_failed = self._agent.last_failed
            except Exception as e:  # noqa: BLE001
                answer = f"Sorry, something went wrong: {e}"
            if run_seq != self._run_seq:
                return
            has_mcq = "[[JARVIS_MCQ:" in (answer or "")
            if not cancelled:
                self._c.emit_message("assistant", answer)
                if has_mcq:
                    self._c.set_mcq_waiting(True, "📋 Pick options above")
                elif speak and (not last_ran_tools or last_failed):
                    self._c.set_speaking("🔊 Speaking...")
                    tts.speak(answer)
            self._app.set_busy(False)
            self._app.refresh_sessions()
        finally:
            if run_seq == self._run_seq:
                self._c.set_busy(False)
        if run_seq != self._run_seq or (has_mcq and not cancelled):
            return
        if not self._c.is_paused() and not self._c.is_stopped():
            self._c.set_opening_mic("⏳ Opening mic...")
        elif self._c.is_paused():
            self._app._js("setState", VoiceController.STATE_PAUSED, "🎙️ Mic Off")

    def toggle_mic(self) -> dict:
        self._c.toggle_pause()
        return {"state": self._c.state, "status": self._c.status_text}

    def stop_command(self) -> dict:
        self._next_run_seq()
        self._agent.cancel()
        tts.stop()
        self._app.set_busy(False)
        self._c.emit_message("system", "Command stopped.")
        if self._c.is_paused():
            self._app._js("setState", VoiceController.STATE_PAUSED, "🎙️ Mic Off")
        elif not self._c.is_stopped():
            self._c.set_opening_mic("⏳ Opening mic...")
        return {"state": self._c.state, "status": self._c.status_text}

    def stop_speaking(self) -> dict:
        tts.stop()
        if self._c.state == VoiceController.STATE_SPEAKING:
            if self._c.is_paused():
                self._c.pause()
            elif not self._c.is_stopped():
                self._c.set_listening("🎙️ Mic live — Speak now")
        return {"state": self._c.state, "status": self._c.status_text}

    # ---- Sessions -----------------------------------------------------
    def create_session(self) -> dict:
        sess = memory.create_session("New Chat")
        self._agent.load_session(sess["id"])
        return {
            "current_session_id": sess["id"],
            "sessions": memory.list_sessions(),
            "messages": [],
        }

    def select_session(self, session_id: str) -> dict:
        sid = (session_id or "").strip()
        if not sid:
            return self.get_info()
        self._agent.load_session(sid)
        return {
            "current_session_id": sid,
            "sessions": memory.list_sessions(),
            "messages": memory.get_session_messages(sid),
        }

    def delete_session(self, session_id: str) -> dict:
        sid = (session_id or "").strip()
        if sid:
            memory.delete_session(sid)
        sessions = memory.list_sessions()
        if not sessions:
            created = memory.create_session("New Chat")
            sessions = [created]
        next_id = self._agent.session_id
        if next_id == sid or not any(s["id"] == next_id for s in sessions):
            next_id = sessions[0]["id"]
        self._agent.load_session(next_id)
        return {
            "current_session_id": next_id,
            "sessions": memory.list_sessions(),
            "messages": memory.get_session_messages(next_id),
        }

    # ---- Long-term Memory ---------------------------------------------
    def list_memories(self) -> list[dict]:
        return memory.all_facts_detailed()

    def add_memory(self, key: str, value: str) -> list[dict]:
        k = (key or "").strip()
        v = (value or "").strip()
        if k and v:
            memory.remember(k, v)
        return memory.all_facts_detailed()

    def delete_memory(self, key: str) -> list[dict]:
        k = (key or "").strip()
        if k:
            memory.forget(k)
        return memory.all_facts_detailed()

    # ---- Attachments (PDFs / Images / Docs) ---------------------------
    def open_file(self, path: str) -> str:
        p = Path(os.path.expandvars((path or "").strip())).expanduser()
        if not p.exists():
            return f"File not found: {p}"
        subprocess.run(["open", str(p)], check=False)
        return f"Opened {p}"

    def read_image_data_url(self, path: str) -> str:
        p = Path(os.path.expandvars((path or "").strip())).expanduser()
        if not p.is_file():
            return ""
        ext = p.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime = mime_map.get(ext)
        if not mime:
            return ""
        try:
            if p.stat().st_size > 10 * 1024 * 1024:
                return ""
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
        except Exception:
            return ""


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

    def refresh_sessions(self) -> None:
        self._js("setSessions", memory.list_sessions(), self.agent.session_id)

    def _on_agent_event(self, kind: str, data: dict) -> None:
        if kind == "plan" and data.get("steps"):
            steps = data["steps"]
            current = data.get("current", 0)
            total = len(steps)
            if current and current < total:
                head = f"Plan ({current}/{total} done) → now: {steps[current]}"
            elif current >= total:
                head = f"Plan complete ({total}/{total})"
            else:
                head = "Plan: " + " → ".join(steps[:6])
            self._js("addMessage", "system", head)
        elif kind == "tool_call":
            self._js("addMessage", "tool", f"{data['name']}({data.get('summary', '')})")

    # ---- lifecycle ----------------------------------------------------
    def _on_loaded(self) -> None:
        self._flush()

    def _on_controller_message(self, role: str, text: str) -> None:
        self._js("addMessage", role, text)
        if role in ("user", "assistant"):
            self.refresh_sessions()

    def _apply_mac_app_icon(self) -> None:
        """Apply custom Jarvis icon in the macOS Dock even if launched directly via python main.py."""
        try:
            import AppKit

            root = Path(__file__).resolve().parent.parent.parent
            for cand in (root / "assets" / "app_icon.png", WEB_DIR / "icon.png"):
                if cand.is_file():
                    img = AppKit.NSImage.alloc().initWithContentsOfFile_(str(cand))
                    if img is not None:
                        AppKit.NSApplication.sharedApplication().setApplicationIconImage_(img)
                    break
        except Exception:
            pass

    def _background(self) -> None:
        self._apply_mac_app_icon()
        self.controller.subscribe(lambda s, t: self._js("setState", s, t))
        self.controller.subscribe_messages(self._on_controller_message)
        try:
            from ..tools import killswitch, screen_watcher, ui_controller
            from ..voice import live_stt

            killswitch.register_callback(self.agent.cancel)
            killswitch.register_callback(ui_controller.cancel_ui_automation)
            killswitch.register_callback(tts.stop)
            killswitch.start()
            screen_watcher.start()
            live_stt.preload_partial_model()
        except Exception:
            pass
        # Pre-warm local Ollama/MLX fallback model in background so it responds in ~180ms when needed
        def _warm_local_llm() -> None:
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
        threading.Thread(target=_warm_local_llm, name="jarvis-warm-llm", daemon=True).start()
        productivity.on_timer_fire.append(
            lambda msg: (
                self.controller.emit_message("assistant", msg),
                tts.speak(f"{Config.USER_NAME}, {msg}"),
            )
        )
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
            width=900,
            height=700,
            min_size=(680, 520),
            background_color="#090b10",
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
