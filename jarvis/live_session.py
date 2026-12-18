"""Gemini Live audio+video WebSocket session (mic PCM + screen frames, native voice, tool calls)."""
from __future__ import annotations

import asyncio
import base64
import difflib
import json
import queue
import re
import ssl
import sys
import threading
import time
from typing import Callable

import certifi

from . import direct_brain
from .config import Config
from .tools import killswitch, native_ax, ui_controller

_WS_URL_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
_MIC_RATE = 16_000
_MIC_CHUNK = 640  # 40ms
_OUT_RATE = 24_000

_LIVE_SYSTEM_PROMPT = """You are Jarvis, a real-time macOS computer-use collaborator (Skydive / Freefall architecture).
You hear the user LIVE and continuously see their Mac screen (~1 fps; the newest frame is the current screen).

Act immediately with `act` as soon as the user's request is clear.
Keep spoken replies ultra-brief (2-6 words) and never read out coordinates.

Tool 1 — `act(lines)` for FAST direct UI actions (one command per item):
- open "App or URL"                (open/focus any Mac app or URL: open "Spotify", open "https://www.google.com/travel/flights")
- click @"target"                  (PREFERRED! Locate visible button/icon/text by name and click it accurately)
- double @"target"                 (locate visible song row/file/item by name and double-click to play/open)
- move @"target"                   (hover over a visible target to reveal hover-only buttons/menus)
- type @"target" "text"            (ATOMIC! Click target input, clear it, and type text in ONE step)
- type_enter @"target" "text"      (ATOMIC! Click target input, clear, type text, and press Return)
- select @"target" "text"          (AUTOCOMPLETE! Click combobox like Google Flights/Maps, clear, type text, wait, and pick top dropdown suggestion)
- click X Y [left|right]           (fallback only if target has no text/icon label; X Y on 0-1000 grid)
- double X Y | move X Y            (fallback coordinates on 0-1000 grid)
- drag X1 Y1 X2 Y2                 (drag windows, sliders, files, or draw)
- scroll X Y DY                    (DY > 0 scrolls down, DY < 0 scrolls up)
- type "text"                      (type verbatim into the currently focused field)
- press KEY[+KEY]                  (e.g. press cmd+t, press cmd+l, press return, press down, press escape)
- wait MS                          (e.g. wait 400)

Tool 2 — `web_search(query)` for INSTANT live web facts/prices/URLs (~0.8s, no browser needed):
- Use for quick price checks, flight fare lookups, news, weather, or finding a direct URL before opening it.

Tool 3 — `delegate(task)` ONLY for non-GUI / heavy workspace tasks (runs Model 2 Worker Agent):
- Use `delegate(task)` ONLY for:
  * Coding, editing files, running terminal/shell commands, creating PDFs/documents/images
  * Checking/sending emails, WhatsApp/iMessage, Calendar, Reminders, searching local files, or saving memory
  * Deep multi-tab research ("open 5 tabs about X")
- NEVER delegate interactive browser tasks (Google Flights, YouTube, Spotify, shopping, filling forms) — do those directly yourself with `act` + `web_search` because you see the screen live!

CRITICAL RULES FOR SMOOTH, FAST EXECUTION:
1. USE ATOMIC COMMANDS: Prefer `type @"Where to?" "Bengaluru"`, `select @"Where to?" "Bengaluru"`, or `type_enter @"Search" "lofi"` instead of separate click + type calls!
2. NEVER GUESS COORDINATES when a visible label exists. If `@"target"` returns TARGET_NOT_FOUND with `visible=[...]`, pick the exact label from `visible=[...]`.
3. DICTATION RULE: Whenever the user says "type ...", "write ...", or "type in <App> ...", ALWAYS call `act` with `type "<exact text>"` VERBATIM — even if it is a question!
4. SPOTIFY RULE: `open "spotify:search:<query>"` -> `wait 1000` -> `double @"<visible song title>"`.
5. BROWSER RULE: If a browser is NOT frontmost, call `open "Google Chrome"` (or `"Brave Browser"`) + `wait 350` before `press cmd+l` / `type "<url>"` / `press return`. If a browser IS frontmost, stay in the current tab with `press cmd+l` unless the user asks for a new tab.
6. BATCH 2-4 confident commands per `act` call (e.g. open URL + wait, or fill two form fields), then check the fresh screen frame returned after `act` before acting again.
7. Never send messages, delete files, or complete purchases/bookings unless explicitly confirmed.
"""

_LIVE_TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "act",
                "description": (
                    'Execute macOS actions in order: open "App/URL", click @"target", double @"target", '
                    'type @"target" "text", type_enter @"target" "text", select @"target" "text", '
                    'type "text", press KEY+KEY, drag, scroll, wait. Prefer @"target" over raw X Y!'
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lines": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": 'Ordered command lines, e.g. [\'select @"Where to?" "Bengaluru"\', \'click @"Search"\'].',
                        }
                    },
                    "required": ["lines"],
                },
            },
            {
                "name": "web_search",
                "description": "Fast live web search for prices, flight fares, facts, or URLs (~0.8s).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise web search query.",
                        }
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "delegate",
                "description": (
                    "Hand a non-GUI or heavy task to Jarvis's Worker Agent: coding in VS Code, reading/creating "
                    "files or PDFs, shell commands, emails, WhatsApp, reminders, calendar, memory, or multi-tab research."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "Clear full description of the task for the Worker Agent.",
                        }
                    },
                    "required": ["task"],
                },
            },
        ]
    }
]

_AT_REF_RE = re.compile(r'^(click|double|dblclick|move|hover)\s+@(?:"([^"]+)"|\'([^\']+)\'|(.+))$', re.I)
_AT_TYPE_RE = re.compile(
    r'^(type_enter|type|select)\s+@(?:"([^"]+)"|\'([^\']+)\')\s+(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'|(.+))$',
    re.I,
)


def _rank_target_candidates(
    target_desc: str, cands: list[tuple[str, int, int, int | None]]
) -> list[tuple[float, int, int, int | None, str]]:
    q = re.sub(r"\s+", " ", (target_desc or "").strip().lower())
    q_words = [w for w in re.findall(r"[a-z0-9]+", q) if w not in ("the", "button", "icon", "link", "field", "box")]
    ranked: list[tuple[float, int, int, int | None, str]] = []
    for label, x, y, ax_id in cands:
        low = re.sub(r"\s+", " ", (label or "").strip().lower())
        if not low:
            continue
        if q == low:
            sc = 1.0
        elif q in low:
            sc = 0.94
        elif q_words and all(w in low for w in q_words):
            sc = 0.88
        else:
            sc = difflib.SequenceMatcher(None, q, low).ratio()
            if q_words:
                hits = sum(1 for w in q_words if w in low)
                sc = max(sc, 0.72 * (hits / len(q_words)))
        ranked.append((sc, x, y, ax_id, label))
    ranked.sort(key=lambda t: t[0], reverse=True)
    return ranked


def _resolve_semantic_target_with_feedback(
    target_desc: str,
) -> tuple[tuple[int, int, int | None, str] | None, list[str]]:
    """Resolve @"target" to real screen coords; on miss, return near-miss labels for self-correction."""
    q = re.sub(r"\s+", " ", (target_desc or "").strip().lower())
    if not q:
        return None, []
    _, ax_els = native_ax.get_front_ax_elements(max_elements=60, timeout_sec=0.2)
    ax_cands = [
        (str(e.get("label") or ""), int(e["x"]), int(e["y"]), e.get("ax_id"))
        for e in ax_els
        if e.get("label") and "x" in e and "y" in e
    ]
    ranked = _rank_target_candidates(q, ax_cands)
    if ranked and ranked[0][0] >= 0.82:
        _, x, y, ax_id, label = ranked[0]
        return (x, y, ax_id, label), []

    ui = ui_controller.inspect_ui(max_elements=80, max_ocr=100, include_icons=True)
    all_cands: list[tuple[str, int, int, int | None]] = list(ax_cands)
    for e in ui.get("elements") or []:
        if e.get("label") and "x" in e and "y" in e:
            all_cands.append((str(e["label"]), int(e["x"]), int(e["y"]), e.get("ax_id")))
    for ic in ui.get("icons") or []:
        if ic.get("label") and "x" in ic and "y" in ic:
            all_cands.append((str(ic["label"]), int(ic["x"]), int(ic["y"]), None))
    for o in ui.get("ocr_text") or []:
        if o.get("text") and "x" in o and "y" in o:
            all_cands.append((str(o["text"]), int(o["x"]), int(o["y"]), None))

    ranked = _rank_target_candidates(q, all_cands)
    if ranked and ranked[0][0] >= 0.58:
        _, x, y, ax_id, label = ranked[0]
        return (x, y, ax_id, label), []
    seen: set[str] = set()
    near: list[str] = []
    for _, _, _, _, label in ranked:
        key = label.strip().lower()
        if key and key not in seen:
            seen.add(key)
            near.append(label.strip()[:40])
        if len(near) >= 5:
            break
    return None, near


class GeminiLiveRunner:
    """Runs an always-on Gemini Live audio+video session in a background thread."""

    def __init__(
        self,
        agent=None,
        on_status: Callable[[str, str], None] | None = None,
        on_transcript: Callable[[str, str], None] | None = None,
    ) -> None:
        self._agent = agent
        self._on_status = on_status or (lambda _s, _t: None)
        self._on_transcript = on_transcript or (lambda _r, _t: None)
        self._stop = threading.Event()
        self._mic_muted = threading.Event()
        if Config.LIVE_PUSH_TO_TALK:
            self._mic_muted.set()  # Start muted in Push-to-Talk mode (hold Control to talk!)
        self._ptt_trailing_silence = 0
        self._ptt_stream_end = threading.Event()
        self._speaker_clear = threading.Event()
        self._text_q: queue.Queue[str] = queue.Queue()
        self._audio_out_q: queue.Queue[bytes] = queue.Queue(maxsize=250)
        self._speaker_active_until: float = 0.0
        self._video_active_until: float = 0.0
        self._thread: threading.Thread | None = None
        self._spk_thread: threading.Thread | None = None
        self._active_cancel = threading.Event()

    def set_muted(self, muted: bool) -> None:
        if muted:
            self._mic_muted.set()
            lbl = "⚡ Live · Hold ⌃ to talk" if Config.LIVE_PUSH_TO_TALK else "🔇 Mic Off (Live)"
            self._on_status("paused", lbl)
        else:
            self._mic_muted.clear()
            self._on_status("listening", "⚡ Live · Watching & Listening")

    def ptt_start(self) -> None:
        """Push-to-Talk pressed (Control): unmute mic immediately & interrupt speaker."""
        if not Config.LIVE_PUSH_TO_TALK:
            return
        self._clear_speaker()
        self._speaker_active_until = 0.0
        self._ptt_trailing_silence = 0
        self._video_active_until = time.monotonic() + 30.0
        self._mic_muted.clear()
        self._on_status("listening", "🎙 Listening (⌃)…")

    def ptt_end(self) -> None:
        """Push-to-Talk released (Control): send official audioStreamEnd so Gemini responds immediately."""
        if not Config.LIVE_PUSH_TO_TALK:
            return
        self._ptt_trailing_silence = 4  # ~160ms tail then explicit audioStreamEnd
        self._ptt_stream_end.set()
        self._video_active_until = time.monotonic() + 10.0
        self._mic_muted.set()
        self._on_status("thinking", "⚡ Processing…")
        # Auto-reset pill if nothing was heard (e.g. accidental brief tap)
        def _reset_if_idle():
            time.sleep(3.5)
            if self._mic_muted.is_set() and not self._stop.is_set():
                lbl = "⚡ Live · Hold ⌃ to talk" if Config.LIVE_PUSH_TO_TALK else "🔇 Mic Off (Live)"
                self._on_status("paused", lbl)
        threading.Thread(target=_reset_if_idle, daemon=True).start()

    def is_muted(self) -> bool:
        return self._mic_muted.is_set()

    def send_text(self, text: str) -> None:
        t = (text or "").strip()
        if t:
            self._video_active_until = time.monotonic() + 10.0
            self._text_q.put(t)

    def cancel_current(self) -> None:
        self._active_cancel.set()
        self._clear_speaker()
        ui_controller.cancel_ui_automation()
        if self._agent is not None:
            try:
                self._agent.cancel()
            except Exception:
                pass

    def _clear_speaker(self) -> None:
        self._speaker_clear.set()
        while True:
            try:
                self._audio_out_q.get_nowait()
            except queue.Empty:
                break

    def start(self) -> bool:
        if not Config.GEMINI_API_KEY:
            print("[live] GEMINI_API_KEY not set; cannot start Gemini Live mode.", file=sys.stderr)
            return False
        self._stop.clear()
        self._spk_thread = threading.Thread(target=self._speaker_loop, name="jarvis-live-spk", daemon=True)
        self._spk_thread.start()
        self._thread = threading.Thread(target=self._run_loop, name="jarvis-live-ws", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.cancel_current()

    def _speaker_loop(self) -> None:
        pa = None
        stream = None
        try:
            import pyaudio

            pa = pyaudio.PyAudio()
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=_OUT_RATE,
                output=True,
                frames_per_buffer=1024,
            )
            while not self._stop.is_set():
                try:
                    chunk = self._audio_out_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if self._speaker_clear.is_set():
                    self._speaker_clear.clear()
                    continue
                if chunk:
                    # Mark speaker active so MacBook mic doesn't feed Jarvis's own voice back in
                    self._speaker_active_until = time.monotonic() + (len(chunk) / (_OUT_RATE * 2.0)) + 0.30
                    stream.write(chunk)
        except Exception as e:
            print(f"[live] Speaker unavailable: {e}", file=sys.stderr)
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            try:
                if pa is not None:
                    pa.terminate()
            except Exception:
                pass

    def _run_loop(self) -> None:
        asyncio.run(self._async_main())

    def _execute_tool_lines(self, lines: list[str]) -> str:
        """Execute `act(lines)` synchronously using universal primitives + Skydive Virtual Cursor."""
        self._active_cancel.clear()
        ui_controller.clear_ui_cancel()
        sw, sh = ui_controller.screen_size()
        _, ax_els = native_ax.get_front_ax_elements(max_elements=40, timeout_sec=0.2)
        ax_map = {idx: el for idx, el in enumerate(ax_els[:40], start=1)}

        results: list[str] = []
        killswitch.set_agent_acting(True)
        try:
            for raw_line in lines[:20]:
                if self._stop.is_set() or self._active_cancel.is_set() or ui_controller.is_ui_cancelled():
                    results.append("stopped_by_user")
                    break
                line_s = str(raw_line).strip()
                # Atomic semantic typing/autocomplete: type @"target" "text" | type_enter @"target" "text" | select @"target" "text"
                m_type = _AT_TYPE_RE.match(line_s)
                if m_type:
                    verb = m_type.group(1).lower()
                    desc = (m_type.group(2) or m_type.group(3) or "").strip()
                    txt = (m_type.group(4) or m_type.group(5) or m_type.group(6) or "").replace('\\"', '"').strip()
                    resolved, near = _resolve_semantic_target_with_feedback(desc)
                    if not resolved and not self._stop.is_set() and not self._active_cancel.is_set():
                        time.sleep(0.25)
                        resolved, near = _resolve_semantic_target_with_feedback(desc)
                    if not resolved:
                        hint = f" | visible={near}" if near else ""
                        results.append(f"TARGET_NOT_FOUND: {desc!r}{hint}")
                        print(f"[live-act] {line_s} -> TARGET_NOT_FOUND{hint}", file=sys.stderr)
                        continue
                    rx, ry, rax_id, rlbl = resolved
                    self._on_status("thinking", f"⚡ {verb} '{rlbl[:22]}' <- '{txt[:18]}'")
                    act_res = ui_controller.exec_actions([{
                        "type": "type_at",
                        "x": rx,
                        "y": ry,
                        "ax_id": rax_id,
                        "text": txt,
                        "clear": True,
                        "press_enter": verb == "type_enter",
                    }])
                    if verb == "select" and not act_res.get("cancelled"):
                        time.sleep(0.4)
                        ui_controller.exec_actions([
                            {"type": "press", "key": "down"},
                            {"type": "wait", "seconds": 0.08},
                            {"type": "press", "key": "enter"},
                        ])
                        msg_s = f"Selected '{txt}' in {rlbl[:26]}"
                    else:
                        msg_s = str(act_res.get("reply") or act_res.get("problem") or f"Typed '{txt}'")
                    results.append(msg_s)
                    print(f"[live-act] {line_s} -> {msg_s}", file=sys.stderr)
                    continue

                # Freefall-style semantic target resolution: click @"target" / double @"target" / move @"target"
                m_at = _AT_REF_RE.match(line_s)
                if m_at:
                    verb = m_at.group(1).lower()
                    desc = (m_at.group(2) or m_at.group(3) or m_at.group(4) or "").strip()
                    resolved, near = _resolve_semantic_target_with_feedback(desc)
                    if not resolved and not self._stop.is_set() and not self._active_cancel.is_set():
                        time.sleep(0.3)  # UI may still be animating after open/wait
                        resolved, near = _resolve_semantic_target_with_feedback(desc)
                    if not resolved:
                        hint = f" | visible={near}" if near else ""
                        results.append(f"TARGET_NOT_FOUND: {desc!r}{hint}")
                        print(f"[live-act] {line_s} -> TARGET_NOT_FOUND{hint}", file=sys.stderr)
                        continue
                    rx, ry, rax_id, rlbl = resolved
                    from . import policy
                    if verb in ("click", "double", "dblclick"):
                        blocked = policy.is_sensitive_ui_action("click", rlbl)
                        if blocked:
                            results.append(f"BLOCKED_NEEDS_CONFIRM: {blocked}")
                            break
                    op = "move" if verb in ("move", "hover") else "double" if verb in ("double", "dblclick") else "click"
                    payload = {"op": op, "x": rx, "y": ry, "ax_id": rax_id, "label": rlbl}
                    self._on_status("thinking", f"⚡ {op} '{rlbl[:28]}'")
                    res = direct_brain._execute_cmd(payload)
                    results.append(f"{res} ({rlbl[:30]})")
                    print(f"[live-act] {line_s} -> {res} ({rlbl[:30]})", file=sys.stderr)
                    continue

                kind, payload = direct_brain.parse_universal_line(line_s, ax_map, sw, sh)
                if kind == "blocked":
                    results.append(f"BLOCKED_NEEDS_CONFIRM: {payload}")
                    break
                if kind == "cmd" and isinstance(payload, dict):
                    self._on_status("thinking", f"⚡ {str(raw_line)[:44]}")
                    res = direct_brain._execute_cmd(payload)
                    results.append(res)
                    print(f"[live-act] {raw_line} -> {res}", file=sys.stderr)
                elif kind == "done":
                    results.append(f"done: {payload}")
                    break
        finally:
            killswitch.set_agent_acting(False)
            if not self._mic_muted.is_set() and not self._stop.is_set():
                self._on_status("listening", "⚡ Live · Watching & Listening")
        return "; ".join(results) if results else "no_op"

    async def _async_main(self) -> None:
        from websockets.asyncio.client import connect

        url = f"{_WS_URL_BASE}?key={Config.GEMINI_API_KEY}"
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        model = Config.GEMINI_LIVE_MODEL or "gemini-4-live"
        resumption_handle: str | None = None

        while not self._stop.is_set():
            try:
                self._on_status("opening_mic", f"⚡ Connecting {model}…")
                async with connect(url, ssl=ssl_ctx, open_timeout=10, max_size=8 * 1024 * 1024) as ws:
                    setup: dict = {
                        "model": f"models/{model}",
                        "generationConfig": {"responseModalities": ["AUDIO"]},
                        "systemInstruction": {"parts": [{"text": _LIVE_SYSTEM_PROMPT}]},
                        "tools": _LIVE_TOOLS,
                        "outputAudioTranscription": {},
                        "inputAudioTranscription": {},
                        "realtimeInputConfig": {
                            "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
                        },
                        "contextWindowCompression": {"slidingWindow": {}},
                        "sessionResumption": {"handle": resumption_handle} if resumption_handle else {},
                    }
                    await ws.send(json.dumps({"setup": setup}))
                    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                    if "setupComplete" not in first:
                        print(f"[live] Unexpected setup reply: {str(first)[:160]}", file=sys.stderr)
                    print(f"[live] Connected to {model} (audio+video WebSocket live!)", file=sys.stderr)
                    if self._mic_muted.is_set():
                        lbl = "⚡ Live · Hold ⌃ to talk" if Config.LIVE_PUSH_TO_TALK else "🔇 Mic Off (Live)"
                        self._on_status("paused", lbl)
                    else:
                        self._on_status("listening", "⚡ Live · Watching & Listening")

                    # Shared send lock so audio, video, text, and toolResponse don't interleave improperly
                    send_lock = asyncio.Lock()

                    async def _send_json(obj: dict) -> None:
                        async with send_lock:
                            await ws.send(json.dumps(obj))

                    async def _mic_task() -> None:
                        pa = None
                        stream = None
                        try:
                            import pyaudio

                            pa = pyaudio.PyAudio()
                            stream = pa.open(
                                format=pyaudio.paInt16,
                                channels=1,
                                rate=_MIC_RATE,
                                input=True,
                                frames_per_buffer=_MIC_CHUNK,
                            )
                            loop = asyncio.get_running_loop()
                            while not self._stop.is_set():
                                pcm = await loop.run_in_executor(
                                    None, stream.read, _MIC_CHUNK, False
                                )
                                if self._mic_muted.is_set():
                                    if self._ptt_trailing_silence > 0:
                                        self._ptt_trailing_silence -= 1
                                        pcm = b"\x00" * (_MIC_CHUNK * 2)
                                    elif self._ptt_stream_end.is_set():
                                        self._ptt_stream_end.clear()
                                        await _send_json({"realtimeInput": {"audioStreamEnd": True}})
                                        continue
                                    else:
                                        continue
                                elif time.monotonic() < self._speaker_active_until:
                                    continue
                                await _send_json({
                                    "realtimeInput": {
                                        "audio": {
                                            "mimeType": f"audio/pcm;rate={_MIC_RATE}",
                                            "data": base64.b64encode(pcm).decode("ascii"),
                                        }
                                    }
                                })
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            print(f"[live] Mic stream error: {e}", file=sys.stderr)
                        finally:
                            try:
                                if stream is not None:
                                    stream.stop_stream()
                                    stream.close()
                            except Exception:
                                pass
                            try:
                                if pa is not None:
                                    pa.terminate()
                            except Exception:
                                pass

                    async def _video_task() -> None:
                        """Stream <=1 FPS change-gated JPEG frames ONLY when mic is active or right after a command."""
                        last_hash: bytes | None = None
                        last_sent = 0.0
                        was_idle = True
                        loop = asyncio.get_running_loop()
                        while not self._stop.is_set():
                            try:
                                now = time.monotonic()
                                if self._mic_muted.is_set() and now > self._video_active_until:
                                    was_idle = True
                                    await asyncio.sleep(0.25)
                                    continue
                                if was_idle:
                                    last_hash = None  # Force fresh frame immediately on wake
                                    was_idle = False
                                cur_h = await loop.run_in_executor(None, native_ax.capture_frame_hash)
                                changed = (
                                    last_hash is None
                                    or cur_h is None
                                    or native_ax.frames_differ(last_hash, cur_h, threshold=2.0)
                                    or (now - last_sent) > 6.0
                                )
                                if changed:
                                    shot = await loop.run_in_executor(
                                        None, ui_controller.capture_screen_jpeg, 55, 896
                                    )
                                    if shot is not None:
                                        jpg = shot[0]
                                        await _send_json({
                                            "realtimeInput": {
                                                "video": {
                                                    "mimeType": "image/jpeg",
                                                    "data": base64.b64encode(jpg).decode("ascii"),
                                                }
                                            }
                                        })
                                        last_hash = cur_h
                                        last_sent = time.monotonic()
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                pass
                            await asyncio.sleep(1.0)

                    async def _text_task() -> None:
                        while not self._stop.is_set():
                            try:
                                txt = self._text_q.get_nowait()
                            except queue.Empty:
                                await asyncio.sleep(0.1)
                                continue
                            self._on_status("thinking", f"🧠 {txt[:42]}")
                            await _send_json({
                                "clientContent": {
                                    "turns": [{"role": "user", "parts": [{"text": txt}]}],
                                    "turnComplete": True,
                                }
                            })

                    async def _recv_task() -> None:
                        nonlocal resumption_handle
                        last_act_sig = ""
                        last_act_t = 0.0
                        action_lock = asyncio.Lock()
                        active_tool_tasks: dict[str, asyncio.Task] = {}
                        loop = asyncio.get_running_loop()

                        async def _run_tool_call(cid: str, fname: str, lines: list[str]) -> None:
                            nonlocal last_act_sig, last_act_t
                            try:
                                self._video_active_until = time.monotonic() + 10.0
                                async with action_lock:
                                    sig = "|".join(str(x).strip().lower() for x in lines)
                                    now_t = time.monotonic()
                                    if sig and sig == last_act_sig and (now_t - last_act_t) < 6.0:
                                        out = "ALREADY_EXECUTED — do NOT repeat the same action; inspect the fresh screen frame now."
                                    else:
                                        last_act_sig = sig
                                        last_act_t = now_t
                                        before_h = await loop.run_in_executor(None, native_ax.capture_frame_hash)
                                        out = await loop.run_in_executor(
                                            None, self._execute_tool_lines, lines
                                        )
                                        # Smart frame-delta settle (returns as soon as UI updates, max 350ms!)
                                        deadline = time.monotonic() + 0.35
                                        while time.monotonic() < deadline:
                                            if self._active_cancel.is_set() or self._stop.is_set():
                                                break
                                            await asyncio.sleep(0.06)
                                            cur_h = await loop.run_in_executor(None, native_ax.capture_frame_hash)
                                            if cur_h is not None and native_ax.frames_differ(before_h, cur_h):
                                                await asyncio.sleep(0.08)
                                                break
                                        # Fast ~25ms in-memory Quartz capture synced BEFORE toolResponse!
                                        shot = await loop.run_in_executor(
                                            None, ui_controller.capture_screen_jpeg, 62, 1024
                                        )
                                        if shot is not None:
                                            await _send_json({
                                                "realtimeInput": {
                                                    "video": {
                                                        "mimeType": "image/jpeg",
                                                        "data": base64.b64encode(shot[0]).decode("ascii"),
                                                    }
                                                }
                                            })
                                        cur_app = await loop.run_in_executor(None, ui_controller.front_app)
                                        cur_win = await loop.run_in_executor(None, ui_controller._front_window_title)
                                        out = f"{out} | front_app={cur_app} | window={cur_win[:60]}"
                                    await _send_json({
                                        "toolResponse": {
                                            "functionResponses": [{
                                                "id": cid,
                                                "name": fname,
                                                "response": {"result": out},
                                            }]
                                        }
                                    })
                            except asyncio.CancelledError:
                                print(f"[live-act] Cancelled in-flight tool {cid} on barge-in!", file=sys.stderr)
                            finally:
                                active_tool_tasks.pop(cid, None)

                        async def _run_web_search_call(cid: str, query_text: str) -> None:
                            try:
                                self._on_status("thinking", f"🔍 {query_text[:44]}")
                                print(f"[live-search] {query_text}", file=sys.stderr)
                                from .tools import web as _web_tools
                                out = await loop.run_in_executor(None, _web_tools.web_search, query_text, 5)
                                out = str(out or "No results.")[:1200]
                                if not self._mic_muted.is_set() and not self._stop.is_set():
                                    self._on_status("listening", "⚡ Live · Watching & Listening")
                                await _send_json({
                                    "toolResponse": {
                                        "functionResponses": [{
                                            "id": cid,
                                            "name": "web_search",
                                            "response": {"result": out},
                                        }]
                                    }
                                })
                            except asyncio.CancelledError:
                                print(f"[live-search] Cancelled {cid} on barge-in!", file=sys.stderr)
                            finally:
                                active_tool_tasks.pop(cid, None)

                        async def _run_delegate_call(cid: str, task_text: str) -> None:
                            try:
                                self._on_status("thinking", f"🧠 {task_text[:44]}")
                                print(f"[live-delegate] Starting deep task: {task_text}", file=sys.stderr)
                                if self._agent is None:
                                    out = "Delegate unavailable: no agent configured."
                                else:
                                    out = await loop.run_in_executor(None, self._agent.run, task_text)
                                    out = str(out or "Completed.")[:600]
                                print(f"[live-delegate] Done: {out[:120]}", file=sys.stderr)
                                if not self._mic_muted.is_set() and not self._stop.is_set():
                                    self._on_status("listening", "⚡ Live · Watching & Listening")
                                await _send_json({
                                    "toolResponse": {
                                        "functionResponses": [{
                                            "id": cid,
                                            "name": "delegate",
                                            "response": {"result": out},
                                        }]
                                    }
                                })
                            except asyncio.CancelledError:
                                if self._agent is not None:
                                    self._agent.cancel()
                                print(f"[live-delegate] Cancelled {cid} on barge-in!", file=sys.stderr)
                            finally:
                                active_tool_tasks.pop(cid, None)

                        async for raw in ws:
                            if self._stop.is_set():
                                break
                            msg = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else {}

                            # Save session resumption handle for seamless reconnects
                            sru = msg.get("sessionResumptionUpdate")
                            if isinstance(sru, dict) and sru.get("newHandle"):
                                resumption_handle = str(sru["newHandle"])

                            # Native Gemini Live barge-in tool cancellation (<1ms!)
                            tcc = msg.get("toolCallCancellation")
                            if isinstance(tcc, dict):
                                cancel_ids = tcc.get("ids") or []
                                if cancel_ids:
                                    self.cancel_current()
                                    for cid in cancel_ids:
                                        t = active_tool_tasks.get(cid)
                                        if t is not None and not t.done():
                                            t.cancel()
                                continue

                            # Non-blocking concurrent tool execution so _recv_task NEVER freezes!
                            tc = msg.get("toolCall")
                            if isinstance(tc, dict):
                                for fc in tc.get("functionCalls") or []:
                                    cid = str(fc.get("id", ""))
                                    fname = str(fc.get("name", ""))
                                    fargs = fc.get("args") or {}
                                    if fname == "act":
                                        lines = list(fargs.get("lines") or [])
                                        t = asyncio.create_task(_run_tool_call(cid, fname, lines))
                                        active_tool_tasks[cid] = t
                                    elif fname == "web_search":
                                        q_txt = str(fargs.get("query") or "").strip()
                                        if q_txt:
                                            t = asyncio.create_task(_run_web_search_call(cid, q_txt))
                                            active_tool_tasks[cid] = t
                                    elif fname == "delegate":
                                        task_txt = str(fargs.get("task") or "").strip()
                                        if task_txt:
                                            t = asyncio.create_task(_run_delegate_call(cid, task_txt))
                                            active_tool_tasks[cid] = t
                                continue

                            sc = msg.get("serverContent")
                            if not isinstance(sc, dict):
                                continue

                            # Barge-in interruption: clear speaker buffer immediately!
                            if sc.get("interrupted"):
                                self._clear_speaker()
                                if not self._mic_muted.is_set():
                                    self._on_status("listening", "⚡ Live · Watching & Listening")

                            in_tr = sc.get("inputTranscription")
                            if isinstance(in_tr, dict) and in_tr.get("text"):
                                txt = str(in_tr["text"]).strip()
                                if txt:
                                    print(f"[live-you] {txt}", file=sys.stderr)
                                    self._on_transcript("user", txt)

                            out_tr = sc.get("outputTranscription")
                            if isinstance(out_tr, dict) and out_tr.get("text"):
                                txt = str(out_tr["text"]).strip()
                                if txt:
                                    self._on_status("speaking", f"🔊 {txt[:46]}")
                                    self._on_transcript("assistant", txt)

                            mt = sc.get("modelTurn")
                            if isinstance(mt, dict):
                                for part in mt.get("parts") or []:
                                    inline = part.get("inlineData") if isinstance(part, dict) else None
                                    if isinstance(inline, dict) and inline.get("data"):
                                        mime = str(inline.get("mimeType") or "")
                                        if "audio/pcm" in mime:
                                            pcm_out = base64.b64decode(inline["data"])
                                            try:
                                                self._audio_out_q.put_nowait(pcm_out)
                                            except queue.Full:
                                                pass

                            if sc.get("turnComplete"):
                                if self._mic_muted.is_set():
                                    lbl = "⚡ Live · Hold ⌃ to talk" if Config.LIVE_PUSH_TO_TALK else "🔇 Mic Off (Live)"
                                    self._on_status("paused", lbl)
                                else:
                                    self._on_status("listening", "⚡ Live · Watching & Listening")

                    tasks = [
                        asyncio.create_task(_mic_task()),
                        asyncio.create_task(_video_task()),
                        asyncio.create_task(_text_task()),
                        asyncio.create_task(_recv_task()),
                    ]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for p in pending:
                        p.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for d in done:
                        if not d.cancelled() and d.exception():
                            print(f"[live] Session ended: {d.exception()}", file=sys.stderr)
            except Exception as e:
                if "1008" in str(e) or "expired" in str(e).lower() or "not found" in str(e).lower():
                    resumption_handle = None
                print(f"[live] WebSocket reconnect after error: {e}", file=sys.stderr)
            if not self._stop.is_set():
                await asyncio.sleep(1.5)
