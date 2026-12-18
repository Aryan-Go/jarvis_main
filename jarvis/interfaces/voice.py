"""Hands-free speaking AI voice mode with Mac Notch Button control.

- Immediate voice order readiness upon launch (no typing or pressing Enter).
- Floating Mac Notch button + macOS Menu Bar item to Pause / Resume anytime.
- Voice commands for pausing, follow-up conversation, and tool confirmation.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time

from rich.console import Console
from rich.panel import Panel

from ..agent import Agent
from ..config import Config
from ..tools import productivity
from ..voice import stt, tts
from ..voice.wakeword import wait_for_wake_word
from .notch_ui import NotchUI, VoiceController

console = Console()

# Match only standalone sleep/pause/dismissal phrases (never commands like "pause the song").
SLEEP_WORDS = re.compile(
    r"^(?:hey\s+)?(?:jarvis[\s,]*)?(goodbye|bye|bye jarvis|see you|go to sleep|sleep now|take a break|stop listening|pause|pause jarvis|pause listening|pause assistant|stand by|dismissed|that's all for now)(?:[\s,]*jarvis)?[\s.!?]*$",
    re.I,
)
STOP_WORDS = re.compile(
    r"^(?:hey\s+)?(?:jarvis[\s,]*)?(stop|cancel|never ?mind|that's all|thank you|thanks|nothing|no thanks)(?:[\s,]*jarvis)?[\s.!?]*$",
    re.I,
)
TERMINATE_WORDS = re.compile(
    r"\b(shut ?down jarvis completely|terminate jarvis|kill jarvis|exit application|exit voice)\b",
    re.I,
)


def _chime(name: str = "Tink") -> None:
    try:
        subprocess.run(["afplay", f"/System/Library/Sounds/{name}.aiff"], timeout=1)
        time.sleep(0.08)
    except Exception:
        pass


_CONFIRM_YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|affirmative|go ahead|do it|please do|go for it|haan|han|ha)\b",
    re.I,
)
_CONFIRM_NO = re.compile(
    r"\b(no|nope|nah|cancel|don'?t|do not|stop|negative|never ?mind|not now)\b",
    re.I,
)


def _residual_words(heard: str, spoken: str) -> str:
    """Transcript words not from Jarvis's own spoken prompt (speaker bleed-through)."""
    prompt_words = set(re.findall(r"[a-z']+", spoken.lower()))
    return " ".join(
        w for w in re.findall(r"[a-z']+", heard.lower()) if w not in prompt_words
    )


def make_voice_confirm(controller: VoiceController):
    def voice_confirm(name: str, args: dict) -> bool:
        if controller.is_stopped():
            return False
        detail = str(
            args.get("message") or args.get("command") or args.get("subject") or args.get("path") or ""
        )[:100]
        clean_name = name.replace("_", " ")

        controller.set_confirm(f"❓ Confirm {clean_name}?")
        controller.emit_message("system", f"Confirm {clean_name}? Say yes or no. {detail}")
        console.print(f"[yellow]Confirm {name}{args}? (say yes / no)[/]")

        prompts = [f"Shall I {clean_name}, {detail}?".replace("  ", " ").strip()]
        if not detail:
            prompts = [f"Shall I {clean_name}?"]
        prompts.append("Are you still there?")

        for prompt in prompts:
            if controller.is_stopped() or controller.is_paused():
                tts.stop()
                return False
            tts.stop()  # clear any still-playing prompt from the previous pass

            controller.set_speaking(f"🔊 {clean_name}?")
            tts.speak(prompt)
            if controller.is_stopped() or controller.is_paused():
                tts.stop()
                return False

            tts.wait_until_silent(cooldown=0.35)
            _chime("Tink")
            time.sleep(0.15)

            announced = False

            def _on_ready() -> None:
                nonlocal announced
                if announced:
                    return
                announced = True
                controller.set_confirm(f"❓ {clean_name}? Say yes / no")
                controller.set_listening("🎙️ Say yes / no...")

            deadline = time.monotonic() + 7.0
            while time.monotonic() < deadline:
                if controller.is_stopped() or controller.is_paused():
                    tts.stop()
                    return False
                remaining = max(1.0, deadline - time.monotonic())
                heard = stt.listen(
                    timeout=remaining,
                    phrase_limit=5,
                    keep_short=True,
                    on_ready=_on_ready,
                    cancel_event=controller.get_confirm_cancel_event(),
                ).strip()
                if controller.is_stopped() or controller.is_paused():
                    tts.stop()
                    return False
                if not heard:
                    time.sleep(0.1)
                    continue
                console.print(f"[dim]heard: {heard}[/]")
                # Check direct transcript first; fall back to _residual_words if prompt words leaked
                answer = heard if (_CONFIRM_NO.search(heard) or _CONFIRM_YES.search(heard)) else _residual_words(heard, prompt)
                if not answer:
                    continue

                controller.emit_message("user", heard)

                if _CONFIRM_NO.search(answer):
                    tts.stop()
                    controller.emit_message("system", "🚫 Denied")
                    controller.set_speaking("🔊 Cancelled")
                    tts.speak("Okay, cancelled.")
                    tts.wait_until_silent(cooldown=0.25)
                    return False
                if _CONFIRM_YES.search(answer):
                    tts.stop()
                    controller.emit_message("system", "✅ Allowed")
                    return True
                # Unclear answer — tell the user and re-ask once.
                controller.emit_message("system", "❓ Didn't catch a yes or no — please answer again")
                break

        tts.stop()
        controller.set_speaking("🔇 No answer")
        controller.emit_message("system", "🔇 No answer heard — action skipped")
        tts.speak("I didn't catch an answer, so I won't do it.")
        return False

    return voice_confirm


def on_event(kind: str, data: dict) -> None:
    if kind == "tool_call":
        console.print(f"  [dim]⚙ {data['name']}({data.get('summary', '')})[/]")


def _voice_worker(agent: Agent, controller: VoiceController) -> None:
    """Background voice worker thread: handles listening, speech-to-text, LLM, and TTS."""
    # Preload Whisper model in background so first utterance is fast
    stt.preload()
    # Announce readiness
    controller.set_speaking("🔊 Jarvis online...")
    tts.speak(f"{Config.ASSISTANT_NAME} online. Ready for your order, {Config.USER_NAME}.")
    tts.wait_until_silent(cooldown=0.25)

    def _on_mic_ready() -> None:
        if not controller.is_paused() and not controller.is_stopped():
            controller.set_listening("🎙️ Mic live — Speak now")
            _chime("Tink")

    def _on_early_action(_kind: str, _target: str, label: str) -> None:
        if not controller.is_paused() and not controller.is_stopped():
            controller.set_listening(f"⚡ {label}…")
            console.print(f"[cyan]⚡ Early action while speaking: {label}[/]")

    def _listen_once(timeout: float = 8, silent: bool = False) -> str:
        if controller.is_paused() or controller.is_stopped() or controller.is_waiting_for_mcq() or controller.is_busy():
            return ""
        if not silent and controller.state != VoiceController.STATE_LISTENING:
            controller.set_opening_mic("⏳ Opening mic...")
        ready_cb = None if silent else _on_mic_ready
        if Config.LIVE_PARTIAL_STT:
            from ..voice import live_stt

            return live_stt.listen_streaming(
                timeout=timeout,
                on_ready=ready_cb,
                on_early_action=_on_early_action,
                cancel_event=controller.get_mic_cancel_event(),
            )
        return stt.listen(
            timeout=timeout,
            on_ready=ready_cb,
            cancel_event=controller.get_mic_cancel_event(),
        )

    is_first_order = True

    while not controller.is_stopped():
        try:
            # 0. While a typed/MCQ command is running or an MCQ card is open, keep mic suppressed
            if controller.is_busy():
                if controller.wait_while_busy():
                    break
                continue
            if controller.is_waiting_for_mcq():
                if controller.wait_while_mcq():
                    break
                continue

            # 1. If currently paused, wait here until the user clicks the mic toggle
            if controller.is_paused():
                stopped = controller.wait_if_paused()
                if stopped:
                    break
                # Resumed via button click!
                controller.check_immediate_listen()
                controller.set_opening_mic("⏳ Opening mic...")
                console.print("[green]🎙️ Resumed — Opening mic...[/]")
                text = _listen_once(timeout=8)

            elif is_first_order or controller.check_immediate_listen():
                # 2. Immediately ready upon file startup or "Listen Now" click
                is_first_order = False
                controller.set_opening_mic("⏳ Opening mic...")
                console.print("[bold green]🎙️ Jarvis opening mic — Wait for chime...[/]")
                text = _listen_once(timeout=8)

            else:
                # 3. Idle / standby waiting
                if Config.WAKE_WORD_ENGINE in ("openwakeword", "porcupine", "clap"):
                    if Config.WAKE_WORD_ENGINE == "clap":
                        controller.set_listening("👏 Clap twice or click mic")
                    else:
                        controller.set_listening(f"🎙️ Say 'Hey {Config.ASSISTANT_NAME}' or click mic")
                    woke = wait_for_wake_word(stop_event=controller.get_wake_interrupt_event())
                    if not woke:
                        # Interrupted by button click, pause, or quit
                        continue
                    controller.set_opening_mic("⏳ Opening mic...")
                    if Config.WAKE_WORD_ENGINE == "clap":
                        console.print("[green]👏 Double clap detected — Opening mic...[/]")
                    else:
                        console.print("[green]🎙️ Wake word detected — Opening mic...[/]")
                    text = _listen_once(timeout=7)
                else:
                    # Button-triggered or push mode
                    controller.set_listening("🎙️ Click mic to speak...")
                    controller.get_wake_interrupt_event().wait(timeout=1.0)
                    if controller.check_immediate_listen():
                        controller.set_opening_mic("⏳ Opening mic...")
                        text = _listen_once(timeout=7)
                    else:
                        continue

            # 4. Handle captured voice command & continuous listening loop
            empty_count = 0
            while not controller.is_paused() and not controller.is_stopped():
                if not text:
                    if controller.is_paused() or controller.is_stopped():
                        break
                    empty_count += 1
                    if Config.WAKE_WORD_ENGINE in ("clap", "openwakeword", "porcupine") and empty_count >= 2:
                        break
                    text = _listen_once(timeout=8)
                    continue
                empty_count = 0

                if controller.is_paused() or controller.is_stopped():
                    break

                console.print(f"[bold green]You:[/] {text}")
                controller.emit_message("user", text)

                # Check for explicit termination
                if TERMINATE_WORDS.search(text):
                    controller.set_speaking("🔊 Goodbye...")
                    tts.speak(f"Shutting down completely, {Config.USER_NAME}.")
                    controller.request_stop()
                    return

                if SLEEP_WORDS.search(text):
                    controller.set_speaking("🔊 Standing by...")
                    wake_hint = (
                        "clap twice"
                        if Config.WAKE_WORD_ENGINE == "clap"
                        else f"say 'Hey {Config.ASSISTANT_NAME}'"
                    )
                    tts.speak(f"Standing by. Just {wake_hint} or click the mic when you need me, {Config.USER_NAME}.")
                    if Config.WAKE_WORD_ENGINE in ("clap", "openwakeword", "porcupine"):
                        break
                    controller.pause()
                    break

                # Check for conversational dismissal (only standalone, never e.g. "stop the music")
                if STOP_WORDS.fullmatch(text.strip()):
                    tts.speak("Very well.")
                    break

                if Config.CONTINUOUS_BARGE_IN:
                    controller.set_thinking("🧠 Working (mic live — speak to steer)…")
                    task_done = threading.Event()
                    result_box: dict = {"answer": "", "cancelled": False, "ran_tools": False, "failed": False}

                    def _exec_task(cmd_text: str) -> None:
                        try:
                            with controller.agent_lock:
                                ans = agent.run(cmd_text)
                                result_box["answer"] = ans
                                result_box["cancelled"] = agent.last_cancelled
                                result_box["ran_tools"] = agent.last_ran_tools
                                result_box["failed"] = agent.last_failed
                        except Exception as e:
                            result_box["answer"] = f"Sorry, something went wrong: {e}"
                        finally:
                            task_done.set()

                    threading.Thread(target=_exec_task, args=(text,), daemon=True).start()

                    # Keep listening continuously while the task executes!
                    barge_in_text = ""
                    while not task_done.is_set():
                        if controller.is_paused() or controller.is_stopped():
                            agent.cancel()
                            break
                        heard = _listen_once(timeout=1.5, silent=True)
                        if heard and not task_done.is_set():
                            console.print(f"[bold yellow]⚡ Barge-in while acting:[/] {heard}")
                            agent.cancel()
                            tts.stop()
                            barge_in_text = heard
                            task_done.wait(timeout=1.5)
                            break

                    if barge_in_text:
                        text = barge_in_text
                        continue

                    answer = result_box["answer"]
                    cancelled = result_box["cancelled"]
                    last_ran_tools = result_box["ran_tools"]
                    last_failed = result_box["failed"]
                else:
                    controller.set_thinking("🧠 Thinking...")
                    cancelled = False
                    last_ran_tools = False
                    last_failed = False
                    with console.status("[cyan]Executing your order...", spinner="dots"):
                        try:
                            with controller.agent_lock:
                                answer = agent.run(text)
                                cancelled = agent.last_cancelled
                                last_ran_tools = agent.last_ran_tools
                                last_failed = agent.last_failed
                        except Exception as e:
                            answer = f"Sorry, something went wrong: {e}"

                if cancelled:
                    if controller.is_paused() or controller.is_stopped():
                        break
                    text = _listen_once(timeout=8)
                    continue

                console.print(f"[bold cyan]{Config.ASSISTANT_NAME}:[/] {answer}")
                controller.emit_message("assistant", answer)
                if "[[JARVIS_MCQ:" in (answer or ""):
                    # Suppress mic completely while MCQ options are presented
                    controller.set_mcq_waiting(True, "📋 Pick options above")
                    controller.wait_while_mcq()
                    break
                if not last_ran_tools or last_failed:
                    controller.set_speaking("🔊 Speaking...")
                    tts.speak(answer)
                    tts.wait_until_silent(cooldown=0.25)
                    if not controller.is_paused() and not controller.is_stopped():
                        _chime("Pop")
                        time.sleep(0.1)

                if controller.is_paused() or controller.is_stopped() or controller.is_waiting_for_mcq() or controller.is_busy():
                    break

                # Stay in continuous listening mode so user can give follow-up commands anytime
                text = _listen_once(timeout=8)

            if not controller.is_paused() and not controller.is_stopped():
                _chime("Bottle")

        except Exception as e:
            console.print(f"[red]Voice worker error:[/] {e}")
            if controller.is_stopped():
                break


def run_voice(ui: str = "skydive") -> None:
    """Run Jarvis voice mode. ui='skydive' (default) opens the floating Skydive HUD + virtual cursor; ui='app' opens the full chat window; ui='notch' uses the legacy notch pill."""
    if ui == "skydive":
        from .skydive_hud import run_skydive_hud

        run_skydive_hud()
        return
    if ui == "app":
        from .desktop_app import run_desktop_app

        run_desktop_app()
        return

    controller = VoiceController()
    agent = Agent("voice", confirm=make_voice_confirm(controller), on_event=on_event)
    try:
        from ..tools import killswitch, screen_watcher, ui_controller
        from ..voice import live_stt

        killswitch.register_callback(agent.cancel)
        killswitch.register_callback(ui_controller.cancel_ui_automation)
        killswitch.register_callback(tts.stop)
        killswitch.start()
        screen_watcher.start()
        live_stt.preload_partial_model()
    except Exception:
        pass
    productivity.on_timer_fire.append(lambda msg: tts.speak(f"{Config.USER_NAME}, {msg}"))

    console.print(
        Panel.fit(
            f"[bold cyan]🎙️  {Config.ASSISTANT_NAME.upper()} SPEAKING AI ASSISTANT[/]\n\n"
            f"[green]✔ Ready to take your voice orders immediately — no typing needed![/]\n"
            f"[yellow]✔ Mac Notch Button active at top of screen (Click to Pause / Start)[/]\n"
            f"[white]✔ Status Bar icon active in Menu Bar (Right-click for options)[/]\n\n"
            f"[dim]• Speak 'Jarvis, pause' or click the notch button to pause listening.\n"
            f"• Speak 'Goodbye' or Ctrl+C to exit.[/]",
            border_style="cyan",
            title="Jarvis Voice Mode",
        )
    )

    # Start background voice worker
    worker_thread = threading.Thread(target=_voice_worker, args=(agent, controller), daemon=True)
    worker_thread.start()

    # Launch native macOS Notch & Menu Bar UI on main thread
    try:
        ui = NotchUI(controller)
        ui.run()
    except Exception as e:
        console.print(f"[yellow]Note: Notch UI fallback ({e}). Running in terminal voice mode.[/]")
        try:
            worker_thread.join()
        except KeyboardInterrupt:
            pass
    finally:
        controller.request_stop()
        tts.stop()
        console.print("\n[dim]Jarvis voice mode stopped.[/]")
