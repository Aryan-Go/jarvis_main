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

# Only match standalone assistant sleep/pause/dismissal phrases so real commands
# like "pause the song", "stop the music", "mute volume", or "put my Mac to sleep"
# are NEVER hijacked!
SLEEP_WORDS = re.compile(
    r"^(?:hey\s+)?(?:jarvis[\s,]*)?(goodbye|bye|bye jarvis|see you|go to sleep|sleep now|take a break|stop listening|pause|pause jarvis|pause listening|pause assistant|stand by|dismissed|that's all for now)(?:[\s,]*jarvis)?[\s.!?]*$",
    re.I,
)
STOP_WORDS = re.compile(
    r"^(?:hey\s+)?(?:jarvis[\s,]*)?(stop|cancel|never ?mind|that's all|thank you|thanks|nothing|no thanks)(?:[\s,]*jarvis)?[\s.!?]*$",
    re.I,
)
PAUSE_WORDS = SLEEP_WORDS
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


def make_voice_confirm(controller: VoiceController):
    def voice_confirm(name: str, args: dict) -> bool:
        detail = args.get("message") or args.get("command") or args.get("subject") or args.get("path") or ""
        clean_name = name.replace("_", " ")
        controller.set_confirm(f"❓ Confirm {clean_name}?")
        tts.speak(f"Shall I go ahead and run {clean_name}? {str(detail)[:100]}")
        console.print(f"[yellow]Confirm {name}{args}? (say yes / no)[/]")
        controller.set_listening("🎙️ Say yes / no...")
        controller.emit_message("system", f"Confirm {clean_name}? Say yes or no. {str(detail)[:100]}")
        ans = stt.listen(timeout=6, phrase_limit=5).lower()
        console.print(f"[dim]heard: {ans}[/]")
        return bool(re.search(r"\b(yes|yeah|yep|sure|go ahead|do it|confirm|ok|okay|haan|ha)\b", ans))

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

    def _on_mic_ready() -> None:
        if not controller.is_paused() and not controller.is_stopped():
            controller.set_listening("🎙️ Mic live — Speak now")
            _chime("Tink")

    def _listen_once(timeout: float = 8) -> str:
        if controller.is_paused() or controller.is_stopped():
            return ""
        if controller.state != VoiceController.STATE_LISTENING:
            controller.set_opening_mic("⏳ Opening mic...")
        return stt.listen(
            timeout=timeout,
            on_ready=_on_mic_ready,
            cancel_event=controller.get_mic_cancel_event(),
        )

    is_first_order = True

    while not controller.is_stopped():
        try:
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

                # Check for sleep / pause / goodbye commands (stays running permanently in background)
                if SLEEP_WORDS.search(text) or PAUSE_WORDS.search(text):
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

                # Execute order with Agent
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
                if not last_ran_tools or last_failed:
                    controller.set_speaking("🔊 Speaking...")
                    tts.speak(answer)
                    if not controller.is_paused() and not controller.is_stopped():
                        _chime("Pop")

                if controller.is_paused() or controller.is_stopped():
                    break

                # Stay in continuous listening mode so user can give follow-up commands anytime
                text = _listen_once(timeout=8)

            if not controller.is_paused() and not controller.is_stopped():
                _chime("Bottle")

        except Exception as e:
            console.print(f"[red]Voice worker error:[/] {e}")
            if controller.is_stopped():
                break


def run_voice(ui: str = "app") -> None:
    """Run Jarvis voice mode. ui="app" opens the windowed desktop app; ui="notch" uses the old notch pill."""
    if ui == "app":
        from .desktop_app import run_desktop_app

        run_desktop_app()
        return

    controller = VoiceController()
    agent = Agent("voice", confirm=make_voice_confirm(controller), on_event=on_event)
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
