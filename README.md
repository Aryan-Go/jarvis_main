<div align="center">
  <img src="assets/app_icon.png" alt="Jarvis App Icon" width="128" height="128" />
  <h1>Jarvis — Personal macOS AI Assistant</h1>
  <p>
    An agentic, voice-enabled macOS AI assistant inspired by J.A.R.V.I.S. It <b>actually executes tasks</b> on your Mac:
    DOM-first browser automation, live desktop control, multi-session chat &amp; persistent memory, email summaries,
    WhatsApp / iMessage, Reminders, Calendar, Spotify, and Telegram remote control.
  </p>
</div>

<p align="center">
  <img src="assets/app_chat.png" alt="Jarvis Desktop App — Multi-Chat History & 4 Controls" width="900" />
</p>

---

## Live Demos (GIFs & End-to-End Video)

### 1. Desktop App: Latency-Accurate Mic, Real Stop, Mute & Send
The redesigned native macOS Desktop App ([`desktop_app.py`](jarvis/interfaces/desktop_app.py), [`index.html`](jarvis/interfaces/web/index.html)) includes:
- **Mic Toggle (`Mic Off` → `Opening…` → `Mic Live`)**: Stays amber (`Opening…`) until the microphone stream is open, calibrated, and actually recording — never cutting off your first words.
- **Stop (`⏹ Stop`)**: Cooperatively cancels active LLM reasoning, `ui_automate` / `exec_actions` loops, and TTS playback immediately.
- **Mute (`🔇 Mute`)**: Silences active or pending speech output on the spot without stopping listening.
- **Send (`↑ Send`)**: Dedicated message button that never morphs into Stop.

<p align="center">
  <img src="assets/demo_voice_chat.gif" alt="Jarvis Voice & Desktop Controls Demo" width="860" />
</p>

### 2. DOM-First Browser Automation (Zero Screenshots / OCR)
When a supported browser (**Brave Browser**, **Google Chrome**, **Safari**, **Arc**, **Microsoft Edge**) is active, [`browser_dom.py`](jarvis/tools/browser_dom.py) queries the live page DOM directly via AppleScript JavaScript and maps interactive elements to exact macOS screen `(x, y)` coordinates — skipping `screencapture`, Vision OCR, and vision LLM calls.

<p align="center">
  <img src="assets/demo_browser_dom.gif" alt="Jarvis DOM-First Browser Automation Demo" width="860" />
</p>

> **One-time browser setting for DOM mode:**
> - **Brave / Chrome / Arc / Edge**: `View → Developer → Allow JavaScript from Apple Events`
> - **Safari**: `Develop → Allow JavaScript from Apple Events`
> *(If disabled, Jarvis automatically falls back to Accessibility + Apple Vision OCR.)*

### 3. Multi-Chat Sessions & Persistent Long-Term Memory
Switch between past conversations with full session context reloaded into [`Agent`](jarvis/agent.py), or inspect, add, and delete remembered facts directly in the **Memory** sidebar tab ([`memory.py`](jarvis/memory.py)).

<p align="center">
  <img src="assets/app_memory.png" alt="Jarvis Memory & Preferences Tab" width="860" />
</p>

### 4. End-to-End Video Walkthrough

<video src="assets/jarvis_end_to_end_demo.mp4" controls width="860"></video>

> Can't preview inline? Download or open the full H.264 walkthrough directly: **[`assets/jarvis_end_to_end_demo.mp4`](assets/jarvis_end_to_end_demo.mp4)**

---

## Architecture

```mermaid
flowchart LR
    W["Wake word<br/>(openWakeWord / Porcupine)"] --> S["Speech-to-Text<br/>(MLX Whisper / faster-whisper / Groq)"]
    UI["Desktop App (pywebview)<br/>4 Controls · Multi-Chat · Memory UI"] --> A
    T["CLI / Telegram"] --> A
    S --> A["Agent Loop (agent.py)<br/>Cancelable LLM + Tool Calling"]
    A <--> M["SQLite Memory (memory.py)<br/>Sessions + History + Facts"]
    A <--> TL["Tools"]
    TL --> DOM["Browser DOM Extractor<br/>(Brave / Chrome / Safari / Arc / Edge)"]
    TL --> CU["Native UI Controller<br/>(JXA AX + Apple Vision OCR + Mouse/Keys)"]
    TL --> SYS["macOS Apps, Files, Email,<br/>WhatsApp, Calendar, Spotify"]
    A --> V["Text-to-Speech (tts.py)<br/>(Edge / ElevenLabs / OpenAI / say)"]
```

---

## Setup (≈5 minutes)

```bash
cd ai_assiss
./setup.sh                 # installs portaudio/ffmpeg, venv, requirements, creates .env
```

1. **Configure `.env`**: Set `LLM_PROVIDER` and its API key (e.g., `LLM_PROVIDER=gemini` with `GEMINI_API_KEY`, or offline `LLM_PROVIDER=ollama` with `ollama pull qwen2.5:7b`).
2. **Grant macOS permissions** in **System Settings → Privacy & Security**:
   - **Accessibility** – clicking, typing, keyboard shortcuts
   - **Screen Recording** – fallback screen inspection / OCR
   - **Microphone** – voice commands
   - **Automation** – allow controlling Brave/Chrome/Safari, Reminders, Calendar, Notes, Spotify, System Events
3. **Install Native `Jarvis.app` (with custom Dock icon & Login Item auto-start)**:
   ```bash
   ./install_app.sh
   ```

---

## Run Modes

```bash
source .venv/bin/activate
python main.py                       # 🎙 Desktop App window + Voice Mode (default)
python main.py --notch               # 💊 Floating Mac Notch pill UI
python main.py --cli                 # 💬 Terminal text chat mode
python main.py --telegram            # 📱 Control your Mac remotely via Telegram
python main.py "summarise my unread emails"   # One-shot command
```

### Example Commands
- *"Open YouTube, search power elec and show results, then open a new tab and search best decision AI models"*
- *"Open Spotify, search EDM and play the first result"*
- *"Find the PDF about my internship offer on my laptop and summarise it"*
- *"Summarise my unread emails and tell me which ones need a reply"*
- *"Remind me to call mom tomorrow at 9 am"* · *"Set a timer for 15 minutes"*
- *"WhatsApp Rahul that I'll be 10 minutes late"*
- *"Remember that my preferred browser is Brave Browser"*

---

## Project Structure

```
main.py                        entry point (desktop app / --notch / --cli / --telegram / one-shot)
install_app.sh                 builds Jarvis.app bundle with custom assets/AppIcon.icns
assets/                        app_icon.png, AppIcon.icns, screenshots, GIFs, end-to-end demo MP4
jarvis/
  config.py                    reads .env settings
  llm.py                       OpenAI-compatible client (+ vision + cloud escalation)
  agent.py                     cancelable agent loop, multi-session context, tool guards
  prompts.py                   Jarvis persona, browser continuity rules, memory injection
  memory.py                    SQLite persistent facts + multi-chat sessions & history
  tools/
    registry.py                @tool decorator → JSON schema
    browser_dom.py             DOM-first browser inspection with exact screen (x, y) coords
    ui_controller.py           cancelable ui_automate, DOM-first inspect_ui, JXA AX + OCR fallback
    system.py                  smart app/browser resolution, shell, AppleScript, volume, battery
    files.py                   Spotlight search, read PDF/DOCX/txt, write, move, copy, trash
    web.py                     web search, read webpage, open_in_browser, YouTube, weather, news
    email_tools.py             IMAP/SMTP email tools
    productivity.py            Reminders, timers, Calendar, Notes
    messaging.py               WhatsApp Desktop, iMessage, contacts lookup
    computer.py                screenshot + vision, OCR, click_text, type_text, hotkeys
    media.py                   Spotify / Apple Music controls
    memory_tools.py            remember / recall / forget
  voice/
    stt.py                     latency-aware mic open callback + cancelable Whisper/Google STT
    tts.py                     instant-abortable Edge / ElevenLabs / OpenAI / macOS say TTS
    wakeword.py                openWakeWord / Porcupine wake-word listener
  interfaces/
    desktop_app.py             pywebview macOS desktop app + Python/JS bridge
    web/index.html             sidebar (Chats + Memory), status orb, 4 dedicated controls
    voice.py                   background voice worker with real mic-ready & cancel sync
    notch_ui.py                VoiceController state machine + Mac Notch capsule
    cli.py                     terminal chat interface
    telegram_bot.py            Telegram remote control bot
```

---

## Safety

`CONFIRM_MODE=dangerous` (default) asks before running shell commands, AppleScript, sending emails/messages,
writing/moving/trashing files, and power actions. Telegram obeys only user IDs listed in `TELEGRAM_ALLOWED_USER_IDS`.
Keep `.env` private (it is excluded by `.gitignore`).
