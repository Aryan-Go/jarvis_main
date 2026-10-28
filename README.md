# 🤖 Jarvis — Personal AI Assistant with Full Control of your Mac

An agentic, voice-enabled AI assistant inspired by J.A.R.V.I.S. It **actually does things** on your Mac:
searches files, reads & summarises your mail, sends WhatsApp / iMessages, creates reminders & calendar
events, opens apps and operates them (sees the screen, clicks, types), browses the web, plays music,
answers questions, remembers things about you — by text, by voice ("Hey Jarvis"), or from your phone via Telegram.

---

## 1. How Jarvis assistants are built (research summary)

I studied popular open-source projects (Open Interpreter "OS mode", OpenJarvis, ethanplusai/jarvis,
udaydomadiya08's macOS Jarvis, kishanrajput23's Jarvis, the many "Build Jarvis in Python" YouTube
tutorials) and Anthropic/OpenAI "computer-use" agents. They all share this architecture:

```mermaid
flowchart LR
    W["Wake word<br/>(openWakeWord / Porcupine)"] --> S["Speech-to-Text<br/>(Google / Whisper / Groq)"]
    T["Text chat / Telegram"] --> A
    S --> A["Agent loop<br/>LLM + tool calling"]
    A <--> M["Long-term memory<br/>(SQLite)"]
    A <--> TL["Tools"]
    TL --> SYS["macOS: AppleScript,<br/>shell, apps"]
    TL --> CU["Computer use:<br/>screenshot + vision + OCR,<br/>mouse & keyboard"]
    TL --> INT["Email, WhatsApp, iMessage,<br/>Reminders, Calendar, Notes,<br/>Web, Spotify, YouTube"]
    A --> V["Text-to-Speech<br/>(Edge / ElevenLabs / say)"]
```

| Quality seen in the best projects | How it's implemented here |
|---|---|
| **LLM brain with function/tool calling** (not hard-coded `if "open" in query`) | [`agent.py`](jarvis/agent.py) — loops LLM ⇄ tools until the task is done (up to 25 steps) |
| **Any model: cloud or local** | One OpenAI-compatible client → Gemini, GPT, Claude, Groq, OpenRouter, DeepSeek, **Ollama (offline)** |
| **Wake word "Hey Jarvis"** | openWakeWord (free, built-in `hey_jarvis` model) or Picovoice Porcupine |
| **Continuous conversation** | After answering, it keeps listening for follow-ups (no wake word needed) |
| **Natural voice** | Edge neural voices (free, British "Ryan" voice), ElevenLabs, OpenAI or macOS `say` |
| **Computer use (see & click like a human)** | Screenshot → vision model; **Apple Vision OCR** gives exact text coordinates → `click_text("Send")` |
| **Native macOS automation** | AppleScript for Reminders, Calendar, Notes, Contacts, Messages, Spotify, Finder, System Events |
| **Long-term memory** | SQLite facts injected into every prompt + searchable conversation history |
| **Email summaries** | IMAP/SMTP (Gmail App Password) — read, search, summarise, send |
| **WhatsApp** | WhatsApp Desktop deep-link `whatsapp://send` + auto-press Enter; name→number via Contacts |
| **Remote control** | Telegram bot (text + voice notes + `/screenshot`), locked to your user ID |
| **Safety guardrails** | Confirmation before dangerous actions (shell, sending, deleting); prompt-injection warning for emails/web |
| **Briefing** | `/brief` → weather + today's calendar + reminders + unread mail summary |

---

## 2. Setup (≈5 minutes)

```bash
cd ai_assiss
./setup.sh                 # installs portaudio/ffmpeg, venv, requirements, creates .env
```

1. **Open `.env`** and set at least `LLM_PROVIDER` + its key. Easiest free option: `LLM_PROVIDER=gemini` with a key from
   <https://aistudio.google.com/apikey>. Fully offline: `LLM_PROVIDER=ollama` and `ollama pull qwen2.5:7b`.
2. **Grant permissions** to the app you run Jarvis from (Terminal / iTerm / VS Code) in
   **System Settings → Privacy & Security**:
   - **Accessibility** – keyboard/mouse control, WhatsApp send
   - **Screen Recording** – look at / read the screen
   - **Microphone** – voice mode
   - **Automation** – click *OK* when macOS asks to let it control Reminders, Calendar, Notes, Contacts, Messages, Spotify…
   - **Full Disk Access** *(optional)* – file search everywhere
3. **Email** *(optional)*: Gmail → enable 2-Step Verification → create an App Password at
   <https://myaccount.google.com/apppasswords> → put it in `EMAIL_APP_PASSWORD`.
4. **WhatsApp**: install & log in to WhatsApp Desktop. Add nicknames to `contacts.json` (or Jarvis uses macOS Contacts).

## 3. Run

```bash
source .venv/bin/activate
python main.py                       # 🎙 Speaking voice assistant + Mac notch button (default)
python main.py --cli                 # 💬 Terminal text chat mode (optional)
python main.py --telegram            # 📱 Control your Mac from your phone
python main.py "summarise my unread emails"   # One-shot command
```

### 🎙️ Speaking Voice Mode & Mac Notch Button
- **Instant voice interaction**: Running `python main.py` immediately greets you and listens for your voice order—no typing needed!
- **Mac Notch Button**: A dynamic pill attached right under your Mac's screen notch (and in your Menu Bar) shows live status:
  - 🟢 `🎙️ Listening...` — Mic active and taking your order
  - 🟠 `⏸️ Paused (Click to Start)` — Paused, mic closed
  - 🟣 `🧠 Thinking...` — Agent is executing your order
  - 🔵 `🔊 Speaking...` — Jarvis is replying
- **One-click control**: Click the notch button anytime to pause or resume Jarvis according to your needs.
- **Voice control**: Say *"Jarvis, pause"* or *"stop listening"* to pause hands-free, or *"goodbye"* to exit.

### 🎙️ Permanent Background Voice Service & Native Mac Notch
- **Runs Permanently**: Jarvis stays running in the background. Saying *"goodbye"* or *"go to sleep"* puts Jarvis to sleep rather than killing the process.
- **Undisturbed Speech**: When in Standby (sleep), Jarvis does **not** transcribe or hinder anything you say or speak. It quietly leaves your conversations completely private.
- **Wake on Demand**: Just say *"Jarvis"* (or *"Hey Jarvis"*) or click the Mac notch. Jarvis wakes up instantly, chimes, and takes your order.
- **Native Mac Notch Dynamic Island**:
  - Pure `#000000` pitch-black design matching your physical MacBook notch bezel with smooth rounded bottom corners.
  - In Standby: Flush with the hardware notch, completely minimal and unobtrusive.
  - In Active: Seamlessly expands downwards with glowing status indicator (Listening / Thinking / Speaking).
- **One-Click Control**: Click the Mac notch (or Menu Bar icon) anytime to toggle between Active and Standby. Right-click to stop speech or quit.

Chat commands: `/brief`, `/tools`, `/reset`, `/voice`, `/exit`.

### Things you can say
- "Find the PDF about my internship offer on my laptop and summarise it"
- "Summarise my unread emails and tell me which ones need a reply"
- "Remind me to call mom tomorrow at 9 am" · "Set a timer for 15 minutes"
- "WhatsApp Rahul that I'll be 10 minutes late"
- "Open Spotify and play lo-fi beats" · "Play Arijit Singh on YouTube"
- "What's on my calendar this week?" · "Schedule a meeting with the team Friday 4pm"
- "Open Safari, go to amazon.in and search for noise cancelling headphones"
- "What's on my screen?" · "Read me the latest messages in my WhatsApp chat with Mom"
- "Turn the volume to 30, enable dark mode, and tell me my battery level"
- "Remember that my sister's birthday is 14 March"
- "Create a folder Projects/Jarvis on Desktop and write a todo.md in it"

## 4. Project structure

```
main.py                     entry point (chat / --voice / --telegram / one-shot)
jarvis/
  config.py                 reads .env
  llm.py                    OpenAI-compatible client (+ vision)
  agent.py                  agent loop, confirmations, history
  prompts.py                Jarvis persona + rules + memory injection
  memory.py                 SQLite long-term memory
  tools/
    registry.py             @tool decorator → JSON schema for the LLM
    system.py               apps, shell, AppleScript, volume, battery, clipboard, power, dark mode, Wi-Fi
    files.py                Spotlight search, read PDF/DOCX/txt, write, move, copy, trash, open
    web.py                  web search, read webpage, open browser, YouTube, weather, news
    email_tools.py          IMAP/SMTP: list, search, read, send, mark read
    productivity.py         Reminders, timers, Calendar, Notes
    messaging.py            WhatsApp Desktop, iMessage, contacts lookup
    computer.py             screenshot+vision, OCR, click_text, click, type, hotkeys, scroll, menus
    media.py                Spotify / Apple Music
    memory_tools.py         remember / recall / forget
  voice/  stt.py tts.py wakeword.py
  interfaces/  cli.py voice.py telegram_bot.py
```

**Adding a new skill** is one function:

```python
from jarvis.tools.registry import tool

@tool("Describe what it does for the LLM", {"city": "City name"})
def my_tool(city: str) -> str:
    return "result"
```
(then import the module in `jarvis/tools/__init__.py`).

## 5. Safety

`CONFIRM_MODE=dangerous` (default) asks before running shell commands, AppleScript, sending emails/messages,
writing/moving/trashing files and power actions. Set `never` for full autonomy, `always` for maximum caution.
Telegram only obeys user IDs in `TELEGRAM_ALLOWED_USER_IDS`. Keep `.env` private (it's in `.gitignore`).

## 6. Ideas to extend
Vector-DB memory (ChromaDB) for documents · Google Calendar/Gmail OAuth APIs · Iron-Man HUD web UI (FastAPI) ·
LaunchAgent to auto-start at login · Home automation (Home Assistant API) · Proactive morning briefing on a schedule.
