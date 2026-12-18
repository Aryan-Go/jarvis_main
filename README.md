# Jarvis — Real-Time macOS Voice & Screen AI Assistant

A fast, voice-first macOS desktop assistant inspired by **OpenAI Skydive** and **Freefall** (`walidboulanouar/freefall`).
Talk to your Mac, let it see your screen in real time, and watch it click, type, search, code, and automate apps smoothly.

---

## 1. The 2-Model Architecture (Simple & Fast)

Instead of juggling 8+ models and slow multi-layer planners, Jarvis runs on **just 2 models**:

| Role | Model | What It Does | Speed |
| :--- | :--- | :--- | :--- |
| **Model 1 — Live Brain** | `gemini-4-live` (Gemini Live WebSocket) | Hears your voice live, watches your screen (~1 FPS), speaks back natively, and directly controls your Mac (`act` + `web_search`). | Real-time (~200–400ms) |
| **Model 2 — Worker Brain** | `gemini-3.5-flash-lite` (Gemini API) | Handles heavy/non-GUI tasks when delegated (coding, files, PDFs, shell commands, email, WhatsApp, multi-tab research) and fast streaming UI fallback (`ui_automate`). | Fast (~0.5–1.0s/step) |

### How a Request Flows (Skydive / Freefall Style)

```text
  You speak (Hold Control / Push-to-Talk)
        │
        ▼
  ┌──────────────────────────────────────────────────────────┐
  │  Model 1: gemini-4-live  (jarvis/live_session.py)        │
  │  • Receives live mic PCM audio + 1 FPS screen JPEG       │
  │  • Speaks back natively with instant barge-in            │
  └───────────┬──────────────────┬──────────────────┬────────┘
              │                  │                  │
        act(lines)       web_search(query)    delegate(task)
     (On-screen UI)       (Instant facts)    (Heavy/workspace)
              │                  │                  │
              ▼                  ▼                  ▼
  ┌──────────────────┐  ┌────────────────┐  ┌─────────────────────────────┐
  │ macOS UI Engine  │  │ Tavily / Web   │  │ Model 2: Worker Agent       │
  │ • Browser DOM    │  │ Search (~0.8s) │  │ (gemini-3.5-flash-lite)     │
  │ • Native AX Tree │  └────────────────┘  │ • Files, VS Code, Terminal  │
  │ • Cached OCR     │                      │ • PDFs, Email, WhatsApp     │
  │ • Virtual Cursor │                      │ • Fast batched ui_automate  │
  └──────────────────┘                      └─────────────────────────────┘
```

### Why It's Fast Now (Key Freefall-Inspired Upgrades)
1. **Atomic UI Commands (`act`):** Instead of clicking a field (1 round-trip) and then typing (another round-trip), Model 1 emits single atomic commands:
   - `type @"Where to?" "Bengaluru"` — finds, clicks, clears, and types in one step.
   - `select @"Where to?" "Bengaluru"` — types into autocomplete dropdowns (like Google Flights / Maps), waits, and selects the top suggestion automatically.
   - `type_enter @"Search" "lofi beats"` — clicks, types, and submits.
2. **Instant `web_search` in Live Mode:** Quick lookups (flight fares, prices, facts) run in ~0.8s without triggering a slow multi-step agent loop.
3. **Zero Pre-Plan Overhead (`AGENT_FAST_MODE=True`):** The Worker Agent executes tools immediately instead of wasting 2–3 extra LLM calls (~10s) pre-planning.
4. **Batched Streaming UI + Frame-Hash Caching:** `ui_automate` batches up to 3 actions per LLM call and caches OCR results when the screen hasn't changed (`0ms` cache hit).
5. **Emergency Killswitch:** Instant stop on barge-in or hotkey so the mouse/keyboard are always under your control.

---

## 2. Project Map (Only the Files You Need to Know)

```text
ai_assiss/
├── main.py                        # Entry point (Skydive HUD, CLI, Telegram, one-shot)
├── .env                           # API keys + 2-model config
└── jarvis/
    ├── config.py                  # All settings (Model 1, Model 2, fast mode, keys)
    ├── live_session.py            # Model 1: Gemini Live WebSocket (audio + video + act/search/delegate)
    ├── agent.py                   # Model 2: Tool-calling Worker Agent (coding, files, email, web)
    ├── llm.py                     # Unified OpenAI-compatible LLM & streaming client
    ├── policy.py                  # Safety checks + audit logging (data/audit.log)
    ├── memory.py                  # SQLite conversation & long-term memory (data/memory.db)
    ├── interfaces/
    │   ├── skydive_hud.py         # Floating macOS pill HUD + Virtual Cursor overlay
    │   ├── cli.py                 # Terminal text mode (--cli)
    │   └── telegram_bot.py        # Phone remote control (--telegram)
    └── tools/
        ├── ui_controller.py       # Screen inspection (DOM → Native AX → Cached OCR) & fast ui_automate
        ├── browser_dom.py         # Fast browser DOM extraction via Apple Events
        ├── native_ax.py           # In-process macOS Accessibility (AXUIElement) + Quartz frame hashing
        ├── killswitch.py          # Global safety interrupt
        ├── web.py                 # Web search & webpage reader
        ├── system.py              # Mac apps, volume, brightness, browser control
        ├── files.py / coding.py   # Local file & terminal/VS Code tools
        └── email_tools.py / messaging.py / productivity.py
```

---

## 3. Quick Start

### Step 1: Install & Configure
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In `.env`, you only need **one API key** (`GEMINI_API_KEY`) for the 2-model setup:
```env
GEMINI_API_KEY=your_key_here
GEMINI_LIVE_MODEL=gemini-4-live
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
AGENT_FAST_MODE=True
LIVE_PUSH_TO_TALK=True
```

### Step 2: Enable macOS & Browser Permissions (Crucial for Speed!)
1. **macOS Privacy & Security** (`System Settings → Privacy & Security`):
   - **Screen Recording** (so Jarvis can see your screen)
   - **Accessibility** (so Jarvis can read UI elements, click, and type)
   - **Input Monitoring** (for Push-to-Talk `Control` key & Killswitch)
   - **Microphone** (for voice)
2. **Browser DOM Access (5x faster browser automation!):**
   - In **Brave Browser** or **Google Chrome**, enable:
     **`View → Developer → Allow JavaScript from Apple Events`**
   - Without this, Jarvis falls back to slower screenshot OCR on web pages.

### Step 3: Run Jarvis
```bash
python main.py                     # Default: Skydive Floating HUD + Live Voice/Screen
python main.py --cli               # Terminal text chat mode
python main.py "check my battery"  # One-shot terminal command
python main.py --telegram          # Control your Mac from Telegram
```
*In Live Push-to-Talk mode, hold the **`Control (⌃)`** key to speak and release when done.*

---

## 4. Study Roadmap — Topics to Learn to Master This Project

If you want to understand every single line of Jarvis (and build AI agents like Skydive/Freefall from scratch), study these topics in order:

### Level 1 — Core Python & Async Foundations
1. **Python `asyncio` & Threading** (`async/await`, `asyncio.Queue`, `threading.Event`, `run_in_executor`)
   - *Where it's used:* `live_session.py` runs 4 concurrent tasks at once (mic streaming, screen video streaming, receiving AI audio/tool calls, and playing speaker audio) without freezing.
2. **WebSockets (`websockets` library) & Bidirectional Streaming**
   - *Where it's used:* Keeping one persistent low-latency connection open to `gemini-4-live` instead of slow HTTP request/response cycles.
3. **Audio PCM & Image Encoding (Base64, JPEG compression)**
   - *Where it's used:* Streaming raw 16kHz microphone PCM audio in, playing 24kHz PCM audio out, and compressing screenshots to JPEG before sending to the model.

### Level 2 — AI Agent & LLM Engineering
4. **Multimodal Live APIs (Audio + Vision + Tool Calling)**
   - *Where it's used:* Understanding how Gemini Live takes continuous audio/video frames, emits `toolCall` JSON mid-conversation, and handles **barge-in** (`interrupted` / `toolCallCancellation`).
5. **Function Calling / Tool Calling & Agent Loops (ReAct pattern)**
   - *Where it's used:* `agent.py` — giving an LLM JSON schemas of Python functions, executing the chosen tool, feeding the result back, and looping until done.
6. **Streaming Token Parsing (Incremental Execution)**
   - *Where it's used:* `ui_controller.py` & `llm.py` — reading LLM output line-by-line as tokens arrive so actions start executing before the full response finishes (the core trick behind Freefall's speed).
7. **Prompt Engineering for Computer-Use Agents**
   - *Where it's used:* Writing tight, unambiguous system prompts with atomic DSL commands (`click @"target"`, `select @"target" "text"`) so models don't hallucinate coordinates or loop forever.

### Level 3 — macOS Computer-Use Internals
8. **macOS Accessibility API (`AXUIElement` / PyObjC)**
   - *Where it's used:* `native_ax.py` — reading buttons, text fields, and coordinates directly from macOS in ~20ms without needing OCR.
9. **Browser Automation via AppleScript / JavaScript (`browser_dom.py`)**
   - *Where it's used:* Extracting real HTML DOM interactive elements (`<input>`, `<button>`, `<a>`) from Chrome/Brave/Safari in milliseconds.
10. **Quartz (`CGEvent`, `CGWindowListCreateImage`) & Apple Vision OCR**
    - *Where it's used:* Fast in-memory screen capture, frame-delta hashing (skipping unchanged frames), simulating mouse/keyboard events, and fallback OCR when an app doesn't expose Accessibility/DOM.
11. **Native macOS UI with AppKit / PyObjC (`skydive_hud.py`)**
    - *Where it's used:* Building the borderless floating pill HUD and transparent click-through Virtual Cursor overlay on macOS.
12. **Agent Safety & Guardrails (`policy.py`, `killswitch.py`)**
    - *Where it's used:* Preventing accidental purchases/deletions, audit logging every tool call, and providing an instant hardware killswitch.
