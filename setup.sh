#!/usr/bin/env bash
# One-time setup for Jarvis on macOS
set -e
cd "$(dirname "$0")"

echo "==> Installing system deps (portaudio for microphone, ffmpeg for Telegram voice notes)"
command -v brew >/dev/null && brew install portaudio ffmpeg || echo "Homebrew not found - install portaudio & ffmpeg manually"

echo "==> Creating virtual environment"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

[ -f .env ] || cp .env.example .env
[ -f contacts.json ] || cp contacts.example.json contacts.json

cat <<'EOF'

✅ Setup complete.

Next steps:
 1. Edit .env  -> add at least one LLM key (e.g. GEMINI_API_KEY) and LLM_PROVIDER
 2. Grant your Terminal app (Terminal / iTerm / VS Code) these permissions in
    System Settings → Privacy & Security:
       • Accessibility        (mouse/keyboard control, WhatsApp sending)
       • Screen Recording     (look_at_screen / OCR)
       • Microphone           (voice mode)
       • Automation           (approve prompts for Reminders, Calendar, Notes, Contacts, Messages, Spotify...)
       • Full Disk Access     (optional: search everywhere)
 3. Run:
       source .venv/bin/activate
       python main.py            # chat
       python main.py --voice    # "Hey Jarvis"
       python main.py --telegram # control from phone
EOF
