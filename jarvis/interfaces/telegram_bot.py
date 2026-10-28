"""Telegram bot: control your Mac from your phone, anywhere.

Only user IDs listed in TELEGRAM_ALLOWED_USER_IDS can talk to it (get yours from @userinfobot).
Dangerous actions are confirmed by replying "yes" / "no" in the chat.
"""
from __future__ import annotations

import asyncio
import io
import queue
import subprocess
import tempfile

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from ..agent import Agent
from ..config import Config
from ..tools import productivity

_agents: dict[int, Agent] = {}
_pending: dict[int, queue.Queue] = {}


def _allowed(update: Update) -> bool:
    return bool(update.effective_user) and update.effective_user.id in Config.TELEGRAM_ALLOWED_USER_IDS


def _agent_for(chat_id: int, app: Application, loop: asyncio.AbstractEventLoop) -> Agent:
    if chat_id in _agents:
        return _agents[chat_id]

    def send(text: str):
        asyncio.run_coroutine_threadsafe(app.bot.send_message(chat_id, text[:4000]), loop).result(30)

    def confirm(name: str, args: dict) -> bool:
        q: queue.Queue = queue.Queue()
        _pending[chat_id] = q
        details = "\n".join(f"• {k}: {str(v)[:300]}" for k, v in args.items())
        send(f"⚠️ Allow {name}?\n{details}\n\nReply yes / no")
        try:
            ans = q.get(timeout=300)
        except queue.Empty:
            ans = "no"
        finally:
            _pending.pop(chat_id, None)
        return ans.strip().lower() in {"yes", "y", "ok", "okay", "sure", "haan", "do it"}

    def on_event(kind: str, data: dict):
        if kind == "tool_call":
            send(f"⚙️ {data['name']}")

    _agents[chat_id] = Agent("telegram", confirm=confirm, on_event=on_event)
    productivity.on_timer_fire.append(lambda msg: send(f"⏰ {msg}"))
    return _agents[chat_id]


async def _handle_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    chat_id = update.effective_chat.id
    if chat_id in _pending:  # this message answers a confirmation question
        _pending[chat_id].put(text)
        return
    agent = _agent_for(chat_id, ctx.application, asyncio.get_running_loop())
    await ctx.bot.send_chat_action(chat_id, "typing")
    try:
        answer = await asyncio.to_thread(agent.run, text)
    except Exception as e:
        answer = f"Error: {e}"
    await update.message.reply_text(answer[:4000] or "Done.")


async def on_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        await update.message.reply_text(f"⛔ Not authorised. Your id is {update.effective_user.id}")
        return
    await _handle_text(update, ctx, update.message.text)


async def on_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    f = await (update.message.voice or update.message.audio).get_file()
    ogg = tempfile.mktemp(suffix=".ogg")
    await f.download_to_drive(ogg)
    wav = ogg.replace(".ogg", ".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "quiet", "-i", ogg, "-ar", "16000", "-ac", "1", wav])
    import speech_recognition as sr
    from ..voice.stt import transcribe
    with sr.AudioFile(wav) as src:
        audio = sr.Recognizer().record(src)
    text = await asyncio.to_thread(transcribe, audio)
    await update.message.reply_text(f"🎙 {text}")
    if text:
        await _handle_text(update, ctx, text)


async def screenshot(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update):
        return
    path = tempfile.mktemp(suffix=".png")
    subprocess.run(["screencapture", "-x", path])
    await update.message.reply_photo(io.BytesIO(open(path, "rb").read()))


async def reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    _agents.pop(update.effective_chat.id, None)
    await update.message.reply_text("Conversation reset.")


def run_telegram() -> None:
    if not Config.TELEGRAM_BOT_TOKEN or not Config.TELEGRAM_ALLOWED_USER_IDS:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_ALLOWED_USER_IDS in .env")
    app = Application.builder().token(Config.TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("screenshot", screenshot))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    print(f"🤖 {Config.ASSISTANT_NAME} Telegram bot running. Allowed users: {Config.TELEGRAM_ALLOWED_USER_IDS}")
    app.run_polling()
