#!/usr/bin/env python3
"""Jarvis — speaking AI assistant with Mac notch control and voice-first interaction.

Usage:
    python main.py                            # Speaking voice assistant (ready for orders + Mac notch button)
    python main.py --cli                      # Terminal text chat mode (optional)
    python main.py --telegram                 # Control your Mac from your phone via Telegram
    python main.py "check my unread emails"   # One-shot terminal command
"""
import argparse
import sys


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Jarvis — speaking AI assistant with Mac notch control"
    )
    ap.add_argument(
        "--voice",
        action="store_true",
        help="speaking voice mode with Mac notch button (default)",
    )
    ap.add_argument(
        "--app",
        action="store_true",
        help="use the full chat & memory desktop app window instead of the Skydive floating HUD",
    )
    ap.add_argument(
        "--notch",
        action="store_true",
        help="use the legacy floating notch pill instead of the Skydive HUD",
    )
    ap.add_argument(
        "--cli",
        "--text",
        dest="cli",
        action="store_true",
        help="terminal text mode (if you ever want to type instead of speaking)",
    )
    ap.add_argument(
        "--telegram",
        action="store_true",
        help="run the Telegram remote-control bot",
    )
    ap.add_argument("command", nargs="*", help="one-shot command")
    args = ap.parse_args()

    if args.telegram:
        from jarvis.interfaces.telegram_bot import run_telegram

        run_telegram()
    elif args.cli:
        from jarvis.interfaces.cli import run_cli

        run_cli()
    elif args.command:
        from jarvis.agent import Agent
        from jarvis.interfaces.cli import cli_confirm, on_event

        print(Agent("cli", confirm=cli_confirm, on_event=on_event).run(" ".join(args.command)))
    else:
        # Default: Skydive-style floating pill HUD + virtual cursor overlay
        from jarvis.interfaces.voice import run_voice

        ui_mode = "notch" if args.notch else "app" if args.app else "skydive"
        run_voice(ui=ui_mode)


if __name__ == "__main__":
    sys.exit(main())
