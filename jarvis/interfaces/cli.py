"""Rich terminal chat interface."""
from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm

from ..agent import Agent
from ..config import Config
from ..tools import TOOLS

console = Console()

BRIEFING = ("Give me my briefing: today's weather, my calendar events for today, pending reminders, "
            "and a summary of my unread emails grouped by importance.")


def cli_confirm(name: str, args: dict) -> bool:
    import sys
    if not sys.stdin.isatty():
        console.print(f"[yellow]Skipping dangerous action {name} because stdin is not interactive.[/]")
        return False
    body = "\n".join(f"[bold]{k}[/]: {str(v)[:500]}" for k, v in args.items())
    console.print(Panel(body or "(no args)", title=f"⚠️  {Config.ASSISTANT_NAME} wants to run [yellow]{name}[/]",
                        border_style="yellow"))
    return Confirm.ask("Allow?", default=True)


def on_event(kind: str, data: dict) -> None:
    if kind == "tool_call":
        console.print(f"  [dim]⚙ {data['name']}({data['summary']})[/]")
    elif kind == "tool_result":
        console.print(f"  [dim]  ↳ {data['result'][:160].replace(chr(10), ' ')}[/]")


def run_cli() -> None:
    agent = Agent("cli", confirm=cli_confirm, on_event=on_event)
    console.print(Panel(
        f"[bold cyan]{Config.ASSISTANT_NAME}[/] online — model [green]{Config.LLM_MODEL}[/] via {Config.LLM_PROVIDER}, "
        f"{len(TOOLS)} tools loaded.\nCommands: /brief  /tools  /reset  /voice  /exit",
        border_style="cyan"))
    while True:
        try:
            text = console.input(f"[bold green]{Config.USER_NAME} ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text in ("/exit", "/quit", "exit", "quit"):
            break
        if text == "/reset":
            agent.reset()
            console.print("[dim]Conversation cleared.[/]")
            continue
        if text == "/tools":
            for t in sorted(TOOLS.values(), key=lambda t: (t.category, t.name)):
                console.print(f"[cyan]{t.category:13}[/] {t.name}{' ⚠️' if t.dangerous else ''} — [dim]{t.description[:90]}[/]")
            continue
        if text == "/voice":
            from .voice import run_voice
            run_voice()
            continue
        if text == "/brief":
            text = BRIEFING
        try:
            console.print(f"[dim cyan]{Config.ASSISTANT_NAME} is working...[/]")
            answer = agent.run(text)
            console.print(Panel(Markdown(answer or "(done)"), title=Config.ASSISTANT_NAME, border_style="cyan"))
        except KeyboardInterrupt:
            console.print("[red]Interrupted.[/]")
        except Exception as e:
            console.print(f"[red]Error:[/] {e}")
    console.print(f"[cyan]{Config.ASSISTANT_NAME}:[/] Goodbye, {Config.USER_NAME}.")
