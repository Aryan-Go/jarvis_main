"""Productivity: Apple Reminders, Calendar, Notes (all sync to iPhone via iCloud) + quick timers."""
from __future__ import annotations

import datetime as dt
import threading

from dateutil import parser as dparser

from .mac import applescript_date, notify, osascript, q
from .registry import tool

# Called when a timer fires (voice interface swaps this to also speak).
on_timer_fire = [lambda msg: None]


def _when(when: str, in_minutes: float) -> dt.datetime | None:
    if in_minutes and in_minutes > 0:
        return dt.datetime.now() + dt.timedelta(minutes=in_minutes)
    if when:
        return dparser.parse(when)
    return None


@tool("Create a reminder in the Apple Reminders app (syncs to iPhone). Give either an absolute time or minutes from now.",
      {"title": "What to remind", "when": "Absolute date/time, ISO format e.g. 2026-10-28T09:00",
       "in_minutes": "Alternatively, minutes from now", "notes": "Optional notes", "list_name": "Reminders list"},
      category="productivity")
def create_reminder(title: str, when: str = "", in_minutes: float = 0, notes: str = "", list_name: str = "") -> str:
    d = _when(when, in_minutes)
    props = f"name:{q(title)}" + (f", body:{q(notes)}" if notes else "")
    script = 'tell application "Reminders"\n'
    if d:
        script = applescript_date("d", d) + script
        props += ", remind me date:d"
    target = f"list {q(list_name)}" if list_name else "default list"
    script += f"  make new reminder at end of {target} with properties {{{props}}}\nend tell"
    osascript(script)
    return f"Reminder '{title}' created" + (f" for {d:%a %d %b %Y %H:%M}." if d else ".")


@tool("List incomplete reminders from Apple Reminders.", category="productivity")
def list_reminders() -> str:
    s = '''tell application "Reminders"
set out to ""
repeat with r in (reminders whose completed is false)
  set dd to ""
  try
    set dd to (remind me date of r) as string
  end try
  set out to out & "- " & name of r & " " & dd & linefeed
end repeat
return out
end tell'''
    return osascript(s, timeout=90) or "No pending reminders."


@tool("Mark a reminder complete by (partial) name.", {"title": "Reminder name"}, category="productivity")
def complete_reminder(title: str) -> str:
    osascript(f'tell application "Reminders" to set completed of (first reminder whose name contains {q(title)} and completed is false) to true')
    return f"Completed '{title}'."


@tool("Start a quick timer/alarm: after N minutes Jarvis notifies and speaks the message.",
      {"minutes": "Minutes from now", "message": "What to say"}, category="productivity")
def set_timer(minutes: float, message: str = "Time's up!") -> str:
    def fire():
        notify("⏰ Jarvis", message)
        for cb in on_timer_fire:
            cb(message)
    t = threading.Timer(float(minutes) * 60, fire)
    t.daemon = True
    t.start()
    return f"Timer set for {minutes} minutes."


@tool("Create a calendar event in Apple Calendar (syncs with iCloud/Google if added to Calendar app).",
      {"title": "Event title", "start": "Start ISO datetime", "duration_minutes": "Length",
       "calendar": "Calendar name (optional)", "location": "Optional location", "notes": "Optional notes"},
      category="productivity")
def create_calendar_event(title: str, start: str, duration_minutes: int = 60, calendar: str = "", location: str = "",
                          notes: str = "") -> str:
    s = dparser.parse(start)
    e = s + dt.timedelta(minutes=duration_minutes)
    cal = f"calendar {q(calendar)}" if calendar else "first calendar whose writable is true"
    script = applescript_date("sd", s) + applescript_date("ed", e) + f'''tell application "Calendar"
  tell {cal}
    make new event with properties {{summary:{q(title)}, start date:sd, end date:ed, location:{q(location)}, description:{q(notes)}}}
  end tell
end tell'''
    osascript(script)
    return f"Event '{title}' on {s:%a %d %b %H:%M}-{e:%H:%M} created."


@tool("List calendar events for a day range (default today).",
      {"days_ahead": "0 = today only, 1 = today+tomorrow, ...", "start_date": "Optional ISO date to start from"},
      category="productivity")
def list_calendar_events(days_ahead: int = 0, start_date: str = "") -> str:
    start = dparser.parse(start_date) if start_date else dt.datetime.now()
    start = start.replace(hour=0, minute=0)
    end = start + dt.timedelta(days=days_ahead + 1)
    script = applescript_date("sd", start) + applescript_date("ed", end) + '''tell application "Calendar"
set out to ""
repeat with c in calendars
  try
    repeat with ev in (every event of c whose start date ≥ sd and start date < ed)
      set out to out & "- " & (summary of ev) & " | " & ((start date of ev) as string) & " | " & (name of c) & linefeed
    end repeat
  end try
end repeat
return out
end tell'''
    return osascript(script, timeout=120) or "No events."


@tool("Create a note in Apple Notes.", {"title": "Note title", "body": "Note content (plain text or simple HTML)"},
      category="productivity")
def create_note(title: str, body: str) -> str:
    html = f"<h1>{title}</h1>" + body.replace("\n", "<br>")
    osascript(f'tell application "Notes" to make new note at folder "Notes" with properties {{body:{q(html)}}}')
    return f"Note '{title}' created."


@tool("Search Apple Notes by text and return matching notes' content.", {"query": "Text to search"}, category="productivity")
def search_notes(query: str) -> str:
    s = f'''tell application "Notes"
set out to ""
repeat with n in (notes whose name contains {q(query)} or plaintext contains {q(query)})
  set out to out & "## " & name of n & linefeed & (plaintext of n) & linefeed & linefeed
end repeat
return out
end tell'''
    return (osascript(s, timeout=90) or "No notes found.")[:8000]
