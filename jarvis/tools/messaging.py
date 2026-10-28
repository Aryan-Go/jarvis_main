"""Messaging: WhatsApp Desktop, iMessage/SMS, and contact lookup."""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.parse

from ..config import Config
from .mac import osascript, q
from .registry import tool


def _paste(text: str) -> None:
    """Type arbitrary unicode text by pasting it (more reliable than keystrokes)."""
    old = subprocess.run(["pbpaste"], capture_output=True, text=True).stdout
    subprocess.run(["pbcopy"], input=text, text=True)
    osascript('tell application "System Events" to keystroke "v" using command down')
    time.sleep(0.3)
    subprocess.run(["pbcopy"], input=old, text=True)


def _key(code: int, mods: str = "") -> None:
    osascript(f'tell application "System Events" to key code {code}' + (f" using {{{mods}}}" if mods else ""))


def _norm_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    if phone.strip().startswith("+"):
        return digits
    if len(digits) == 10:  # local number -> add default country code
        return Config.DEFAULT_COUNTRY_CODE + digits
    return digits.lstrip("0")


def _local_contacts() -> dict:
    try:
        return {k.lower(): v for k, v in json.loads(Config.CONTACTS_FILE.read_text()).items()}
    except Exception:
        return {}


@tool("Look up a contact's phone numbers / emails by name (checks contacts.json aliases, then macOS Contacts).",
      {"name": "Contact name or nickname"}, category="messaging")
def find_contact(name: str) -> str:
    local = _local_contacts()
    hits = {k: v for k, v in local.items() if name.lower() in k}
    if hits:
        return json.dumps(hits)
    s = f'''tell application "Contacts"
set out to ""
repeat with p in (people whose name contains {q(name)})
  set out to out & name of p & ": "
  repeat with ph in phones of p
    set out to out & (value of ph) & " (" & (label of ph) & "), "
  end repeat
  repeat with em in emails of p
    set out to out & (value of em) & ", "
  end repeat
  set out to out & linefeed
end repeat
return out
end tell'''
    return osascript(s, timeout=60) or f"No contact found for '{name}'."


def _resolve_phone(recipient: str) -> str | None:
    if re.fullmatch(r"[+\d][\d\s\-()]{6,}", recipient.strip()):
        return _norm_phone(recipient)
    local = _local_contacts()
    if recipient.lower() in local:
        return _norm_phone(str(local[recipient.lower()]))
    try:
        res = find_contact(recipient)
        m = re.search(r"(\+?[\d][\d\s\-()]{8,})", res)
        if m:
            return _norm_phone(m.group(1))
    except Exception:
        pass
    return None


@tool("Send a WhatsApp message using the WhatsApp Desktop app. Recipient may be a phone number or a contact name.",
      {"recipient": "Phone number with country code, or contact name", "message": "Message text"},
      dangerous=True, category="messaging")
def send_whatsapp(recipient: str, message: str) -> str:
    phone = _resolve_phone(recipient)
    if phone:
        url = f"whatsapp://send?phone={phone}&text={urllib.parse.quote(message)}"
        subprocess.run(["open", url])
        time.sleep(Config.WHATSAPP_SEND_DELAY)
        osascript('tell application "WhatsApp" to activate')
        time.sleep(0.5)
        _key(36)  # Return
        return f"WhatsApp message sent to {recipient} (+{phone})."
    # Fallback: search the chat list by name inside WhatsApp
    open_whatsapp_chat(recipient)
    _paste(message)
    time.sleep(0.3)
    _key(36)
    return (f"Sent via WhatsApp chat search for '{recipient}'. (No phone number found; "
            f"verify with look_at_screen if unsure.)")


@tool("Open a WhatsApp chat by contact/group name (uses WhatsApp's search). Use look_at_screen afterwards to read messages.",
      {"name": "Chat/contact/group name"}, category="messaging")
def open_whatsapp_chat(name: str) -> str:
    osascript('tell application "WhatsApp" to activate')
    time.sleep(1.5)
    osascript('tell application "System Events" to keystroke "f" using command down')
    time.sleep(0.6)
    osascript('tell application "System Events" to keystroke "a" using command down')
    _paste(name)
    time.sleep(1.8)
    _key(125)  # down arrow to first result
    time.sleep(0.3)
    _key(36)
    time.sleep(1.2)
    return f"Opened WhatsApp chat '{name}'."


@tool("Send an iMessage/SMS via the Messages app.", {"recipient": "Phone number, email or contact name", "message": "Text"},
      dangerous=True, category="messaging")
def send_imessage(recipient: str, message: str) -> str:
    target = recipient if "@" in recipient else ("+" + (_resolve_phone(recipient) or recipient))
    s = f'''tell application "Messages"
  set svc to 1st account whose service type = iMessage
  send {q(message)} to participant {q(target)} of svc
end tell'''
    osascript(s)
    return f"iMessage sent to {recipient}."
