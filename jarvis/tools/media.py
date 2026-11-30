"""Media control: Spotify / Apple Music."""
from __future__ import annotations

import subprocess
import time
import urllib.parse

import requests

from ..config import Config
from .mac import osascript, q
from .registry import tool
from .system import _wait_for_front_app, open_app


@tool("Control music playback in Spotify or Apple Music: play, pause, next, previous, now_playing.",
      {"action": "play | pause | toggle | next | previous | now_playing", "app": "Spotify or Music"}, category="media")
def music_control(action: str, app: str = "Spotify") -> str:
    cmds = {"play": "play", "pause": "pause", "toggle": "playpause", "next": "next track", "previous": "previous track"}
    if action == "now_playing":
        return osascript(f'tell application {q(app)} to (name of current track) & " — " & (artist of current track)')
    osascript(f"tell application {q(app)} to {cmds.get(action, 'playpause')}")
    return f"{app}: {action}"


def _spotify_uri(query: str, kind: str) -> str | None:
    if not (Config.SPOTIFY_CLIENT_ID and Config.SPOTIFY_CLIENT_SECRET):
        return None
    tok = requests.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"},
                        auth=(Config.SPOTIFY_CLIENT_ID, Config.SPOTIFY_CLIENT_SECRET), timeout=15).json()["access_token"]
    r = requests.get("https://api.spotify.com/v1/search", headers={"Authorization": f"Bearer {tok}"},
                     params={"q": query, "type": kind, "limit": 1}, timeout=15).json()
    items = r.get(kind + "s", {}).get("items", [])
    return items[0]["uri"] if items else None


def play_spotify(query: str, kind: str = "track") -> str:
    uri = _spotify_uri(query, kind)
    if uri:
        open_app("Spotify")
        _wait_for_front_app("Spotify", timeout=4.5)
        osascript(f'tell application "Spotify" to play track {q(uri)}')
        return f"Playing {kind} '{query}' on Spotify."

    open_app("Spotify")
    _wait_for_front_app("Spotify", timeout=4.5)
    search_uri = f"spotify:search:{urllib.parse.quote(query)}"
    res = subprocess.run(["open", search_uri], capture_output=True, text=True)
    time.sleep(0.8)
    osascript('tell application "Spotify" to activate')
    if res.returncode != 0:
        from .messaging import _key, _paste
        try:
            import pyautogui
            pyautogui.hotkey("command", "k", interval=0.05)
        except Exception:
            osascript('tell application "System Events" to keystroke "k" using command down')
        time.sleep(0.35)
        _paste(query)
        time.sleep(0.2)
        _key(36)
    return f"Opened Spotify and searched for '{query}'."
