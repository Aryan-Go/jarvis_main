"""Media control: Spotify / Apple Music."""
from __future__ import annotations

from .mac import osascript, q
from .registry import tool


@tool("Control music playback in Spotify or Apple Music: play, pause, next, previous, now_playing.",
      {"action": "play | pause | toggle | next | previous | now_playing", "app": "Spotify or Music"}, category="media")
def music_control(action: str, app: str = "Spotify") -> str:
    cmds = {"play": "play", "pause": "pause", "toggle": "playpause", "next": "next track", "previous": "previous track"}
    if action == "now_playing":
        return osascript(f'tell application {q(app)} to (name of current track) & " — " & (artist of current track)')
    osascript(f"tell application {q(app)} to {cmds.get(action, 'playpause')}")
    return f"{app}: {action}"
