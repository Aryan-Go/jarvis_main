"""System control: apps, shell, volume, battery, clipboard, power, settings."""
from __future__ import annotations

import difflib
import os
import platform
import subprocess
import time
from pathlib import Path

import psutil

from .mac import osascript, q, sh
from .registry import tool

APP_DIRS = [
    "/Applications",
    "/System/Applications",
    "/System/Applications/Utilities",
    os.path.expanduser("~/Applications"),
]

APP_ALIASES: dict[str, str] = {
    "code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "brave": "Brave Browser",
    "brave browser": "Brave Browser",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "ppt": "Microsoft PowerPoint",
    "onenote": "Microsoft OneNote",
    "todo": "Microsoft To Do",
    "settings": "System Settings",
    "system settings": "System Settings",
    "preferences": "System Settings",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "ghostty": "Ghostty",
    "activity monitor": "Activity Monitor",
    "monitor": "Activity Monitor",
    "task manager": "Activity Monitor",
    "messages": "Messages",
    "imessage": "Messages",
    "telegram": "Telegram",
    "whatsapp": "WhatsApp",
    "slack": "Slack",
    "discord": "Discord",
    "spotify": "Spotify",
    "music": "Music",
    "apple music": "Music",
    "calc": "Calculator",
    "calculator": "Calculator",
    "photos": "Photos",
    "preview": "Preview",
    "clock": "Clock",
    "weather": "Weather",
    "maps": "Maps",
    "mail": "Mail",
    "xcode": "Xcode",
    "cursor": "Cursor",
    "docker": "Docker",
    "postman": "Postman",
    "zoom": "zoom.us",
    "notes": "Notes",
    "apple notes": "Notes",
    "reminders": "Reminders",
    "calendar": "Calendar",
    "cal": "Calendar",
    "finder": "Finder",
    "textedit": "TextEdit",
    "app store": "App Store",
    "shortcuts": "Shortcuts",
    "freeform": "Freeform",
}


def _scan_installed_apps() -> dict[str, tuple[str, str]]:
    """Returns {lower_name: (display_name, full_app_path)}."""
    apps: dict[str, tuple[str, str]] = {}
    for d in APP_DIRS:
        try:
            if os.path.exists(d):
                for item in os.listdir(d):
                    if item.endswith(".app"):
                        disp = item[:-4]
                        apps[disp.lower()] = (disp, os.path.join(d, item))
        except Exception:
            pass
    return apps


def resolve_app(name: str) -> tuple[str, str] | None:
    """Finds an installed macOS application by name, nickname or fuzzy match. Returns (display_name, path)."""
    n = name.strip().lower()
    apps = _scan_installed_apps()
    if n in APP_ALIASES:
        target = APP_ALIASES[n].lower()
        if target in apps:
            return apps[target]
    if n in apps:
        return apps[n]
    # Check if any app starts with or contains the query
    for k, v in apps.items():
        if n == k or n in k or k in n:
            return v
    # Fuzzy match fallback
    matches = difflib.get_close_matches(n, apps.keys(), n=1, cutoff=0.5)
    if matches:
        return apps[matches[0]]
    # Spotlight fallback
    try:
        q_str = f"kMDItemContentType == 'com.apple.application-bundle' && (kMDItemDisplayName == '*{name}*'cd || kMDItemFSName == '*{name}*'cd)"
        res = subprocess.run(["mdfind", q_str], capture_output=True, text=True, timeout=10).stdout.strip().split("\n")
        res = [x for x in res if x.endswith(".app")]
        if res:
            disp = Path(res[0]).stem
            return (disp, res[0])
    except Exception:
        pass
    return None


@tool("List installed macOS applications on this Mac. Optionally filter by query (e.g. 'browser', 'code', 'office').",
      {"query": "Optional filter keyword"}, category="system")
def list_installed_apps(query: str = "") -> str:
    apps = _scan_installed_apps()
    q_low = query.strip().lower()
    items = sorted([disp for k, (disp, _) in apps.items() if not q_low or q_low in k])
    if not items:
        return f"No installed applications found matching '{query}'."
    return f"Installed applications ({len(items)} found):\n" + "\n".join(f"- {name}" for name in items[:100])


@tool("Open (launch, bring to foreground, and keep ready) ANY application on your Mac by name or nickname (e.g. 'Brave', 'VS Code', 'Notes', 'Terminal', 'Spotify', 'WhatsApp', 'System Settings').",
      {"app_name": "Application name or nickname"}, category="system")
def open_app(app_name: str) -> str:
    resolved = resolve_app(app_name)
    if resolved:
        disp, path = resolved
        subprocess.run(["open", path])
        osascript(f'tell application "{disp}" to activate')
        return f"Opened {disp} and brought it to front, ready for use."
    # Direct open attempt if not found in catalog
    r = subprocess.run(["open", "-a", app_name], capture_output=True, text=True)
    if r.returncode == 0:
        osascript(f'tell application "{app_name}" to activate')
        return f"Opened {app_name} and brought it to front."
    return f"Could not find installed application matching '{app_name}'. Use list_installed_apps to see available apps."


@tool("Bring a running application to the absolute foreground and focus its window.",
      {"app_name": "Application name"}, category="system")
def focus_app(app_name: str) -> str:
    resolved = resolve_app(app_name)
    target = resolved[0] if resolved else app_name
    osascript(f'tell application "{target}" to activate')
    return f"Focused {target}."


@tool("Search inside any macOS application (e.g. Brave, Chrome, Safari, Notes, Mail, Messages, Spotify, VS Code, Slack, Finder). Activates the app, enters the search query, and leaves it open and ready.",
      {"app_name": "App name e.g. 'Brave', 'Notes', 'Spotify', 'VS Code', 'Mail', 'Messages'", "query": "Search query"},
      category="system")
def app_search(app_name: str, query: str) -> str:
    resolved = resolve_app(app_name)
    disp = resolved[0] if resolved else app_name
    low = disp.lower()

    # Browser apps: open Google search directly in that browser
    browsers = ["brave", "chrome", "safari", "arc", "firefox", "edge"]
    if any(b in low for b in browsers):
        from .web import open_in_browser
        return open_in_browser(query, browser=disp)

    # Bring app to front
    open_app(disp)
    time.sleep(0.8)

    # Special in-app search shortcuts
    # Spotify uses Cmd+L or Cmd+Option+F
    if "spotify" in low:
        osascript('tell application "System Events" to keystroke "l" using command down')
    # Notes, Mail, Music use Cmd+Option+F
    elif any(x in low for x in ["notes", "mail", "music"]):
        osascript('tell application "System Events" to keystroke "f" using {command down, option down}')
    # VS Code, Cursor use Cmd+Shift+F (global search)
    elif any(x in low for x in ["code", "cursor"]):
        osascript('tell application "System Events" to keystroke "f" using {command down, shift down}')
    # Telegram, Slack use Cmd+K or Cmd+F
    elif "telegram" in low or "slack" in low:
        osascript('tell application "System Events" to keystroke "k" using command down')
    # Default macOS find: Cmd+F
    else:
        osascript('tell application "System Events" to keystroke "f" using command down')

    time.sleep(0.4)
    # Type query and submit
    from .messaging import _paste, _key
    _paste(query)
    time.sleep(0.2)
    _key(36)  # Return
    return f"Searched for '{query}' in {disp}. The app is open and ready with your results."


@tool("Quit a running application gracefully (or force-quit).",
      {"app_name": "Application name", "force": "Force kill if true"}, category="system")
def quit_app(app_name: str, force: bool = False) -> str:
    if force:
        return sh(["pkill", "-x", app_name]) or f"Force quit {app_name}"
    osascript(f"tell application {q(app_name)} to quit")
    return f"Quit {app_name}."


@tool("List currently running (visible) applications and the frontmost one.", category="system")
def list_running_apps() -> str:
    apps = osascript('tell application "System Events" to get name of every process whose background only is false')
    front = osascript('tell application "System Events" to get name of first process whose frontmost is true')
    return f"Frontmost: {front}\nRunning: {apps}"


@tool("Run a shell (zsh) command on the Mac and return its output. Use for anything not covered by other tools.",
      {"command": "The shell command", "timeout": "Seconds before giving up"}, dangerous=True, category="system")
def run_shell(command: str, timeout: int = 120) -> str:
    return sh(command, timeout=timeout)


@tool("Run an AppleScript snippet to automate any scriptable Mac app (Finder, Safari, Mail, Notes, Music, System Events...).",
      {"script": "AppleScript source code"}, dangerous=True, category="system")
def run_applescript(script: str) -> str:
    return osascript(script, timeout=120) or "Done."


@tool("Get or set the system output volume (0-100), or mute/unmute.",
      {"level": "0-100 to set; omit to just read", "mute": "true to mute, false to unmute"}, category="system")
def volume(level: int | None = None, mute: bool | None = None) -> str:
    if mute is not None:
        osascript(f"set volume output muted {str(mute).lower()}")
    if level is not None:
        try:
            lvl = int(level)
            if 0 <= lvl <= 100:
                osascript(f"set volume output volume {lvl}")
        except (ValueError, TypeError):
            pass
    return "Volume: " + osascript("output volume of (get volume settings)") + "%, muted: " + osascript(
        "output muted of (get volume settings)")


@tool("Get system status: battery, CPU, memory, disk, uptime, Wi-Fi network, macOS version.", category="system")
def system_status() -> str:
    batt = psutil.sensors_battery()
    disk = psutil.disk_usage("/")
    mem = psutil.virtual_memory()
    wifi = sh("networksetup -getairportnetwork en0 2>/dev/null")
    return (
        f"macOS {platform.mac_ver()[0]} | CPU {psutil.cpu_percent(interval=0.5)}% | "
        f"RAM {mem.percent}% of {mem.total // 2**30} GB | Disk {disk.percent}% used ({disk.free // 2**30} GB free) | "
        f"Battery {batt.percent if batt else '?'}% {'(charging)' if batt and batt.power_plugged else ''} | {wifi}"
    )


@tool("Read or write the clipboard.", {"text": "If provided, copy this text to the clipboard; otherwise return current clipboard"},
      category="system")
def clipboard(text: str = "") -> str:
    if text:
        subprocess.run("pbcopy", input=text, text=True)
        return "Copied to clipboard."
    return subprocess.run("pbpaste", capture_output=True, text=True).stdout or "(clipboard empty)"


@tool("Show a macOS notification banner.", {"title": "Title", "message": "Body"}, category="system")
def show_notification(title: str, message: str) -> str:
    osascript(f"display notification {q(message)} with title {q(title)}")
    return "Notification shown."


@tool("Power/session actions: lock, sleep, display_off, restart, shutdown, logout, empty_trash.",
      {"action": "One of lock|sleep|display_off|restart|shutdown|logout|empty_trash"}, dangerous=True, category="system")
def power_action(action: str) -> str:
    scripts = {
        "lock": 'tell application "System Events" to keystroke "q" using {control down, command down}',
        "sleep": 'tell application "System Events" to sleep',
        "restart": 'tell application "System Events" to restart',
        "shutdown": 'tell application "System Events" to shut down',
        "logout": 'tell application "System Events" to log out',
        "empty_trash": 'tell application "Finder" to empty trash',
    }
    if action == "display_off":
        return sh("pmset displaysleepnow")
    if action not in scripts:
        return f"Unknown action {action}"
    osascript(scripts[action])
    return f"{action} done."


@tool("Toggle system settings: dark_mode (on/off/toggle), wifi (on/off), bluetooth (on/off, needs blueutil), dnd.",
      {"setting": "dark_mode | wifi | bluetooth", "state": "on | off | toggle"}, category="system")
def system_setting(setting: str, state: str = "toggle") -> str:
    if setting == "dark_mode":
        val = "not dark mode" if state == "toggle" else ("true" if state == "on" else "false")
        osascript(f'tell application "System Events" to tell appearance preferences to set dark mode to {val}')
        return f"Dark mode {state}."
    if setting == "wifi":
        return sh(f"networksetup -setairportpower en0 {'on' if state == 'on' else 'off'}") or f"Wi-Fi {state}"
    if setting == "bluetooth":
        return sh(f"blueutil --power {'1' if state == 'on' else '0'}")
    return f"Unsupported setting {setting}"


@tool("Set screen brightness 0-100 (requires `brew install brightness`).", {"level": "0-100"}, category="system")
def set_brightness(level: int) -> str:
    return sh(f"brightness {max(0, min(level, 100)) / 100:.2f}")
